#!/usr/bin/env python3
# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
except ImportError as exc:
    raise SystemExit("Missing dependency: onnx. Please `pip install onnx`.") from exc

try:
    from huggingface_hub import snapshot_download
except ImportError as exc:
    raise SystemExit("Missing dependency: huggingface_hub. Please `pip install huggingface_hub`.") from exc

try:
    from safetensors import safe_open
except ImportError as exc:
    raise SystemExit("Missing dependency: safetensors. Please `pip install safetensors`.") from exc


def _get_config_value(config: dict, keys: List[str]) -> Optional[int]:
    for key in keys:
        if key in config:
            return config[key]
    return None


def load_config(model_dir: Path) -> dict:
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json at {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_index(model_dir: Path) -> dict:
    index_path = model_dir / "model.safetensors.index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing model.safetensors.index.json at {index_path}")
    with index_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def download_model_snapshot(model_id: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_download(
        repo_id=model_id,
        local_dir=str(output_dir),
        local_dir_use_symlinks=False,
        allow_patterns=[
            "config.json",
            "model.safetensors.index.json",
            "model-*.safetensors",
        ],
    )
    return Path(snapshot_path)


def detect_weight_pattern(weight_names: List[str]) -> Dict[str, str]:
    patterns = [
        {
            "name": "llama",
            "q": r"model\.layers\.(\d+)\.self_attn\.q_proj\.weight",
            "k": r"model\.layers\.(\d+)\.self_attn\.k_proj\.weight",
            "v": r"model\.layers\.(\d+)\.self_attn\.v_proj\.weight",
            "o": r"model\.layers\.(\d+)\.self_attn\.o_proj\.weight",
            "qkv": None,
        },
        {
            "name": "gpt_oss_style",
            "q": r"transformer\.h\.(\d+)\.attn\.q_proj\.weight",
            "k": r"transformer\.h\.(\d+)\.attn\.k_proj\.weight",
            "v": r"transformer\.h\.(\d+)\.attn\.v_proj\.weight",
            "o": r"transformer\.h\.(\d+)\.attn\.o_proj\.weight",
            "qkv": None,
        },
        {
            "name": "gpt2_fused_qkv",
            "q": None,
            "k": None,
            "v": None,
            "o": r"transformer\.h\.(\d+)\.attn\.c_proj\.weight",
            "qkv": r"transformer\.h\.(\d+)\.attn\.c_attn\.weight",
        },
    ]

    best_pattern = None
    best_count = -1

    for pattern in patterns:
        layer_ids = set()
        if pattern["qkv"]:
            for name in weight_names:
                match = re.match(pattern["qkv"], name)
                if match:
                    layer_ids.add(match.group(1))
        else:
            q = {re.match(pattern["q"], n).group(1) for n in weight_names if re.match(pattern["q"], n)}
            k = {re.match(pattern["k"], n).group(1) for n in weight_names if re.match(pattern["k"], n)}
            v = {re.match(pattern["v"], n).group(1) for n in weight_names if re.match(pattern["v"], n)}
            o = {re.match(pattern["o"], n).group(1) for n in weight_names if re.match(pattern["o"], n)}
            layer_ids = q & k & v & o

        if len(layer_ids) > best_count:
            best_pattern = pattern
            best_count = len(layer_ids)

    if not best_pattern or best_count == 0:
        raise RuntimeError("Unable to detect attention weight pattern from safetensors index.")

    return best_pattern


def resolve_layer_weights(weight_names: List[str], pattern: Dict[str, str]) -> Dict[int, Dict[str, str]]:
    layer_map: Dict[int, Dict[str, str]] = {}

    def add_layer(layer_id: int, key: str, name: str) -> None:
        if layer_id not in layer_map:
            layer_map[layer_id] = {}
        layer_map[layer_id][key] = name

    if pattern["qkv"]:
        regex_qkv = re.compile(pattern["qkv"])
        regex_o = re.compile(pattern["o"])
        for name in weight_names:
            match = regex_qkv.match(name)
            if match:
                add_layer(int(match.group(1)), "qkv", name)
            match = regex_o.match(name)
            if match:
                add_layer(int(match.group(1)), "o", name)
    else:
        regex_q = re.compile(pattern["q"])
        regex_k = re.compile(pattern["k"])
        regex_v = re.compile(pattern["v"])
        regex_o = re.compile(pattern["o"])
        for name in weight_names:
            match = regex_q.match(name)
            if match:
                add_layer(int(match.group(1)), "q", name)
            match = regex_k.match(name)
            if match:
                add_layer(int(match.group(1)), "k", name)
            match = regex_v.match(name)
            if match:
                add_layer(int(match.group(1)), "v", name)
            match = regex_o.match(name)
            if match:
                add_layer(int(match.group(1)), "o", name)

    return layer_map


def load_weight_from_shards(model_dir: Path, weight_map: Dict[str, str], name: str) -> np.ndarray:
    if name not in weight_map:
        raise KeyError(f"Weight {name} not found in safetensors index.")
    shard_path = model_dir / weight_map[name]
    if not shard_path.exists():
        raise FileNotFoundError(f"Missing shard: {shard_path}")
    with safe_open(str(shard_path), framework="numpy") as f:
        return f.get_tensor(name)


def prepare_weight(weight: np.ndarray, expected_in: int, expected_out: int) -> np.ndarray:
    if weight.shape == (expected_in, expected_out):
        return weight.astype(np.float32, copy=False)
    if weight.shape == (expected_out, expected_in):
        return weight.T.astype(np.float32, copy=False)
    raise ValueError(
        f"Unexpected weight shape {weight.shape}, expected ({expected_in}, {expected_out}) or "
        f"({expected_out}, {expected_in})."
    )


def split_qkv(
    qkv_weight: np.ndarray,
    hidden_size: int,
    q_out: int,
    kv_out: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    total_out = q_out + 2 * kv_out
    if qkv_weight.shape == (hidden_size, total_out):
        packed = qkv_weight
    elif qkv_weight.shape == (total_out, hidden_size):
        packed = qkv_weight.T
    else:
        raise ValueError(
            f"Unexpected fused QKV shape {qkv_weight.shape}, expected "
            f"({hidden_size}, {total_out}) or ({total_out}, {hidden_size})."
        )

    q = packed[:, :q_out]
    k = packed[:, q_out : q_out + kv_out]
    v = packed[:, q_out + kv_out : q_out + 2 * kv_out]
    return q.astype(np.float32, copy=False), k.astype(np.float32, copy=False), v.astype(np.float32, copy=False)


def build_gqa_model(
    output_path: Path,
    q_weight: np.ndarray,
    k_weight: np.ndarray,
    v_weight: np.ndarray,
    o_weight: np.ndarray,
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> None:
    nodes = []
    initializers = []
    inputs = []
    outputs = []
    value_infos = []

    inputs.append(
        helper.make_tensor_value_info("hidden_states", TensorProto.FLOAT, [batch_size, seq_len, hidden_size])
    )

    initializers.append(numpy_helper.from_array(q_weight, name="q_proj_weight"))
    initializers.append(numpy_helper.from_array(k_weight, name="k_proj_weight"))
    initializers.append(numpy_helper.from_array(v_weight, name="v_proj_weight"))
    initializers.append(numpy_helper.from_array(o_weight, name="o_proj_weight"))

    nodes.append(
        helper.make_node("MatMul", ["hidden_states", "q_proj_weight"], ["query_proj"], name="q_projection")
    )
    nodes.append(
        helper.make_node("MatMul", ["hidden_states", "k_proj_weight"], ["key_proj"], name="k_projection")
    )
    nodes.append(
        helper.make_node("MatMul", ["hidden_states", "v_proj_weight"], ["value_proj"], name="v_projection")
    )

    q_shape = np.array([batch_size, seq_len, num_q_heads, head_dim], dtype=np.int64)
    k_shape = np.array([batch_size, seq_len, num_kv_heads, head_dim], dtype=np.int64)
    v_shape = np.array([batch_size, seq_len, num_kv_heads, head_dim], dtype=np.int64)
    initializers.extend(
        [
            numpy_helper.from_array(q_shape, name="q_shape"),
            numpy_helper.from_array(k_shape, name="k_shape"),
            numpy_helper.from_array(v_shape, name="v_shape"),
        ]
    )

    nodes.append(helper.make_node("Reshape", ["query_proj", "q_shape"], ["query_reshaped"], name="reshape_q"))
    nodes.append(
        helper.make_node("Transpose", ["query_reshaped"], ["query"], perm=[0, 2, 1, 3], name="transpose_q")
    )
    nodes.append(helper.make_node("Reshape", ["key_proj", "k_shape"], ["key_reshaped"], name="reshape_k"))
    nodes.append(
        helper.make_node("Transpose", ["key_reshaped"], ["key"], perm=[0, 2, 1, 3], name="transpose_k")
    )
    nodes.append(helper.make_node("Reshape", ["value_proj", "v_shape"], ["value_reshaped"], name="reshape_v"))
    nodes.append(
        helper.make_node("Transpose", ["value_reshaped"], ["value"], perm=[0, 2, 1, 3], name="transpose_v")
    )

    num_groups = num_q_heads // num_kv_heads
    if num_groups > 1:
        k_unsqueeze_shape = np.array([batch_size, num_kv_heads, 1, seq_len, head_dim], dtype=np.int64)
        v_unsqueeze_shape = np.array([batch_size, num_kv_heads, 1, seq_len, head_dim], dtype=np.int64)
        initializers.append(numpy_helper.from_array(k_unsqueeze_shape, name="k_unsqueeze_shape"))
        initializers.append(numpy_helper.from_array(v_unsqueeze_shape, name="v_unsqueeze_shape"))

        nodes.append(helper.make_node("Reshape", ["key", "k_unsqueeze_shape"], ["key_unsqueezed"], name="unsqueeze_k"))
        nodes.append(
            helper.make_node("Reshape", ["value", "v_unsqueeze_shape"], ["value_unsqueezed"], name="unsqueeze_v")
        )

        k_tile_repeats = np.array([1, 1, num_groups, 1, 1], dtype=np.int64)
        v_tile_repeats = np.array([1, 1, num_groups, 1, 1], dtype=np.int64)
        initializers.append(numpy_helper.from_array(k_tile_repeats, name="k_tile_repeats"))
        initializers.append(numpy_helper.from_array(v_tile_repeats, name="v_tile_repeats"))

        nodes.append(helper.make_node("Tile", ["key_unsqueezed", "k_tile_repeats"], ["key_tiled"], name="tile_k"))
        nodes.append(helper.make_node("Tile", ["value_unsqueezed", "v_tile_repeats"], ["value_tiled"], name="tile_v"))

        k_final_shape = np.array([batch_size, num_q_heads, seq_len, head_dim], dtype=np.int64)
        v_final_shape = np.array([batch_size, num_q_heads, seq_len, head_dim], dtype=np.int64)
        initializers.append(numpy_helper.from_array(k_final_shape, name="k_final_shape"))
        initializers.append(numpy_helper.from_array(v_final_shape, name="v_final_shape"))

        nodes.append(helper.make_node("Reshape", ["key_tiled", "k_final_shape"], ["key_expanded"], name="reshape_k_final"))
        nodes.append(
            helper.make_node("Reshape", ["value_tiled", "v_final_shape"], ["value_expanded"], name="reshape_v_final")
        )
        key_for_attn = "key_expanded"
        value_for_attn = "value_expanded"
    else:
        key_for_attn = "key"
        value_for_attn = "value"

    nodes.append(
        helper.make_node("Transpose", [key_for_attn], ["key_transposed"], perm=[0, 1, 3, 2], name="transpose_k_for_scores")
    )
    nodes.append(
        helper.make_node("MatMul", ["query", "key_transposed"], ["attention_scores_raw"], name="compute_attention_scores")
    )

    scale_factor = np.array([1.0 / np.sqrt(head_dim)], dtype=np.float32)
    initializers.append(numpy_helper.from_array(scale_factor, name="scale_factor"))
    nodes.append(helper.make_node("Mul", ["attention_scores_raw", "scale_factor"], ["attention_scores_scaled"], name="scale_scores"))

    nodes.append(
        helper.make_node("Softmax", ["attention_scores_scaled"], ["attention_probs"], axis=-1, name="softmax_scores")
    )

    nodes.append(
        helper.make_node("MatMul", ["attention_probs", value_for_attn], ["attention_output"], name="compute_attention_output")
    )

    nodes.append(
        helper.make_node("Transpose", ["attention_output"], ["attention_output_transposed"], perm=[0, 2, 1, 3], name="transpose_output")
    )
    output_shape = np.array([batch_size, seq_len, num_q_heads * head_dim], dtype=np.int64)
    initializers.append(numpy_helper.from_array(output_shape, name="output_shape"))
    nodes.append(
        helper.make_node("Reshape", ["attention_output_transposed", "output_shape"], ["attention_output_reshaped"], name="reshape_output")
    )

    nodes.append(
        helper.make_node("MatMul", ["attention_output_reshaped", "o_proj_weight"], ["output"], name="output_projection")
    )

    outputs.append(helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch_size, seq_len, hidden_size]))

    graph = helper.make_graph(nodes, "gqa_attention", inputs, outputs, initializer=initializers, value_info=value_infos)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract GQA layers from gpt-oss-20b into standalone ONNX models.")
    parser.add_argument("--model-id", default="openai/gpt-oss-20b", help="Hugging Face model id")
    parser.add_argument("--cache-dir", default="test_models/gpt_oss_20b", help="Local cache directory for model files")
    parser.add_argument("--output-dir", default="test_models/gpt_oss_20b_gqa_layers", help="Output directory for GQA ONNX models")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for exported models")
    parser.add_argument("--seq-len", type=int, default=128, help="Sequence length for exported models")
    parser.add_argument("--max-layers", type=int, default=None, help="Limit number of layers to export")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading model metadata from {args.model_id}...")
    model_dir = download_model_snapshot(args.model_id, cache_dir)

    config = load_config(model_dir)
    hidden_size = _get_config_value(config, ["hidden_size", "n_embd"])
    num_layers = _get_config_value(config, ["num_hidden_layers", "n_layer"])
    num_q_heads = _get_config_value(config, ["num_attention_heads", "n_head"])
    num_kv_heads = _get_config_value(config, ["num_key_value_heads", "num_kv_heads"])
    head_dim = _get_config_value(config, ["head_dim"])

    if hidden_size is None or num_q_heads is None:
        raise RuntimeError("Unable to determine hidden size or number of attention heads from config.json.")
    if num_kv_heads is None:
        num_kv_heads = num_q_heads
    if head_dim is None:
        if hidden_size % num_q_heads != 0:
            raise RuntimeError(
                "Missing head_dim and hidden_size is not divisible by num_attention_heads."
            )
        head_dim = hidden_size // num_q_heads
    print(
        f"Model config: hidden={hidden_size}, layers={num_layers}, "
        f"q_heads={num_q_heads}, kv_heads={num_kv_heads}, head_dim={head_dim}"
    )

    index = load_index(model_dir)
    weight_map = index["weight_map"]
    weight_names = sorted(weight_map.keys())

    pattern = detect_weight_pattern(weight_names)
    print(f"Detected attention weight pattern: {pattern['name']}")

    layer_weights = resolve_layer_weights(weight_names, pattern)
    layer_ids = sorted(layer_weights.keys())

    if args.max_layers is not None:
        layer_ids = layer_ids[: args.max_layers]

    print(f"Exporting {len(layer_ids)} GQA layers to {output_dir}...")

    for layer_id in layer_ids:
        weights = layer_weights[layer_id]
        if "o" not in weights:
            print(f"[WARN] Layer {layer_id}: missing output projection weight, skipping.")
            continue

        if "qkv" in weights:
            qkv_weight = load_weight_from_shards(model_dir, weight_map, weights["qkv"])
            q_out = num_q_heads * head_dim
            kv_out = num_kv_heads * head_dim
            q_weight, k_weight, v_weight = split_qkv(qkv_weight, hidden_size, q_out, kv_out)
        else:
            q_weight = prepare_weight(
                load_weight_from_shards(model_dir, weight_map, weights["q"]), hidden_size, num_q_heads * head_dim
            )
            k_weight = prepare_weight(
                load_weight_from_shards(model_dir, weight_map, weights["k"]), hidden_size, num_kv_heads * head_dim
            )
            v_weight = prepare_weight(
                load_weight_from_shards(model_dir, weight_map, weights["v"]), hidden_size, num_kv_heads * head_dim
            )

        o_weight = prepare_weight(
            load_weight_from_shards(model_dir, weight_map, weights["o"]), num_q_heads * head_dim, hidden_size
        )

        output_path = output_dir / f"gqa_layer_{layer_id:02d}.onnx"
        build_gqa_model(
            output_path=output_path,
            q_weight=q_weight,
            k_weight=k_weight,
            v_weight=v_weight,
            o_weight=o_weight,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            hidden_size=hidden_size,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        print(f"[OK] Layer {layer_id}: {output_path.name}")

    print("Done.")


if __name__ == "__main__":
    main()

