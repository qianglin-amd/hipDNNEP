#!/usr/bin/env python3
"""
Generate ONNX model with Grouped Query Attention (GQA) for LLM testing.

GQA is used in modern LLMs (Llama 2, Mistral, etc.) where:
- Query heads > Key/Value heads
- Keys/Values are shared across query groups
- Reduces KV cache size while maintaining quality

This model contains only MatMul operations, perfect for hipBLAS-LT testing.
"""

import argparse
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def create_gqa_attention_model(
    batch_size=2,
    seq_len=128,
    hidden_dim=768,
    num_q_heads=12,
    num_kv_heads=4,
    head_dim=64,
    use_kv_cache=False
):
    """
    Create a GQA attention model.
    
    Args:
        batch_size: Batch size
        seq_len: Sequence length
        hidden_dim: Hidden dimension (input/output)
        num_q_heads: Number of query heads
        num_kv_heads: Number of key/value heads (< num_q_heads for GQA)
        head_dim: Dimension per head
        use_kv_cache: Whether to include KV cache inputs (for incremental decoding)
    """
    
    # Validate GQA constraint
    assert num_q_heads % num_kv_heads == 0, "num_q_heads must be divisible by num_kv_heads"
    num_groups = num_q_heads // num_kv_heads
    
    print(f"Creating GQA Attention Model:")
    print(f"  Batch size: {batch_size}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Hidden dim: {hidden_dim}")
    print(f"  Query heads: {num_q_heads}")
    print(f"  KV heads: {num_kv_heads}")
    print(f"  Head dim: {head_dim}")
    print(f"  Groups: {num_groups} (each KV head serves {num_groups} Q heads)")
    print(f"  KV cache: {use_kv_cache}")
    
    nodes = []
    initializers = []
    inputs = []
    outputs = []
    value_infos = []
    
    # Input: hidden states [batch, seq_len, hidden_dim]
    inputs.append(helper.make_tensor_value_info(
        "hidden_states",
        TensorProto.FLOAT,
        [batch_size, seq_len, hidden_dim]
    ))
    
    # ========================================================================
    # Step 1: Q, K, V Projections (3 MatMuls)
    # ========================================================================
    
    # Q projection weight: [hidden_dim, num_q_heads * head_dim]
    q_proj_weight = np.random.randn(hidden_dim, num_q_heads * head_dim).astype(np.float32) * 0.02
    initializers.append(numpy_helper.from_array(q_proj_weight, name="q_proj_weight"))
    
    # K projection weight: [hidden_dim, num_kv_heads * head_dim]
    k_proj_weight = np.random.randn(hidden_dim, num_kv_heads * head_dim).astype(np.float32) * 0.02
    initializers.append(numpy_helper.from_array(k_proj_weight, name="k_proj_weight"))
    
    # V projection weight: [hidden_dim, num_kv_heads * head_dim]
    v_proj_weight = np.random.randn(hidden_dim, num_kv_heads * head_dim).astype(np.float32) * 0.02
    initializers.append(numpy_helper.from_array(v_proj_weight, name="v_proj_weight"))
    
    # Q = hidden_states @ q_proj_weight
    nodes.append(helper.make_node(
        "MatMul",
        inputs=["hidden_states", "q_proj_weight"],
        outputs=["query_proj"],
        name="q_projection"
    ))
    value_infos.append(helper.make_tensor_value_info(
        "query_proj", TensorProto.FLOAT,
        [batch_size, seq_len, num_q_heads * head_dim]
    ))
    
    # K = hidden_states @ k_proj_weight
    nodes.append(helper.make_node(
        "MatMul",
        inputs=["hidden_states", "k_proj_weight"],
        outputs=["key_proj"],
        name="k_projection"
    ))
    value_infos.append(helper.make_tensor_value_info(
        "key_proj", TensorProto.FLOAT,
        [batch_size, seq_len, num_kv_heads * head_dim]
    ))
    
    # V = hidden_states @ v_proj_weight
    nodes.append(helper.make_node(
        "MatMul",
        inputs=["hidden_states", "v_proj_weight"],
        outputs=["value_proj"],
        name="v_projection"
    ))
    value_infos.append(helper.make_tensor_value_info(
        "value_proj", TensorProto.FLOAT,
        [batch_size, seq_len, num_kv_heads * head_dim]
    ))
    
    # ========================================================================
    # Step 2: Reshape Q, K, V to separate heads
    # ========================================================================
    
    # Reshape Q: [batch, seq_len, num_q_heads * head_dim] -> [batch, seq_len, num_q_heads, head_dim]
    q_shape = np.array([batch_size, seq_len, num_q_heads, head_dim], dtype=np.int64)
    initializers.append(numpy_helper.from_array(q_shape, name="q_shape"))
    nodes.append(helper.make_node(
        "Reshape",
        inputs=["query_proj", "q_shape"],
        outputs=["query_reshaped"],
        name="reshape_q"
    ))
    
    # Transpose Q: [batch, seq_len, num_q_heads, head_dim] -> [batch, num_q_heads, seq_len, head_dim]
    nodes.append(helper.make_node(
        "Transpose",
        inputs=["query_reshaped"],
        outputs=["query"],
        perm=[0, 2, 1, 3],
        name="transpose_q"
    ))
    value_infos.append(helper.make_tensor_value_info(
        "query", TensorProto.FLOAT,
        [batch_size, num_q_heads, seq_len, head_dim]
    ))
    
    # Reshape K: [batch, seq_len, num_kv_heads * head_dim] -> [batch, seq_len, num_kv_heads, head_dim]
    k_shape = np.array([batch_size, seq_len, num_kv_heads, head_dim], dtype=np.int64)
    initializers.append(numpy_helper.from_array(k_shape, name="k_shape"))
    nodes.append(helper.make_node(
        "Reshape",
        inputs=["key_proj", "k_shape"],
        outputs=["key_reshaped"],
        name="reshape_k"
    ))
    
    # Transpose K: [batch, seq_len, num_kv_heads, head_dim] -> [batch, num_kv_heads, seq_len, head_dim]
    nodes.append(helper.make_node(
        "Transpose",
        inputs=["key_reshaped"],
        outputs=["key"],
        perm=[0, 2, 1, 3],
        name="transpose_k"
    ))
    value_infos.append(helper.make_tensor_value_info(
        "key", TensorProto.FLOAT,
        [batch_size, num_kv_heads, seq_len, head_dim]
    ))
    
    # Reshape V: [batch, seq_len, num_kv_heads * head_dim] -> [batch, seq_len, num_kv_heads, head_dim]
    v_shape = np.array([batch_size, seq_len, num_kv_heads, head_dim], dtype=np.int64)
    initializers.append(numpy_helper.from_array(v_shape, name="v_shape"))
    nodes.append(helper.make_node(
        "Reshape",
        inputs=["value_proj", "v_shape"],
        outputs=["value_reshaped"],
        name="reshape_v"
    ))
    
    # Transpose V: [batch, seq_len, num_kv_heads, head_dim] -> [batch, num_kv_heads, seq_len, head_dim]
    nodes.append(helper.make_node(
        "Transpose",
        inputs=["value_reshaped"],
        outputs=["value"],
        perm=[0, 2, 1, 3],
        name="transpose_v"
    ))
    value_infos.append(helper.make_tensor_value_info(
        "value", TensorProto.FLOAT,
        [batch_size, num_kv_heads, seq_len, head_dim]
    ))
    
    # ========================================================================
    # Step 3: Expand KV to match Q heads (GQA grouping)
    # ========================================================================
    
    if num_groups > 1:
        # Repeat K and V along head dimension: num_kv_heads -> num_q_heads
        # K: [batch, num_kv_heads, seq_len, head_dim] -> [batch, num_kv_heads, 1, seq_len, head_dim]
        k_unsqueeze_shape = np.array([batch_size, num_kv_heads, 1, seq_len, head_dim], dtype=np.int64)
        initializers.append(numpy_helper.from_array(k_unsqueeze_shape, name="k_unsqueeze_shape"))
        nodes.append(helper.make_node(
            "Reshape",
            inputs=["key", "k_unsqueeze_shape"],
            outputs=["key_unsqueezed"],
            name="unsqueeze_k"
        ))
        
        # Tile K: [batch, num_kv_heads, 1, seq_len, head_dim] -> [batch, num_kv_heads, num_groups, seq_len, head_dim]
        k_tile_repeats = np.array([1, 1, num_groups, 1, 1], dtype=np.int64)
        initializers.append(numpy_helper.from_array(k_tile_repeats, name="k_tile_repeats"))
        nodes.append(helper.make_node(
            "Tile",
            inputs=["key_unsqueezed", "k_tile_repeats"],
            outputs=["key_tiled"],
            name="tile_k"
        ))
        
        # Reshape K: [batch, num_kv_heads, num_groups, seq_len, head_dim] -> [batch, num_q_heads, seq_len, head_dim]
        k_final_shape = np.array([batch_size, num_q_heads, seq_len, head_dim], dtype=np.int64)
        initializers.append(numpy_helper.from_array(k_final_shape, name="k_final_shape"))
        nodes.append(helper.make_node(
            "Reshape",
            inputs=["key_tiled", "k_final_shape"],
            outputs=["key_expanded"],
            name="reshape_k_final"
        ))
        
        # Same for V
        v_unsqueeze_shape = np.array([batch_size, num_kv_heads, 1, seq_len, head_dim], dtype=np.int64)
        initializers.append(numpy_helper.from_array(v_unsqueeze_shape, name="v_unsqueeze_shape"))
        nodes.append(helper.make_node(
            "Reshape",
            inputs=["value", "v_unsqueeze_shape"],
            outputs=["value_unsqueezed"],
            name="unsqueeze_v"
        ))
        
        v_tile_repeats = np.array([1, 1, num_groups, 1, 1], dtype=np.int64)
        initializers.append(numpy_helper.from_array(v_tile_repeats, name="v_tile_repeats"))
        nodes.append(helper.make_node(
            "Tile",
            inputs=["value_unsqueezed", "v_tile_repeats"],
            outputs=["value_tiled"],
            name="tile_v"
        ))
        
        v_final_shape = np.array([batch_size, num_q_heads, seq_len, head_dim], dtype=np.int64)
        initializers.append(numpy_helper.from_array(v_final_shape, name="v_final_shape"))
        nodes.append(helper.make_node(
            "Reshape",
            inputs=["value_tiled", "v_final_shape"],
            outputs=["value_expanded"],
            name="reshape_v_final"
        ))
        
        key_for_attn = "key_expanded"
        value_for_attn = "value_expanded"
    else:
        # No grouping needed (standard MHA)
        key_for_attn = "key"
        value_for_attn = "value"
    
    # ========================================================================
    # Step 4: Compute Attention Scores (Q @ K^T)
    # ========================================================================
    
    # Transpose K: [batch, num_q_heads, seq_len, head_dim] -> [batch, num_q_heads, head_dim, seq_len]
    nodes.append(helper.make_node(
        "Transpose",
        inputs=[key_for_attn],
        outputs=["key_transposed"],
        perm=[0, 1, 3, 2],
        name="transpose_k_for_scores"
    ))
    
    # Attention scores = Q @ K^T
    # [batch, num_q_heads, seq_len, head_dim] @ [batch, num_q_heads, head_dim, seq_len]
    # -> [batch, num_q_heads, seq_len, seq_len]
    nodes.append(helper.make_node(
        "MatMul",
        inputs=["query", "key_transposed"],
        outputs=["attention_scores_raw"],
        name="compute_attention_scores"
    ))
    value_infos.append(helper.make_tensor_value_info(
        "attention_scores_raw", TensorProto.FLOAT,
        [batch_size, num_q_heads, seq_len, seq_len]
    ))
    
    # Scale by 1/sqrt(head_dim)
    scale_factor = np.array([1.0 / np.sqrt(head_dim)], dtype=np.float32)
    initializers.append(numpy_helper.from_array(scale_factor, name="scale_factor"))
    nodes.append(helper.make_node(
        "Mul",
        inputs=["attention_scores_raw", "scale_factor"],
        outputs=["attention_scores_scaled"],
        name="scale_scores"
    ))
    
    # Softmax over last dimension
    nodes.append(helper.make_node(
        "Softmax",
        inputs=["attention_scores_scaled"],
        outputs=["attention_probs"],
        axis=-1,
        name="softmax"
    ))
    value_infos.append(helper.make_tensor_value_info(
        "attention_probs", TensorProto.FLOAT,
        [batch_size, num_q_heads, seq_len, seq_len]
    ))
    
    # ========================================================================
    # Step 5: Apply Attention to V (Attention @ V)
    # ========================================================================
    
    # Context = attention_probs @ V
    # [batch, num_q_heads, seq_len, seq_len] @ [batch, num_q_heads, seq_len, head_dim]
    # -> [batch, num_q_heads, seq_len, head_dim]
    nodes.append(helper.make_node(
        "MatMul",
        inputs=["attention_probs", value_for_attn],
        outputs=["context"],
        name="apply_attention"
    ))
    value_infos.append(helper.make_tensor_value_info(
        "context", TensorProto.FLOAT,
        [batch_size, num_q_heads, seq_len, head_dim]
    ))
    
    # ========================================================================
    # Step 6: Reshape back to [batch, seq_len, hidden]
    # ========================================================================
    
    # Transpose: [batch, num_q_heads, seq_len, head_dim] -> [batch, seq_len, num_q_heads, head_dim]
    nodes.append(helper.make_node(
        "Transpose",
        inputs=["context"],
        outputs=["context_transposed"],
        perm=[0, 2, 1, 3],
        name="transpose_context"
    ))
    
    # Reshape: [batch, seq_len, num_q_heads, head_dim] -> [batch, seq_len, num_q_heads * head_dim]
    output_reshape_shape = np.array([batch_size, seq_len, num_q_heads * head_dim], dtype=np.int64)
    initializers.append(numpy_helper.from_array(output_reshape_shape, name="output_reshape_shape"))
    nodes.append(helper.make_node(
        "Reshape",
        inputs=["context_transposed", "output_reshape_shape"],
        outputs=["context_flat"],
        name="reshape_output"
    ))
    
    # ========================================================================
    # Step 7: Output Projection (1 MatMul)
    # ========================================================================
    
    # Output projection weight: [num_q_heads * head_dim, hidden_dim]
    o_proj_weight = np.random.randn(num_q_heads * head_dim, hidden_dim).astype(np.float32) * 0.02
    initializers.append(numpy_helper.from_array(o_proj_weight, name="o_proj_weight"))
    
    # output = context_flat @ o_proj_weight
    nodes.append(helper.make_node(
        "MatMul",
        inputs=["context_flat", "o_proj_weight"],
        outputs=["output"],
        name="output_projection"
    ))
    
    # Output
    outputs.append(helper.make_tensor_value_info(
        "output",
        TensorProto.FLOAT,
        [batch_size, seq_len, hidden_dim]
    ))
    
    # ========================================================================
    # Create the graph and model
    # ========================================================================
    
    graph_def = helper.make_graph(
        nodes,
        f"GQA_Attention_q{num_q_heads}_kv{num_kv_heads}",
        inputs,
        outputs,
        initializers,
        value_info=value_infos
    )
    
    model_def = helper.make_model(
        graph_def,
        producer_name="hipDNN_EP_Test_Suite",
        opset_imports=[helper.make_opsetid("", 17)]
    )
    
    # Check model
    onnx.checker.check_model(model_def)
    
    return model_def


def main():
    parser = argparse.ArgumentParser(description="Generate GQA attention test models")
    parser.add_argument("--output-dir", default=".", help="Output directory for models")
    parser.add_argument("--batch-size", type=int, default=2, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=128, help="Sequence length")
    parser.add_argument("--hidden-dim", type=int, default=768, help="Hidden dimension")
    args = parser.parse_args()
    
    # Test configurations
    configs = [
        # (name, num_q_heads, num_kv_heads, head_dim, description)
        ("gqa_small", 8, 2, 64, "Small GQA (8 Q heads, 2 KV heads)"),
        ("gqa_medium", 12, 4, 64, "Medium GQA (12 Q heads, 4 KV heads) - Llama-like"),
        ("gqa_large", 32, 8, 64, "Large GQA (32 Q heads, 8 KV heads)"),
        ("mha_standard", 12, 12, 64, "Standard MHA (no grouping)"),
    ]
    
    print("=" * 80)
    print("Generating GQA Attention Test Models")
    print("=" * 80)
    print()
    
    for name, num_q_heads, num_kv_heads, head_dim, description in configs:
        print(f"\n{description}")
        print("-" * 80)
        
        model = create_gqa_attention_model(
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            hidden_dim=args.hidden_dim,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim
        )
        
        output_path = f"{args.output_dir}/{name}.onnx"
        onnx.save(model, output_path)
        print(f"[OK] Saved: {output_path}")
        
        # Print statistics
        num_matmuls = sum(1 for node in model.graph.node if node.op_type == "MatMul")
        print(f"  MatMul operations: {num_matmuls}")
        print(f"  Total operations: {len(model.graph.node)}")
        print(f"  Model size: {len(model.SerializeToString()) / 1024:.1f} KB")
    
    print("\n" + "=" * 80)
    print("[OK] All models generated successfully!")
    print("=" * 80)
    print("\nThese models are perfect for testing hipBLAS-LT acceleration:")
    print("  - Heavy MatMul usage (Q/K/V projections + attention)")
    print("  - Representative of modern LLM attention")
    print("  - Various GQA configurations for comprehensive testing")
    print()


if __name__ == "__main__":
    main()

