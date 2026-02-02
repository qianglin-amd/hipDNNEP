#!/usr/bin/env python3
"""Extract a single operation from GQA model for profiling."""

import onnx
import numpy as np
from onnx import helper, TensorProto, numpy_helper

def extract_first_op_from_gqa(input_model_path, output_model_path):
    """Extract the first MatMul (Q projection) from GQA model."""
    
    # Load the full model
    model = onnx.load(input_model_path)
    
    print(f"Loaded model: {input_model_path}")
    print(f"Total nodes: {len(model.graph.node)}")
    
    # Find the first MatMul node (Q projection)
    first_matmul = None
    for node in model.graph.node:
        if node.op_type == "MatMul":
            first_matmul = node
            break
    
    if not first_matmul:
        raise ValueError("No MatMul node found in model")
    
    print(f"\nFirst MatMul node: {first_matmul.name}")
    print(f"  Inputs: {list(first_matmul.input)}")
    print(f"  Outputs: {list(first_matmul.output)}")
    
    # Get input shape from model graph input
    input_shape = None
    for inp in model.graph.input:
        if inp.name == first_matmul.input[0]:
            input_shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
            break
    
    # Get weight from initializers
    weight_tensor = None
    for init in model.graph.initializer:
        if init.name == first_matmul.input[1]:
            weight_tensor = init
            break
    
    if not weight_tensor:
        raise ValueError(f"Weight tensor not found: {first_matmul.input[1]}")
    
    weight_array = numpy_helper.to_array(weight_tensor)
    weight_shape = weight_array.shape
    
    print(f"\nInput shape: {input_shape}")
    print(f"Weight shape: {weight_shape}")
    
    # Calculate output shape
    # Input: [batch=1, seq=128, hidden=2880]
    # Weight: [2880, 4096]
    # Output: [batch=1, seq=128, 4096]
    output_shape = [input_shape[0], input_shape[1], weight_shape[1]]
    print(f"Output shape: {output_shape}")
    
    # Create standalone model with just this MatMul
    new_input = helper.make_tensor_value_info(
        "input",
        TensorProto.FLOAT,
        input_shape
    )
    
    new_output = helper.make_tensor_value_info(
        "output",
        TensorProto.FLOAT,
        output_shape
    )
    
    new_node = helper.make_node(
        "MatMul",
        inputs=["input", "weight"],
        outputs=["output"],
        name="q_projection_matmul"
    )
    
    new_weight = numpy_helper.from_array(weight_array, name="weight")
    
    new_graph = helper.make_graph(
        [new_node],
        "q_projection",
        [new_input],
        [new_output],
        [new_weight]
    )
    
    new_model = helper.make_model(new_graph, producer_name="extract_single_op")
    onnx.checker.check_model(new_model)
    
    # Save the new model
    onnx.save(new_model, output_model_path)
    print(f"\n[OK] Saved single-op model: {output_model_path}")
    print(f"Model size: {len(new_model.SerializeToString()) / (1024*1024):.2f} MB")
    
    # Print FLOP count
    batch, seq, hidden_in = input_shape
    hidden_out = weight_shape[1]
    flops = 2 * batch * seq * hidden_in * hidden_out
    print(f"\nFLOP count: {flops:,} ({flops/1e9:.3f} GFLOPs)")
    print(f"  = 2 × {batch} × {seq} × {hidden_in} × {hidden_out}")
    
    return {
        'input_shape': input_shape,
        'weight_shape': weight_shape,
        'output_shape': output_shape,
        'flops': flops
    }

if __name__ == "__main__":
    input_model = "test_models/gpt_oss_20b_gqa_layers/gqa_layer_00.onnx"
    output_model = "test_models/profile_ops/q_projection_matmul.onnx"
    
    import os
    os.makedirs("test_models/profile_ops", exist_ok=True)
    
    info = extract_first_op_from_gqa(input_model, output_model)
    
    print("\n" + "="*80)
    print("Next steps:")
    print("  1. Profile: python scripts/profile_single_op.py")
    print("  2. Optimize: Analyze bottlenecks and apply optimizations")

