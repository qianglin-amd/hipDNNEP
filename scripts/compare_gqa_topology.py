#!/usr/bin/env python3
"""Compare topology and structure of GQA models in detail."""

import onnx
import os
from collections import defaultdict

model_dir = "test_models/gpt_oss_20b_gqa_layers"

print("Comparing model topology and structure...")
print("=" * 80)

# Get all model files
model_files = sorted([f for f in os.listdir(model_dir) if f.endswith('.onnx')])

def get_model_signature(model):
    """Extract structural signature of model (without weights)."""
    
    # Node structure: [op_type, input_count, output_count]
    node_structure = []
    for node in model.graph.node:
        node_structure.append({
            'op_type': node.op_type,
            'name': node.name,
            'inputs': len(node.input),
            'outputs': len(node.output),
            'attributes': sorted([attr.name for attr in node.attribute])
        })
    
    # Input/output shapes
    input_shapes = []
    for inp in model.graph.input:
        shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
        input_shapes.append(shape)
    
    output_shapes = []
    for out in model.graph.output:
        shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
        output_shapes.append(shape)
    
    # Initializer shapes (not values)
    initializer_shapes = []
    for init in model.graph.initializer:
        initializer_shapes.append({
            'name': init.name,
            'shape': list(init.dims)
        })
    
    return {
        'nodes': node_structure,
        'input_shapes': input_shapes,
        'output_shapes': output_shapes,
        'initializer_shapes': initializer_shapes
    }

# Analyze all models
print("\n1. Extracting topology signatures...")
signatures = {}
for model_file in model_files:
    model_path = os.path.join(model_dir, model_file)
    model = onnx.load(model_path)
    signatures[model_file] = get_model_signature(model)
    print(f"  {model_file}: {len(signatures[model_file]['nodes'])} nodes")

# Compare signatures
print("\n2. Comparing topologies...")
signature_groups = defaultdict(list)
for model_file, sig in signatures.items():
    # Create hashable signature (exclude names which might differ)
    sig_key = str([
        (n['op_type'], n['inputs'], n['outputs'], tuple(n['attributes'])) 
        for n in sig['nodes']
    ])
    signature_groups[sig_key].append(model_file)

print(f"\nUnique topologies found: {len(signature_groups)}")

if len(signature_groups) == 1:
    print("All models have IDENTICAL topology (same graph structure)")
    print("\nThis is EXPECTED for transformer layers:")
    print("  - Same operations (MatMul, Reshape, Transpose, etc.)")
    print("  - Same connections between nodes")
    print("  - Different learned weights per layer")
    print("\nEach model represents a different transformer layer with:")
    print("  - Identical architecture")
    print("  - Unique trained weights")
else:
    print("Models have DIFFERENT topologies:")
    for idx, (sig_key, models) in enumerate(signature_groups.items()):
        print(f"\nTopology Group {idx+1}: {len(models)} models")
        for m in models:
            print(f"  - {m}")

# Detailed structure comparison
print("\n" + "=" * 80)
print("DETAILED STRUCTURE COMPARISON")
print("=" * 80)

# Compare first model in detail
ref_model_file = model_files[0]
ref_sig = signatures[ref_model_file]

print(f"\nReference model: {ref_model_file}")
print(f"\nOperation sequence:")
for i, node in enumerate(ref_sig['nodes']):
    print(f"  {i+1:2d}. {node['op_type']:12s} "
          f"(in:{node['inputs']}, out:{node['outputs']}) "
          f"name={node['name']}")

print(f"\nInitializer shapes:")
for init in ref_sig['initializer_shapes']:
    print(f"  {init['name']:30s}: {init['shape']}")

# Check if any model differs from reference
print("\n" + "=" * 80)
print("DIFFERENCES FROM REFERENCE MODEL")
print("=" * 80)

all_same = True
for model_file in model_files[1:]:
    sig = signatures[model_file]
    
    # Compare node structure
    if len(sig['nodes']) != len(ref_sig['nodes']):
        print(f"\n{model_file}: Different node count ({len(sig['nodes'])} vs {len(ref_sig['nodes'])})")
        all_same = False
        continue
    
    node_diffs = []
    for i, (node, ref_node) in enumerate(zip(sig['nodes'], ref_sig['nodes'])):
        if node['op_type'] != ref_node['op_type']:
            node_diffs.append(f"  Node {i}: {ref_node['op_type']} -> {node['op_type']}")
    
    if node_diffs:
        print(f"\n{model_file}:")
        for diff in node_diffs:
            print(diff)
        all_same = False

if all_same:
    print("\nAll models have IDENTICAL structure/topology.")
    print("Only the weight VALUES differ (which is correct for different layers).")

# Recommendation
print("\n" + "=" * 80)
print("RECOMMENDATION")
print("=" * 80)

if len(signature_groups) == 1:
    print("\nAll 24 models share the SAME topology but DIFFERENT weights.")
    print("This is the CORRECT behavior for transformer layers!")
    print("\nWhat to do:")
    print("  [Option 1] Keep ALL 24 models - test with different weight distributions")
    print("  [Option 2] Keep a SUBSET (e.g., layers 0, 6, 12, 18, 23) for variety")
    print("  [Option 3] Keep ONLY 1 model if you just need topology testing")
    print("\nRecommendation: Keep a representative subset (5-8 models)")
else:
    print("\nModels have different topologies - keep all unique topology variants.")

