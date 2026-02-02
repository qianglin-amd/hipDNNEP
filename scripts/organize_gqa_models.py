#!/usr/bin/env python3
"""Organize GQA models - keep representative subset, move rest."""

import os
import shutil

model_dir = "test_models/gpt_oss_20b_gqa_layers"
extra_dir = "test_models/gpt_oss_20b_gqa_layers_extra"

# Models to KEEP (representative subset from different parts of the model)
# Early, middle, and late layers show different learned patterns
models_to_keep = [
    "gqa_layer_00.onnx",  # First layer
    "gqa_layer_06.onnx",  # Early layer
    "gqa_layer_12.onnx",  # Middle layer
    "gqa_layer_18.onnx",  # Late layer
    "gqa_layer_23.onnx",  # Last layer
]

print("Organizing GQA models...")
print("=" * 80)

# Get all model files
all_models = sorted([f for f in os.listdir(model_dir) if f.endswith('.onnx')])

models_to_move = [m for m in all_models if m not in models_to_keep]

print(f"\nTotal models: {len(all_models)}")
print(f"Models to KEEP: {len(models_to_keep)}")
print(f"Models to MOVE: {len(models_to_move)}")

print("\nModels being KEPT (representative layers):")
for m in models_to_keep:
    print(f"  - {m}")

print(f"\nModels being MOVED to '{extra_dir}':")
for m in models_to_move:
    print(f"  - {m}")

# Create extra directory if it doesn't exist
if not os.path.exists(extra_dir):
    os.makedirs(extra_dir)
    print(f"\nCreated directory: {extra_dir}")

# Move files
print("\nMoving files...")
for model_file in models_to_move:
    src = os.path.join(model_dir, model_file)
    dst = os.path.join(extra_dir, model_file)
    shutil.move(src, dst)
    print(f"  Moved: {model_file}")

print("\n" + "=" * 80)
print("DONE!")
print("=" * 80)

print(f"\nMain folder ({model_dir}):")
print(f"  Contains: {len(models_to_keep)} representative models for testing")
remaining = sorted([f for f in os.listdir(model_dir) if f.endswith('.onnx')])
for m in remaining:
    print(f"    - {m}")

print(f"\nExtra folder ({extra_dir}):")
print(f"  Contains: {len(models_to_move)} additional layers (same topology, different weights)")
print(f"  Use these if you need more weight variation testing")

print("\nWhy this organization?")
print("  - All 24 models have IDENTICAL graph structure/topology")
print("  - Only the weight values differ (different transformer layers)")
print("  - Keeping 5 representative layers is sufficient for EP testing")
print("  - Extra layers available if needed for weight distribution analysis")

