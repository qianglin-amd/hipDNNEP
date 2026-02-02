#!/usr/bin/env python3
"""Check if any extracted GQA models are duplicates."""

import onnx
import numpy as np
import os
import hashlib
from collections import defaultdict

model_dir = "test_models/gpt_oss_20b_gqa_layers"

print("Analyzing all 24 GQA models for duplicates...")
print("=" * 80)

# Get all model files
model_files = sorted([f for f in os.listdir(model_dir) if f.endswith('.onnx')])

# Strategy 1: Quick hash of serialized model
print("\n1. Computing model hashes...")
model_hashes = {}
hash_to_models = defaultdict(list)

for model_file in model_files:
    model_path = os.path.join(model_dir, model_file)
    
    # Read raw bytes and compute hash
    with open(model_path, 'rb') as f:
        model_bytes = f.read()
        model_hash = hashlib.sha256(model_bytes).hexdigest()
    
    model_hashes[model_file] = model_hash
    hash_to_models[model_hash].append(model_file)
    
    # Also get file size
    file_size_mb = len(model_bytes) / (1024 * 1024)
    print(f"  {model_file}: {file_size_mb:.2f} MB, hash: {model_hash[:16]}...")

# Strategy 2: Compare weight values
print("\n2. Comparing model weights...")
weight_fingerprints = {}

for model_file in model_files:
    model_path = os.path.join(model_dir, model_file)
    model = onnx.load(model_path)
    
    # Extract all weight tensors and compute fingerprint
    weight_values = []
    for init in model.graph.initializer:
        tensor = onnx.numpy_helper.to_array(init)
        # Compute stats: mean, std, min, max, sum
        weight_values.append({
            'name': init.name,
            'shape': tensor.shape,
            'mean': float(np.mean(tensor)),
            'std': float(np.std(tensor)),
            'min': float(np.min(tensor)),
            'max': float(np.max(tensor)),
            'sum': float(np.sum(tensor))
        })
    
    # Create fingerprint from weight stats
    fingerprint = str(sorted([(w['name'], w['mean'], w['std']) for w in weight_values]))
    weight_fingerprints[model_file] = fingerprint
    
    print(f"  {model_file}: {len(weight_values)} weight tensors")

# Strategy 3: Group by weight fingerprint
print("\n3. Grouping by weight fingerprint...")
fingerprint_to_models = defaultdict(list)
for model_file, fingerprint in weight_fingerprints.items():
    fingerprint_to_models[fingerprint].append(model_file)

# Report results
print("\n" + "=" * 80)
print("ANALYSIS RESULTS")
print("=" * 80)

print(f"\nTotal models: {len(model_files)}")
print(f"Unique by file hash: {len(hash_to_models)}")
print(f"Unique by weight fingerprint: {len(fingerprint_to_models)}")

# Check for duplicates by hash
duplicates_by_hash = {h: models for h, models in hash_to_models.items() if len(models) > 1}
if duplicates_by_hash:
    print("\n⚠️  EXACT DUPLICATES FOUND (identical file hash):")
    for hash_val, models in duplicates_by_hash.items():
        print(f"  Hash {hash_val[:16]}...: {len(models)} models")
        for m in models:
            print(f"    - {m}")
else:
    print("\n✓ No exact duplicates found (all file hashes are unique)")

# Check for duplicates by weight fingerprint
duplicates_by_weights = {fp: models for fp, models in fingerprint_to_models.items() if len(models) > 1}
if duplicates_by_weights:
    print("\n⚠️  WEIGHT DUPLICATES FOUND (same weight values):")
    for idx, (fingerprint, models) in enumerate(duplicates_by_weights.items()):
        print(f"  Group {idx+1}: {len(models)} models with identical weights")
        for m in models:
            print(f"    - {m}")
else:
    print("\n✓ No weight duplicates found (all models have unique weights)")

# Detailed comparison of first few models
print("\n" + "=" * 80)
print("DETAILED WEIGHT COMPARISON (first 3 models)")
print("=" * 80)

for model_file in model_files[:3]:
    model_path = os.path.join(model_dir, model_file)
    model = onnx.load(model_path)
    
    print(f"\n{model_file}:")
    
    # Show Q/K/V/O projection weight stats
    for init in model.graph.initializer:
        if 'proj' in init.name.lower() or 'weight' in init.name.lower():
            tensor = onnx.numpy_helper.to_array(init)
            print(f"  {init.name}: shape={tensor.shape}, "
                  f"mean={np.mean(tensor):.6f}, std={np.std(tensor):.6f}, "
                  f"min={np.min(tensor):.6f}, max={np.max(tensor):.6f}")

# Generate move script if duplicates found
if duplicates_by_hash or duplicates_by_weights:
    print("\n" + "=" * 80)
    print("RECOMMENDATION")
    print("=" * 80)
    
    # Identify models to keep vs move
    models_to_keep = set()
    models_to_move = set()
    
    # For each duplicate group, keep first one, move rest
    for models in duplicates_by_hash.values():
        models_to_keep.add(models[0])
        models_to_move.update(models[1:])
    
    for models in duplicates_by_weights.values():
        if models[0] not in models_to_keep:  # Only if not already handled
            models_to_keep.add(models[0])
            models_to_move.update(models[1:])
    
    print(f"\nKeep: {len(models_to_keep)} unique models")
    print(f"Move: {len(models_to_move)} duplicate models")
    
    if models_to_move:
        print("\nModels to move to 'duplicates' folder:")
        for m in sorted(models_to_move):
            print(f"  - {m}")
        
        # Ask if we should create the move script
        print("\nReady to create move script? (The script will be saved)")
else:
    print("\n✓ All models are unique - no action needed!")

