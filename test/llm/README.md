# LLM GQA (Grouped Query Attention) Tests

## Overview

This directory contains test models and code for **Grouped Query Attention (GQA)**, a key component of modern Large Language Models (LLMs) like Llama 2, Mistral, and others.

## What is GQA?

**Grouped Query Attention** is an optimization of multi-head attention where:

- **Query heads** > **Key/Value heads**
- Multiple query heads **share** the same key/value heads
- Reduces KV cache size while maintaining model quality

### Architecture Comparison

| Type | Q Heads | KV Heads | Description |
|------|---------|----------|-------------|
| **MHA** (Multi-Head Attention) | 12 | 12 | Standard attention (1:1 ratio) |
| **GQA** (Grouped Query Attention) | 12 | 4 | 3 Q heads share 1 KV head (3:1 ratio) |
| **MQA** (Multi-Query Attention) | 12 | 1 | All Q heads share 1 KV head (12:1 ratio) |

### Benefits of GQA

1. **Reduced KV Cache**: 3-8x smaller cache for long sequences
2. **Faster Inference**: Less memory bandwidth during decoding
3. **Quality**: Better than MQA, close to MHA
4. **Used in Production**: Llama 2, Mistral, CodeLlama

## Test Models

This directory generates 4 test models:

### 1. `gqa_small.onnx`
- **Q Heads**: 8
- **KV Heads**: 2
- **Grouping**: 4:1 (each KV head serves 4 Q heads)
- **Use case**: Quick smoke test

### 2. `gqa_medium.onnx` (Llama-like)
- **Q Heads**: 12
- **KV Heads**: 4
- **Grouping**: 3:1
- **Use case**: Representative of Llama 2 7B/13B

### 3. `gqa_large.onnx`
- **Q Heads**: 32
- **KV Heads**: 8
- **Grouping**: 4:1
- **Use case**: Stress test for larger models

### 4. `mha_standard.onnx`
- **Q Heads**: 12
- **KV Heads**: 12
- **Grouping**: None (standard MHA)
- **Use case**: Baseline comparison

## Model Structure

Each model contains the following operations (all accelerated by hipBLAS-LT):

```
Input: [batch, seq_len, hidden_dim]
  ↓
1. Q Projection:    MatMul(hidden, q_weight) → [batch, seq_len, num_q_heads * head_dim]
2. K Projection:    MatMul(hidden, k_weight) → [batch, seq_len, num_kv_heads * head_dim]
3. V Projection:    MatMul(hidden, v_weight) → [batch, seq_len, num_kv_heads * head_dim]
  ↓
4. Reshape & Transpose Q, K, V to multi-head format
  ↓
5. Expand KV heads to match Q heads (GQA grouping)
  ↓
6. Attention Scores: MatMul(Q, K^T) → [batch, num_q_heads, seq_len, seq_len]
7. Softmax(scores / sqrt(head_dim))
  ↓
8. Attention Output: MatMul(attention_probs, V) → [batch, num_q_heads, seq_len, head_dim]
  ↓
9. Reshape & Transpose back
  ↓
10. Output Projection: MatMul(context, o_weight) → [batch, seq_len, hidden_dim]
```

**Total MatMul Operations per Model:**
- **4 large MatMuls**: Q/K/V projections + output projection
- **2 batched MatMuls**: Attention scores + attention output

All MatMuls are **GPU-accelerated** via hipBLAS-LT!

## Usage

### Generate Models

```bash
# From repository root
python test/llm/gen_gqa_model.py --output-dir test/llm

# Or with custom dimensions
python test/llm/gen_gqa_model.py \
    --batch-size 4 \
    --seq-len 256 \
    --hidden-dim 1024 \
    --output-dir test/llm
```

### Run Tests

#### Option 1: Standalone GQA test runner (Recommended for benchmarking)
```powershell
# Run gqa_large model for 30 seconds (default)
.\run_gqa_test_only.ps1

# Run specific model for custom duration
.\run_gqa_test_only.ps1 -Model gqa_medium -Duration 60

# Quick test with small model
.\run_gqa_test_only.ps1 -Model gqa_small -Duration 10

# See all options
.\run_gqa_test_only.ps1 -ShowHelp
```

**Available models:**
- `gqa_small` - 8 Q heads, 2 KV heads (smallest, fastest)
- `gqa_medium` - 12 Q heads, 4 KV heads (Llama-like, balanced)  
- `gqa_large` - 32 Q heads, 8 KV heads (largest, default)
- `mha_standard` - 12 heads, no grouping (standard MHA)

#### Option 2: Run all GQA tests
```powershell
.\run_gqa_tests.ps1
```

#### Option 3: Run specific GQA tests
```powershell
.\run_tests.ps1 -TestFilter "GQATest.*"
```

#### Option 4: Run individual test
```bash
# From build directory
cd C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo\test
.\hipdnn_ep_tests.exe --gtest_filter=GQATest.MediumGQA
```

### Rebuild Models

```powershell
# Force regenerate models
.\run_gqa_tests.ps1 -RegenerateModels

# Rebuild tests and regenerate models
.\run_gqa_tests.ps1 -Rebuild -RegenerateModels
```

## Test Output

### Standalone Test Runner Output

The standalone test runner (`run_gqa_test_only.ps1`) runs the model continuously for a specified duration and reports performance metrics:

```
Running GQA model: gqa_large.onnx
Test duration: 10 seconds
Input shape: [2, 128, 768]
Output size: 196608 elements

Test completed:
  Iterations: 528
  Total time: 10007.66 ms
  Avg latency: 18.95 ms
  Min latency: 17.00 ms
  Max latency: 33.58 ms
  Throughput: 52.76 inferences/sec
HipDNN GQA test run finished successfully.
```

### Unit Test Output

Each unit test runs the model **twice**:

1. **CPU Execution** (baseline)
2. **GPU Execution** (hipDNN EP with hipBLAS-LT)

Then compares outputs for numerical accuracy.

```
=== Testing Medium GQA (12 Q heads, 4 KV heads) - Llama-like ===
Running with CPU EP...
  Input shape: [2, 128, 768]
  Output size: 196608 elements
Running with HipDNN EP (GPU)...
  Input shape: [2, 128, 768]
  Output size: 196608 elements
  Max difference: 0.000123
  Max abs value: 2.451
  Relative error: 0.005%
✓ Medium GQA test passed!
```

## Performance Considerations

### Why GQA is Perfect for hipBLAS-LT Testing

1. **MatMul-Heavy**: 6 major MatMul operations per forward pass
2. **Various Sizes**: Different matrix dimensions test various code paths
3. **Batched Operations**: Tests batched MatMul performance
4. **Real-World**: Mirrors actual LLM inference workload

### Expected Performance

On a typical AMD GPU (e.g., Radeon 860M):

| Operation | CPU Time | GPU Time | Speedup |
|-----------|----------|----------|---------|
| Q/K/V Projections | ~5ms | ~0.5ms | 10x |
| Attention Scores | ~3ms | ~0.3ms | 10x |
| Attention Output | ~3ms | ~0.3ms | 10x |
| Output Projection | ~5ms | ~0.5ms | 10x |
| **Total** | **~16ms** | **~1.6ms** | **~10x** |

*Note: Actual numbers depend on batch size, sequence length, and GPU model.*

## Files

```
test/llm/
├── README.md              # This file
├── gen_gqa_model.py       # Model generation script
├── test_gqa.cc            # C++ unit test code (GoogleTest)
├── run_gqa_test.cc        # Standalone test runner (time-based)
├── benchmark_gqa.cc       # Benchmark executable (advanced profiling)
├── CMakeLists.txt         # Build configuration
└── (generated models)
    ├── gqa_small.onnx
    ├── gqa_medium.onnx
    ├── gqa_large.onnx
    └── mha_standard.onnx

Repository root:
├── run_gqa_test_only.ps1  # PowerShell script to run standalone test
├── run_gqa_tests.ps1      # PowerShell script to run all GQA tests
└── run_tests.ps1          # PowerShell script to run all tests
```

## Technical Details

### Model Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `batch_size` | 2 | Number of sequences |
| `seq_len` | 128 | Sequence length (tokens) |
| `hidden_dim` | 768 | Hidden dimension (BERT-base size) |
| `head_dim` | 64 | Dimension per attention head |

### ONNX Opset

Models use **ONNX Opset 17** for compatibility with:
- Modern ONNX features
- ONNXRuntime 1.17+
- hipDNN EP

### Numerical Accuracy

Tests validate that GPU output matches CPU output within:
- **Absolute Error**: < 0.001
- **Relative Error**: < 0.1%

This ensures hipBLAS-LT produces correct results for attention operations.

## Troubleshooting

### Models Not Generated

**Error:** `FileNotFoundError: gqa_small.onnx`

**Solution:**
```powershell
.\run_gqa_tests.ps1 -RegenerateModels
```

### Import Errors

**Error:** `ModuleNotFoundError: No module named 'onnx'`

**Solution:**
```bash
python -m pip install numpy onnx
```

### Large Numerical Differences

**Error:** `GPU output differs too much from CPU output`

**Possible causes:**
1. hipBLAS-LT not properly initialized
2. Memory corruption
3. Wrong GPU architecture setting

**Solution:**
- Check build logs for warnings
- Verify `CMAKE_HIP_ARCHITECTURES=gfx1152` in CMake configuration
- Rebuild with `-DCMAKE_BUILD_TYPE=Debug` for more info

## References

- **GQA Paper**: [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
- **Llama 2**: Uses GQA with various Q/KV ratios
- **hipBLAS-LT**: AMD's optimized BLAS library for matrix operations
- **ONNXRuntime**: [Execution Provider API](https://onnxruntime.ai/docs/execution-providers/)

## Future Work

Potential enhancements:

1. **KV Cache**: Add incremental decoding with cached keys/values
2. **Rotary Embeddings**: Add RoPE (used in Llama, GPT-NeoX)
3. **Flash Attention**: Memory-efficient attention implementation
4. **Benchmarking**: Add performance profiling
5. **Larger Models**: Test with Llama 2 13B/70B dimensions

---

**Created:** January 29, 2026  
**For:** Testing hipDNN EP with modern LLM attention mechanisms







