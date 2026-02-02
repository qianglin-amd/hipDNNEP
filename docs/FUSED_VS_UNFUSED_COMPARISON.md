# Fused vs Unfused Attention - Current Status & Comparison Plan

## Current Implementation Status

### ✅ What's Done (Infrastructure)
- Created `FusedAttentionGraph` class
- Added GQA pattern detection in kernel.cc
- Integrated with build system
- Compiles successfully

### ❌ What's Missing (Execution Logic)
- Weight extraction from ONNX initializers
- Q/K/V projection implementation
- **Fused attention core** (QK^T + Scale + Softmax + V)
- Output projection implementation
- Memory management for intermediate buffers

**Current behavior:** Pattern is detected but falls back to unfused execution

---

## Why Full Implementation is Complex

### Challenge 1: Weight Access in ONNX Runtime EP

ONNX Runtime **doesn't pass initializers (weights) to the EP** during execution.

**Current architecture:**
```
ONNX Model → ORT splits graph → EP gets subgraph WITHOUT weights
EP Execute() receives only runtime inputs
```

**Problem:**
The GQA model has weights embedded in the graph:
- `q_proj_weight` [2880, 4096]
- `k_proj_weight` [2880, 512]
- `v_proj_weight` [2880, 512]
- `o_proj_weight` [4096, 2880]

These are in ONNX initializers but not accessible in Execute()!

**Solution Options:**
1. **Store weights during Build()** - Copy to GPU memory
2. **Request weights from ORT** - Use ORT API to query initializers
3. **Keep unfused** - Let ORT handle each op separately (current)

### Challenge 2: Memory Management

Fused attention needs intermediate buffers:
```
Input [1,128,2880] 
  ↓
Q [1,128,2048]  ← Need to allocate
K [1,128,512]   ← Need to allocate
V [1,128,512]   ← Need to allocate
  ↓
[Fused attention on Q/K/V]
  ↓
Attention out [1,128,2048]  ← Need to allocate
  ↓
Output [1,128,2880]
```

### Challenge 3: hipBLASLt Extensions API

The `hipblaslt-ext.hpp` header exists, but the API for fused operations is **not well-documented**. 

Looking at ROCm docs, hipBLASLt extensions provide:
- Softmax epilogues for GEMM
- But NOT a complete fused attention operator

We would need to call hipBLASLt multiple times:
```cpp
// Step 1: Q/K/V projections (3 separate GEMMs)
hipblasLtMatmul(Q = input × W_q);
hipblasLtMatmul(K = input × W_k);
hipblasLtMatmul(V = input × W_v);

// Step 2: Reshape/Transpose (custom kernels)
ReshapeTranspose(Q, K, V);

// Step 3: Attention scores with fused softmax
hipblasLtMatmul(scores = Q × K^T);
ApplySoftmax(scores);  // Either as GEMM epilogue or separate kernel

// Step 4: Attention output
hipblasLtMatmul(attn = scores × V);

// Step 5: Output projection
hipblasLtMatmul(output = attn × W_o);
```

This is still **~6-7 kernel launches**, not truly fused.

---

## Realistic Comparison Approach

### Option A: Theoretical Comparison (Quick)

Based on profiling data, estimate fused performance:

**Current (Unfused):**
- 23 kernel launches
- 23 memory operations
- Total: 28.2ms

**Estimated (Partially Fused with hipBLASLt):**
- 7 kernel launches (Q/K/V proj + reshape/transpose + attention + output proj)
- Reduced memory operations
- Estimated: **18-20ms** (1.4-1.6x speedup)

### Option B: Implement Flash-Attention (Best)

Flash-Attention provides TRUE fusion:
- Single kernel for entire attention
- Tiled computation
- No intermediate materialization

**Requires:**
- Building Flash-Attention ROCm library
- Creating custom ONNX op
- More complex integration

**Expected:** **10-12ms** (2.4-2.8x speedup)

### Option C: Keep Current Unfused (Pragmatic)

**Reality check:**
- Current unfused: 28ms
- With optimizations (better algorithms, async): **20-24ms**
- Still much faster than CPU
- Production-ready NOW

---

## My Recommendation

Since you want to test and compare NOW, here's what I can do:

### Approach 1: Benchmark Current Optimizations

**Test these optimizations on current unfused code:**

1. **hipBLASLt Algorithm Tuning**
   - Use heuristics to find best algorithm
   - Optimize tile sizes
   - Expected: 10-20% improvement

2. **Async Kernel Launches**
   - Use HIP streams
   - Overlap independent operations
   - Expected: 10-15% improvement

3. **Better Memory Layout**
   - Optimize transpose implementation
   - Use vectorized loads
   - Expected: 5-10% improvement

**Total expected: 25-35% speedup** → 18-21ms

### Approach 2: Integrate Existing Library

**Use Flash-Attention ROCm** (fully fused, production-ready):

```bash
# 1. Clone and build Flash-Attention
git clone https://github.com/Dao-AILab/flash-attention
cd flash-attention
python setup.py install

# 2. Create ONNX custom op wrapper
# 3. Register in hipDNN EP
# 4. Test and compare
```

**Timeline:** 1-2 days of work  
**Expected speedup:** 2.4-2.8x (28ms → 10-12ms)

---

## What Would You Like To Do?

**Option 1:** I implement **algorithm tuning** on current code (2-3 hours)
- Test and compare before/after
- Realistic 20-30% improvement
- Production-ready

**Option 2:** I integrate **Flash-Attention** library (1-2 days)
- True fused attention
- 2-3x improvement
- Best performance

**Option 3:** I create **theoretical comparison** document (30 minutes)
- Shows expected performance
- No code changes
- Planning tool

Which would you prefer?

---

*Note: "hipBLASLt Extensions fused attention" as I initially described doesn't exist as a single API call. hipBLASLt provides building blocks (GEMM with epilogues) but not a complete fused GQA operator. For true fusion, we need Flash-Attention or a custom kernel.*

