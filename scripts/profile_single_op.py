#!/usr/bin/env python3
"""Profile a single operation using ONNX Runtime with hipDNN EP."""

import onnxruntime as ort
import numpy as np
import time
import sys
import os

def profile_op(model_path, num_warmup=10, num_iterations=100):
    """Profile a single operation with detailed timing."""
    
    print("="*80)
    print("SINGLE OPERATION PROFILER")
    print("="*80)
    print(f"\nModel: {model_path}")
    
    # Register hipDNN EP
    hipdnn_ep_lib = os.path.abspath("build/hipDNNEP/Windows-RelWithDebInfo/hipdnn_ep.dll")
    if not os.path.exists(hipdnn_ep_lib):
        # Try relative path
        hipdnn_ep_lib = "C:/Users/linqiang/2026-src/build/hipDNNEP/Windows-RelWithDebInfo/hipdnn_ep.dll"
    
    print(f"HipDNN EP library: {hipdnn_ep_lib}")
    
    # Session options
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_profiling = True
    so.optimized_model_filepath = "profiled_model.onnx"
    
    # Register EP
    try:
        ort.capi._pybind_state.register_execution_provider_library("HipDNN", hipdnn_ep_lib)
        print("[OK] HipDNN EP registered")
    except Exception as e:
        print(f"[WARNING] Failed to register HipDNN EP: {e}")
    
    # Create session with HipDNN EP
    providers = ['HipDNNExecutionProvider', 'CPUExecutionProvider']
    try:
        sess = ort.InferenceSession(model_path, so, providers=providers)
        print(f"[OK] Session created with providers: {sess.get_providers()}")
    except Exception as e:
        print(f"[ERROR] Failed to create session: {e}")
        return
    
    # Get input/output info
    input_name = sess.get_inputs()[0].name
    input_shape = sess.get_inputs()[0].shape
    output_name = sess.get_outputs()[0].name
    output_shape = sess.get_outputs()[0].shape
    
    print(f"\nInput: {input_name} {input_shape}")
    print(f"Output: {output_name} {output_shape}")
    
    # Create random input
    input_data = np.random.randn(*input_shape).astype(np.float32)
    
    print(f"\n{'='*80}")
    print("WARMUP PHASE")
    print(f"{'='*80}")
    print(f"Running {num_warmup} warmup iterations...")
    
    for i in range(num_warmup):
        output = sess.run([output_name], {input_name: input_data})
        if i == 0:
            print(f"  First output shape: {output[0].shape}")
    
    print(f"[OK] Warmup complete")
    
    print(f"\n{'='*80}")
    print("BENCHMARK PHASE")
    print(f"{'='*80}")
    print(f"Running {num_iterations} iterations...")
    
    latencies = []
    
    for i in range(num_iterations):
        start = time.perf_counter()
        output = sess.run([output_name], {input_name: input_data})
        end = time.perf_counter()
        
        latency_ms = (end - start) * 1000
        latencies.append(latency_ms)
        
        if (i + 1) % 20 == 0:
            print(f"  Completed {i+1}/{num_iterations} iterations...")
    
    # Calculate statistics
    latencies = np.array(latencies)
    mean_lat = np.mean(latencies)
    std_lat = np.std(latencies)
    min_lat = np.min(latencies)
    max_lat = np.max(latencies)
    p50_lat = np.percentile(latencies, 50)
    p95_lat = np.percentile(latencies, 95)
    p99_lat = np.percentile(latencies, 99)
    
    print(f"\n{'='*80}")
    print("PROFILING RESULTS")
    print(f"{'='*80}")
    print(f"\nLatency Statistics (ms):")
    print(f"  Mean:   {mean_lat:.3f}")
    print(f"  Std:    {std_lat:.3f}")
    print(f"  Min:    {min_lat:.3f}")
    print(f"  Max:    {max_lat:.3f}")
    print(f"  P50:    {p50_lat:.3f}")
    print(f"  P95:    {p95_lat:.3f}")
    print(f"  P99:    {p99_lat:.3f}")
    
    # Calculate throughput
    throughput = 1000 / mean_lat
    print(f"\nThroughput: {throughput:.2f} ops/sec")
    
    # Calculate FLOP rate
    batch, seq, hidden_in = input_shape
    hidden_out = output_shape[-1]
    flops = 2 * batch * seq * hidden_in * hidden_out
    gflops = flops / 1e9
    tflops_per_sec = (gflops / mean_lat) * 1000
    
    print(f"\nComputational Performance:")
    print(f"  FLOPs per op: {gflops:.3f} GFLOPs")
    print(f"  Achieved:     {tflops_per_sec:.3f} TFLOPs/sec")
    
    # GPU theoretical peak (estimate for Radeon 860M)
    theoretical_peak_tflops = 5.0  # Estimated FP32 peak
    efficiency = (tflops_per_sec / theoretical_peak_tflops) * 100
    
    print(f"  Theoretical:  {theoretical_peak_tflops:.1f} TFLOPs/sec (estimated)")
    print(f"  Efficiency:   {efficiency:.1f}%")
    
    # Memory bandwidth analysis
    input_bytes = batch * seq * hidden_in * 4  # float32
    weight_bytes = hidden_in * hidden_out * 4
    output_bytes = batch * seq * hidden_out * 4
    total_bytes = input_bytes + weight_bytes + output_bytes
    
    bandwidth_gb_per_sec = (total_bytes / 1e9) / (mean_lat / 1000)
    theoretical_bandwidth = 96.0  # GB/s for LPDDR5X
    bandwidth_efficiency = (bandwidth_gb_per_sec / theoretical_bandwidth) * 100
    
    print(f"\nMemory Bandwidth:")
    print(f"  Bytes per op: {total_bytes / 1e6:.2f} MB")
    print(f"  Achieved:     {bandwidth_gb_per_sec:.2f} GB/s")
    print(f"  Theoretical:  {theoretical_bandwidth:.1f} GB/s")
    print(f"  Efficiency:   {bandwidth_efficiency:.1f}%")
    
    # Arithmetic intensity
    arithmetic_intensity = flops / total_bytes
    print(f"\nArithmetic Intensity: {arithmetic_intensity:.2f} FLOPs/byte")
    
    if arithmetic_intensity > 10:
        print("  → Compute-bound operation (good for GPU)")
    elif arithmetic_intensity > 1:
        print("  → Balanced operation")
    else:
        print("  → Memory-bound operation")
    
    # Get profiling results
    prof_file = sess.end_profiling()
    print(f"\nONNX Runtime profiling saved to: {prof_file}")
    
    print(f"\n{'='*80}")
    print("BOTTLENECK ANALYSIS")
    print(f"{'='*80}")
    
    # Identify bottlenecks
    if efficiency < 10:
        print("\n⚠️  LOW GPU EFFICIENCY (<10%)")
        print("Possible reasons:")
        print("  - Small batch size (batch=1) doesn't saturate GPU")
        print("  - Kernel launch overhead")
        print("  - Memory transfer overhead")
        print("  - GPU not fully utilized")
    elif efficiency < 30:
        print("\n⚠️  MODERATE GPU EFFICIENCY (10-30%)")
        print("Possible reasons:")
        print("  - Suboptimal matrix dimensions")
        print("  - Memory access patterns")
        print("  - Limited parallelism")
    else:
        print("\n✓ GOOD GPU EFFICIENCY (>30%)")
    
    if bandwidth_efficiency > 50:
        print("\n⚠️  HIGH MEMORY BANDWIDTH USAGE (>50%)")
        print("Operation may be memory-bound")
    
    print(f"\n{'='*80}")
    print("OPTIMIZATION RECOMMENDATIONS")
    print(f"{'='*80}")
    
    print("\n1. Increase Batch Size:")
    print(f"   Current: batch={batch}")
    print("   Recommended: batch=8 or 16")
    print("   Expected speedup: 3-5x")
    
    print("\n2. Use Tensor Cores (if available):")
    print("   - Use float16 instead of float32")
    print("   - Expected speedup: 2x")
    
    print("\n3. Kernel Fusion:")
    print("   - Fuse MatMul with subsequent operations")
    print("   - Reduces memory transfers")
    
    print("\n4. Optimize Memory Layout:")
    print("   - Ensure weights are contiguous")
    print("   - Use optimal matrix shapes for GPU")
    
    return {
        'mean_latency_ms': mean_lat,
        'throughput': throughput,
        'tflops_per_sec': tflops_per_sec,
        'efficiency': efficiency,
        'bandwidth_gb_per_sec': bandwidth_gb_per_sec,
        'latencies': latencies
    }

if __name__ == "__main__":
    model_path = "test_models/profile_ops/q_projection_matmul.onnx"
    
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        print("Please run: python scripts/extract_single_op.py first")
        sys.exit(1)
    
    results = profile_op(model_path, num_warmup=10, num_iterations=100)

