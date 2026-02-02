#!/usr/bin/env python3
"""Analyze ONNX Runtime profiling JSON output."""

import json
import sys
from collections import defaultdict

def analyze_profile(json_file):
    """Analyze ORT profiling JSON and extract per-operation timing."""
    
    with open(json_file, 'r') as f:
        profile_data = json.load(f)
    
    print("="*80)
    print("ONNX RUNTIME PROFILING ANALYSIS")
    print("="*80)
    print(f"\nProfile file: {json_file}")
    
    # Extract events
    if isinstance(profile_data, list):
        events = profile_data
    elif isinstance(profile_data, dict) and 'traceEvents' in profile_data:
        events = profile_data['traceEvents']
    else:
        print("ERROR: Unexpected profile format")
        return
    
    print(f"Total events: {len(events)}")
    
    # Group events by operation type
    op_timings = defaultdict(list)
    node_timings = {}
    
    for event in events:
        if event.get('cat') == 'Node' and 'dur' in event:
            name = event.get('name', 'unknown')
            duration_us = event['dur']  # microseconds
            
            # Parse op type from name (format: "op_name_node_index")
            parts = name.split('_')
            if len(parts) >= 1:
                op_type = parts[0]
                op_timings[op_type].append(duration_us)
                node_timings[name] = duration_us
    
    if not op_timings:
        print("\nNo operation timing data found in profile.")
        print("Make sure profiling was enabled in the session.")
        return
    
    print(f"\n{'='*80}")
    print("PER-OPERATION TIMING SUMMARY")
    print(f"{'='*80}")
    print(f"\n{'Operation':<20} {'Count':>8} {'Total (ms)':>12} {'Avg (ms)':>12} {'Min (ms)':>12} {'Max (ms)':>12} {'% Time':>8}")
    print("-"*80)
    
    # Calculate total time
    total_time_us = sum(sum(times) for times in op_timings.values())
    
    # Sort by total time (descending)
    sorted_ops = sorted(op_timings.items(), key=lambda x: sum(x[1]), reverse=True)
    
    for op_type, times in sorted_ops:
        count = len(times)
        total_ms = sum(times) / 1000
        avg_ms = total_ms / count
        min_ms = min(times) / 1000
        max_ms = max(times) / 1000
        percent = (sum(times) / total_time_us) * 100
        
        print(f"{op_type:<20} {count:>8} {total_ms:>12.3f} {avg_ms:>12.3f} {min_ms:>12.3f} {max_ms:>12.3f} {percent:>7.1f}%")
    
    print("-"*80)
    print(f"{'TOTAL':<20} {len(node_timings):>8} {total_time_us/1000:>12.3f} {'':>12} {'':>12} {'':>12} {'100.0%':>8}")
    
    # Show individual node timings
    print(f"\n{'='*80}")
    print("PER-NODE TIMING DETAILS")
    print(f"{'='*80}")
    print(f"\n{'Node Name':<40} {'Time (ms)':>12} {'% Total':>10}")
    print("-"*80)
    
    sorted_nodes = sorted(node_timings.items(), key=lambda x: x[1], reverse=True)
    
    for node_name, duration_us in sorted_nodes[:30]:  # Top 30 nodes
        duration_ms = duration_us / 1000
        percent = (duration_us / total_time_us) * 100
        print(f"{node_name:<40} {duration_ms:>12.3f} {percent:>9.1f}%")
    
    if len(sorted_nodes) > 30:
        print(f"... and {len(sorted_nodes) - 30} more nodes")
    
    # Bottleneck analysis
    print(f"\n{'='*80}")
    print("BOTTLENECK ANALYSIS")
    print(f"{'='*80}")
    
    top_ops = sorted_ops[:5]
    print(f"\nTop 5 operations by time:")
    cumulative_percent = 0
    for i, (op_type, times) in enumerate(top_ops, 1):
        total_ms = sum(times) / 1000
        percent = (sum(times) / total_time_us) * 100
        cumulative_percent += percent
        print(f"  {i}. {op_type}: {total_ms:.2f} ms ({percent:.1f}%)")
    
    print(f"\nTop 5 operations account for {cumulative_percent:.1f}% of total time")
    
    # Identify slowest single operation
    slowest_node = max(node_timings.items(), key=lambda x: x[1])
    print(f"\nSlowest single operation:")
    print(f"  {slowest_node[0]}: {slowest_node[1]/1000:.3f} ms")
    
    # Recommendations
    print(f"\n{'='*80}")
    print("OPTIMIZATION RECOMMENDATIONS")
    print(f"{'='*80}")
    
    print("\n1. Focus on top operations:")
    for i, (op_type, times) in enumerate(top_ops[:3], 1):
        avg_ms = sum(times) / len(times) / 1000
        print(f"   - {op_type}: Optimize this operation (avg {avg_ms:.3f} ms per call)")
    
    print("\n2. Look for optimization opportunities:")
    
    # Check for MatMul
    if 'MatMul' in op_timings:
        matmul_times = op_timings['MatMul']
        print(f"   - MatMul: {len(matmul_times)} instances, consider using")
        print(f"     * Batched operations")
        print(f"     * Tensor Cores (float16)")
        print(f"     * Optimized BLAS libraries (hipBLAS-LT)")
    
    # Check for Transpose/Reshape
    memory_ops = ['Transpose', 'Reshape', 'Tile', 'Concat']
    memory_op_time = sum(sum(op_timings.get(op, [])) for op in memory_ops)
    if memory_op_time > 0:
        percent = (memory_op_time / total_time_us) * 100
        print(f"   - Memory ops (Transpose/Reshape/etc): {percent:.1f}% of time")
        print(f"     * Consider fusing with compute operations")
        print(f"     * Optimize memory layout")
    
    # Check for Softmax/activation
    if 'Softmax' in op_timings:
        softmax_times = op_timings['Softmax']
        avg_softmax = sum(softmax_times) / len(softmax_times) / 1000
        print(f"   - Softmax: avg {avg_softmax:.3f} ms")
        print(f"     * Fuse with previous MatMul")
        print(f"     * Use online softmax algorithm")
    
    print("\n3. Consider operator fusion:")
    print("   - Fuse MatMul + scale + Softmax into single kernel")
    print("   - Fuse Transpose + Reshape into single memory operation")
    
    print(f"\n{'='*80}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_ort_profile.py <profile.json>")
        sys.exit(1)
    
    json_file = sys.argv[1]
    analyze_profile(json_file)

