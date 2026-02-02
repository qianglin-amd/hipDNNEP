// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Standalone 30-second fused attention benchmark

#include <hip/hip_runtime.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <random>

namespace hipdnn_ep {
  hipError_t launch_fused_gqa_attention_unified(
      const float* Q, const float* K, const float* V, float* O,
      float scale, int batch_size, int num_q_heads, int num_kv_heads,
      int seq_len, int head_dim, hipStream_t stream);
}

int main() {
  const int batch_size = 1;
  const int num_q_heads = 64;
  const int num_kv_heads = 8;
  const int seq_len = 128;
  const int head_dim = 64;
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  const int duration_sec = 30;
  
  std::cout << "==========================================================================\n";
  std::cout << "Fused Attention 30-Second Benchmark\n";
  std::cout << "==========================================================================\n\n";
  std::cout << "Configuration:\n";
  std::cout << "  Batch size: " << batch_size << "\n";
  std::cout << "  Num Q heads: " << num_q_heads << "\n";
  std::cout << "  Num KV heads: " << num_kv_heads << "\n";
  std::cout << "  Sequence length: " << seq_len << "\n";
  std::cout << "  Head dimension: " << head_dim << "\n";
  std::cout << "  Duration: " << duration_sec << " seconds\n\n";
  
  // Allocate and initialize data
  size_t q_size = batch_size * num_q_heads * seq_len * head_dim;
  size_t kv_size = batch_size * num_kv_heads * seq_len * head_dim;
  
  std::vector<float> h_Q(q_size);
  std::vector<float> h_K(kv_size);
  std::vector<float> h_V(kv_size);
  
  std::mt19937 gen(42);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (auto& v : h_Q) v = dist(gen);
  for (auto& v : h_K) v = dist(gen);
  for (auto& v : h_V) v = dist(gen);
  
  float *d_Q, *d_K, *d_V, *d_O;
  hipMalloc(&d_Q, q_size * sizeof(float));
  hipMalloc(&d_K, kv_size * sizeof(float));
  hipMalloc(&d_V, kv_size * sizeof(float));
  hipMalloc(&d_O, q_size * sizeof(float));
  
  hipMemcpy(d_Q, h_Q.data(), q_size * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(d_K, h_K.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
  hipMemcpy(d_V, h_V.data(), kv_size * sizeof(float), hipMemcpyHostToDevice);
  
  // Warm-up
  std::cout << "Warming up...\n";
  for (int i = 0; i < 10; i++) {
    hipdnn_ep::launch_fused_gqa_attention_unified(
        d_Q, d_K, d_V, d_O, scale, batch_size, num_q_heads, num_kv_heads, seq_len, head_dim, 0);
  }
  hipDeviceSynchronize();
  
  // Benchmark for 30 seconds
  std::cout << "Running benchmark...\n\n";
  
  auto start_time = std::chrono::high_resolution_clock::now();
  auto end_time = start_time + std::chrono::seconds(duration_sec);
  
  int iterations = 0;
  double total_time_ms = 0;
  double min_time = 1e9;
  double max_time = 0;
  
  while (std::chrono::high_resolution_clock::now() < end_time) {
    auto iter_start = std::chrono::high_resolution_clock::now();
    
    hipdnn_ep::launch_fused_gqa_attention_unified(
        d_Q, d_K, d_V, d_O, scale, batch_size, num_q_heads, num_kv_heads, seq_len, head_dim, 0);
    hipDeviceSynchronize();
    
    auto iter_end = std::chrono::high_resolution_clock::now();
    double iter_time = std::chrono::duration<double, std::milli>(iter_end - iter_start).count();
    
    total_time_ms += iter_time;
    min_time = std::min(min_time, iter_time);
    max_time = std::max(max_time, iter_time);
    iterations++;
    
    if (iterations % 100 == 0) {
      auto elapsed = std::chrono::duration<double>(iter_end - start_time).count();
      std::cout << "Progress: " << iterations << " iterations, " 
                << elapsed << "s elapsed...\n";
    }
  }
  
  auto final_end = std::chrono::high_resolution_clock::now();
  double actual_duration = std::chrono::duration<double>(final_end - start_time).count();
  double avg_time = total_time_ms / iterations;
  
  // Results
  std::cout << "\n==========================================================================\n";
  std::cout << "Benchmark Results\n";
  std::cout << "==========================================================================\n\n";
  std::cout << "Test Duration:       " << actual_duration << " seconds\n";
  std::cout << "Total Iterations:    " << iterations << "\n\n";
  std::cout << "Latency Statistics:\n";
  std::cout << "  Average:           " << avg_time << " ms\n";
  std::cout << "  Minimum:           " << min_time << " ms\n";
  std::cout << "  Maximum:           " << max_time << " ms\n\n";
  std::cout << "Throughput:          " << (iterations / actual_duration) << " inferences/sec\n\n";
  
  // Comparison
  std::cout << "Comparison with Unfused:\n";
  std::cout << "  Unfused (from test): 15.05 ms\n";
  std::cout << "  Fused (this test):   " << avg_time << " ms\n";
  std::cout << "  Speedup:             " << (15.05 / avg_time) << "x\n\n";
  std::cout << "==========================================================================\n";
  
  // Cleanup
  hipFree(d_Q);
  hipFree(d_K);
  hipFree(d_V);
  hipFree(d_O);
  
  return 0;
}

