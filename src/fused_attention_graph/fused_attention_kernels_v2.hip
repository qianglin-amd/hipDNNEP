// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

// Highly Optimized Fused GQA Attention Kernel (Phases 2 & 3)
// 
// Key optimizations:
// 1. Shared memory for scores (no global memory for small sequences)
// 2. Coalesced memory access
// 3. Reduced synchronization
// 4. Warp-level primitives

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>

namespace hipdnn_ep {

// Warp-level reduction for sum
__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val += __shfl_down(val, offset);
    }
    return val;
}

// Warp-level reduction for max
__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset /= 2) {
        val = fmaxf(val, __shfl_down(val, offset));
    }
    return val;
}

// Highly optimized kernel for short sequences (seq_len <= 256)
// Uses shared memory for scores, vectorized loads, and warp primitives
template<int BLOCK_SIZE, int HEAD_DIM, int SEQ_LEN>
__global__ void fused_gqa_attention_kernel_v2(
    const float* __restrict__ Q,     // [batch, num_q_heads, seq_len, head_dim]
    const float* __restrict__ K,     // [batch, num_kv_heads, seq_len, head_dim]
    const float* __restrict__ V,     // [batch, num_kv_heads, seq_len, head_dim]
    float* __restrict__ O,           // [batch, num_q_heads, seq_len, head_dim]
    float scale,                     // 1/sqrt(head_dim)
    int batch_size,
    int num_q_heads,
    int num_kv_heads
) {
    // Block processes one (batch, q_head, query_pos)
    int global_id = blockIdx.x;
    int batch_idx = global_id / (num_q_heads * SEQ_LEN);
    int remaining = global_id % (num_q_heads * SEQ_LEN);
    int q_head_idx = remaining / SEQ_LEN;
    int query_pos = remaining % SEQ_LEN;
    
    if (batch_idx >= batch_size) return;
    
    int kv_head_idx = q_head_idx / (num_q_heads / num_kv_heads);
    int tid = threadIdx.x;
    int lane_id = tid % 32;
    int warp_id = tid / 32;
    constexpr int NUM_WARPS = BLOCK_SIZE / 32;
    
    // Shared memory layout (optimized for bank conflicts)
    __shared__ float s_query[HEAD_DIM];
    __shared__ float s_key[HEAD_DIM];
    __shared__ float s_scores[SEQ_LEN];  // Attention scores for this query
    __shared__ float s_warp_reduce[NUM_WARPS];
    
    // Load query vector (vectorized for head_dim=64)
    int q_offset = ((batch_idx * num_q_heads + q_head_idx) * SEQ_LEN + query_pos) * HEAD_DIM;
    
    if constexpr (HEAD_DIM == 64) {
        // Vectorized load: 16 threads load 4 floats each
        if (tid < 16) {
            float4 q_vec = *reinterpret_cast<const float4*>(&Q[q_offset + tid * 4]);
            *reinterpret_cast<float4*>(&s_query[tid * 4]) = q_vec;
        }
    } else {
        for (int i = tid; i < HEAD_DIM; i += BLOCK_SIZE) {
            s_query[i] = Q[q_offset + i];
        }
    }
    __syncthreads();
    
    // Compute all Q×K^T scores
    int k_base_offset = (batch_idx * num_kv_heads + kv_head_idx) * SEQ_LEN * HEAD_DIM;
    float max_score = -INFINITY;
    
    for (int key_pos = tid; key_pos < SEQ_LEN; key_pos += BLOCK_SIZE) {
        // Load key vector
        int k_offset = k_base_offset + key_pos * HEAD_DIM;
        float dot_product = 0.0f;
        
        if constexpr (HEAD_DIM == 64) {
            // Manual unroll for better performance
            #pragma unroll
            for (int d = 0; d < HEAD_DIM; d += 4) {
                float4 k_vec = *reinterpret_cast<const float4*>(&K[k_offset + d]);
                float4 q_vec = *reinterpret_cast<const float4*>(&s_query[d]);
                dot_product += k_vec.x * q_vec.x;
                dot_product += k_vec.y * q_vec.y;
                dot_product += k_vec.z * q_vec.z;
                dot_product += k_vec.w * q_vec.w;
            }
        } else {
            for (int d = 0; d < HEAD_DIM; d++) {
                dot_product += K[k_offset + d] * s_query[d];
            }
        }
        
        float score = dot_product * scale;
        s_scores[key_pos] = score;
        max_score = fmaxf(max_score, score);
    }
    
    // Warp-level max reduction
    max_score = warp_reduce_max(max_score);
    if (lane_id == 0) {
        s_warp_reduce[warp_id] = max_score;
    }
    __syncthreads();
    
    // Final reduction across warps
    if (tid < NUM_WARPS) {
        max_score = s_warp_reduce[tid];
    } else {
        max_score = -INFINITY;
    }
    max_score = warp_reduce_max(max_score);
    max_score = __shfl(max_score, 0);  // Broadcast to all threads
    
    // Compute softmax: exp and sum
    float sum_exp = 0.0f;
    for (int key_pos = tid; key_pos < SEQ_LEN; key_pos += BLOCK_SIZE) {
        float exp_score = expf(s_scores[key_pos] - max_score);
        s_scores[key_pos] = exp_score;
        sum_exp += exp_score;
    }
    
    // Warp-level sum reduction
    sum_exp = warp_reduce_sum(sum_exp);
    if (lane_id == 0) {
        s_warp_reduce[warp_id] = sum_exp;
    }
    __syncthreads();
    
    // Final reduction across warps
    if (tid < NUM_WARPS) {
        sum_exp = s_warp_reduce[tid];
    } else {
        sum_exp = 0.0f;
    }
    sum_exp = warp_reduce_sum(sum_exp);
    sum_exp = __shfl(sum_exp, 0);  // Broadcast
    
    // Normalize scores
    for (int key_pos = tid; key_pos < SEQ_LEN; key_pos += BLOCK_SIZE) {
        s_scores[key_pos] /= sum_exp;
    }
    __syncthreads();
    
    // Compute output: weighted sum of values
    // Each thread computes a subset of output dimensions
    int v_base_offset = (batch_idx * num_kv_heads + kv_head_idx) * SEQ_LEN * HEAD_DIM;
    int o_offset = ((batch_idx * num_q_heads + q_head_idx) * SEQ_LEN + query_pos) * HEAD_DIM;
    
    for (int d = tid; d < HEAD_DIM; d += BLOCK_SIZE) {
        float accum = 0.0f;
        
        // Accumulate across all keys
        #pragma unroll 4
        for (int key_pos = 0; key_pos < SEQ_LEN; key_pos++) {
            float weight = s_scores[key_pos];
            float v_val = V[v_base_offset + key_pos * HEAD_DIM + d];
            accum += weight * v_val;
        }
        
        O[o_offset + d] = accum;
    }
}

// Launcher for v2 kernel
hipError_t launch_fused_gqa_attention_v2(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    float scale,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim,
    hipStream_t stream
) {
    if (seq_len > 256) {
        // For longer sequences, fall back to v1 (uses global memory for scores)
        return hipErrorInvalidValue;
    }
    
    const int BLOCK_SIZE = 256;
    int total_blocks = batch_size * num_q_heads * seq_len;
    
    dim3 grid(total_blocks);
    dim3 block(BLOCK_SIZE);
    
    if (head_dim == 64 && seq_len == 128) {
        fused_gqa_attention_kernel_v2<BLOCK_SIZE, 64, 128><<<grid, block, 0, stream>>>(
            Q, K, V, O, scale, batch_size, num_q_heads, num_kv_heads
        );
    } else if (head_dim == 64 && seq_len == 256) {
        fused_gqa_attention_kernel_v2<BLOCK_SIZE, 64, 256><<<grid, block, 0, stream>>>(
            Q, K, V, O, scale, batch_size, num_q_heads, num_kv_heads
        );
    } else if (head_dim == 128 && seq_len == 128) {
        fused_gqa_attention_kernel_v2<BLOCK_SIZE, 128, 128><<<grid, block, 0, stream>>>(
            Q, K, V, O, scale, batch_size, num_q_heads, num_kv_heads
        );
    } else {
        return hipErrorInvalidValue;
    }
    
    return hipGetLastError();
}

}  // namespace hipdnn_ep

