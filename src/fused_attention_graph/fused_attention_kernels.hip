// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>

namespace hipdnn_ep {

// Online softmax algorithm - computes softmax without materializing full attention matrix
// Reference: "Online normalizer calculation for softmax" (Milakov & Gimelshein, 2018)
template<typename T>
struct OnlineSoftmax {
  T max_val;
  T sum_exp;
  
  __device__ OnlineSoftmax() : max_val(-INFINITY), sum_exp(0.0f) {}
  
  __device__ void update(T new_val) {
    T old_max = max_val;
    max_val = fmaxf(max_val, new_val);
    sum_exp = sum_exp * expf(old_max - max_val) + expf(new_val - max_val);
  }
  
  __device__ T normalize(T val) {
    return expf(val - max_val) / sum_exp;
  }
};

// Optimized Fused GQA Attention Kernel (Phase 1: No double computation)
// Fuses: Q×K^T + Scale + Softmax + Scores×V
//
// Key optimizations:
// 1. Store attention scores in global memory (avoid recomputation)
// 2. Vectorized memory access using float4
// 3. Better thread parallelization
//
// For GQA: num_q_heads = 64, num_kv_heads = 8, so each KV head is replicated 8 times
// 
// Input shapes:
//   Q: [batch, num_q_heads, seq_len, head_dim]
//   K: [batch, num_kv_heads, seq_len, head_dim]
//   V: [batch, num_kv_heads, seq_len, head_dim]
//   scores_workspace: [batch, num_q_heads, seq_len, seq_len] (temporary)
// Output:
//   O: [batch, num_q_heads, seq_len, head_dim]
//
// Algorithm:
// 1. Each thread block processes one (batch, head, query_position)
// 2. Compute all Q×K^T scores and store them
// 3. Apply softmax on stored scores
// 4. Compute weighted sum of values using stored scores
//
template<int BLOCK_SIZE, int HEAD_DIM>
__global__ void fused_gqa_attention_kernel_optimized(
    const float* __restrict__ Q,     // [batch, num_q_heads, seq_len, head_dim]
    const float* __restrict__ K,     // [batch, num_kv_heads, seq_len, head_dim]
    const float* __restrict__ V,     // [batch, num_kv_heads, seq_len, head_dim]
    float* __restrict__ scores,      // [batch, num_q_heads, seq_len, seq_len] workspace
    float* __restrict__ O,           // [batch, num_q_heads, seq_len, head_dim]
    float scale,                     // 1/sqrt(head_dim)
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int seq_len,
    int head_dim
) {
    // Block ID gives us which (batch, q_head, query_pos) we're computing
    int global_id = blockIdx.x;
    int batch_idx = global_id / (num_q_heads * seq_len);
    int remaining = global_id % (num_q_heads * seq_len);
    int q_head_idx = remaining / seq_len;
    int query_pos = remaining % seq_len;
    
    if (batch_idx >= batch_size) return;
    
    // For GQA, map query head to corresponding KV head
    int kv_head_idx = q_head_idx / (num_q_heads / num_kv_heads);
    
    int tid = threadIdx.x;
    
    // Shared memory for query, key, and partial sums
    __shared__ float s_query[HEAD_DIM];
    __shared__ float s_key[HEAD_DIM];
    __shared__ float s_partial_dot[BLOCK_SIZE];
    
    // Load query vector into shared memory (vectorized if HEAD_DIM % 4 == 0)
    int q_offset = ((batch_idx * num_q_heads + q_head_idx) * seq_len + query_pos) * head_dim;
    
    if (HEAD_DIM == 64 || HEAD_DIM == 128) {
        // Vectorized load for common head dimensions
        int vec_size = HEAD_DIM / 4;
        for (int i = tid; i < vec_size; i += BLOCK_SIZE) {
            float4 q_vec = *reinterpret_cast<const float4*>(&Q[q_offset + i * 4]);
            *reinterpret_cast<float4*>(&s_query[i * 4]) = q_vec;
        }
    } else {
        for (int i = tid; i < head_dim; i += BLOCK_SIZE) {
            s_query[i] = Q[q_offset + i];
        }
    }
    __syncthreads();
    
    // Pointer to scores for this query
    int scores_base = ((batch_idx * num_q_heads + q_head_idx) * seq_len + query_pos) * seq_len;
    
    // Pass 1: Compute all Q×K^T scores and find max for softmax
    float max_score = -INFINITY;
    int k_base_offset = (batch_idx * num_kv_heads + kv_head_idx) * seq_len * head_dim;
    
    for (int key_pos = 0; key_pos < seq_len; key_pos++) {
        // Load key vector (vectorized)
        int k_offset = k_base_offset + key_pos * head_dim;
        
        if (HEAD_DIM == 64 || HEAD_DIM == 128) {
            int vec_size = HEAD_DIM / 4;
            for (int i = tid; i < vec_size; i += BLOCK_SIZE) {
                float4 k_vec = *reinterpret_cast<const float4*>(&K[k_offset + i * 4]);
                *reinterpret_cast<float4*>(&s_key[i * 4]) = k_vec;
            }
        } else {
            for (int i = tid; i < head_dim; i += BLOCK_SIZE) {
                s_key[i] = K[k_offset + i];
            }
        }
        __syncthreads();
        
        // Compute dot product Q·K^T
        float partial_sum = 0.0f;
        for (int i = tid; i < head_dim; i += BLOCK_SIZE) {
            partial_sum += s_query[i] * s_key[i];
        }
        s_partial_dot[tid] = partial_sum;
        __syncthreads();
        
        // Parallel reduction
        for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_partial_dot[tid] += s_partial_dot[tid + stride];
            }
            __syncthreads();
        }
        
        // Thread 0 stores the score
        if (tid == 0) {
            float score = s_partial_dot[0] * scale;
            scores[scores_base + key_pos] = score;
            max_score = fmaxf(max_score, score);
        }
        __syncthreads();
    }
    
    // Broadcast max_score
    if (tid == 0) {
        s_partial_dot[0] = max_score;
    }
    __syncthreads();
    max_score = s_partial_dot[0];
    
    // Pass 2: Compute softmax (exp and sum)
    float sum_exp = 0.0f;
    for (int key_pos = tid; key_pos < seq_len; key_pos += BLOCK_SIZE) {
        float score = scores[scores_base + key_pos];
        float exp_score = expf(score - max_score);
        scores[scores_base + key_pos] = exp_score;  // Store exp for later
        sum_exp += exp_score;
    }
    
    // Reduce sum_exp across threads
    s_partial_dot[tid] = sum_exp;
    __syncthreads();
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_partial_dot[tid] += s_partial_dot[tid + stride];
        }
        __syncthreads();
    }
    
    // Broadcast sum_exp
    if (tid == 0) {
        s_partial_dot[0] = s_partial_dot[0];  // Already has sum
    }
    __syncthreads();
    sum_exp = s_partial_dot[0];
    
    // Pass 3: Normalize and compute output
    // First normalize scores
    for (int key_pos = tid; key_pos < seq_len; key_pos += BLOCK_SIZE) {
        scores[scores_base + key_pos] /= sum_exp;
    }
    __syncthreads();
    
    // Compute weighted sum of values
    // Each thread handles a subset of output dimensions
    int v_base_offset = (batch_idx * num_kv_heads + kv_head_idx) * seq_len * head_dim;
    
    for (int d = tid; d < head_dim; d += BLOCK_SIZE) {
        float accum = 0.0f;
        for (int key_pos = 0; key_pos < seq_len; key_pos++) {
            float weight = scores[scores_base + key_pos];
            int v_offset = v_base_offset + key_pos * head_dim + d;
            accum += weight * V[v_offset];
        }
        
        // Write output
        int o_offset = ((batch_idx * num_q_heads + q_head_idx) * seq_len + query_pos) * head_dim + d;
        O[o_offset] = accum;
    }
}

// Launcher function for optimized kernel
hipError_t launch_fused_gqa_attention(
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
    // Allocate workspace for attention scores
    // Size: [batch, num_q_heads, seq_len, seq_len]
    size_t scores_size = batch_size * num_q_heads * seq_len * seq_len * sizeof(float);
    float* d_scores = nullptr;
    
    hipError_t err = hipMalloc(&d_scores, scores_size);
    if (err != hipSuccess) {
        return err;
    }
    
    // Determine block configuration
    const int BLOCK_SIZE = 256;
    
    // Total number of blocks = batch_size × num_q_heads × seq_len
    // Each block computes output for one query position
    int total_blocks = batch_size * num_q_heads * seq_len;
    
    dim3 grid(total_blocks);
    dim3 block(BLOCK_SIZE);
    
    // Launch kernel based on head dimension
    if (head_dim == 64) {
        fused_gqa_attention_kernel_optimized<BLOCK_SIZE, 64><<<grid, block, 0, stream>>>(
            Q, K, V, d_scores, O, scale, batch_size, num_q_heads, num_kv_heads, seq_len, head_dim
        );
    } else if (head_dim == 128) {
        fused_gqa_attention_kernel_optimized<BLOCK_SIZE, 128><<<grid, block, 0, stream>>>(
            Q, K, V, d_scores, O, scale, batch_size, num_q_heads, num_kv_heads, seq_len, head_dim
        );
    } else {
        hipFree(d_scores);
        return hipErrorInvalidValue;
    }
    
    err = hipGetLastError();
    
    // Clean up workspace
    hipFree(d_scores);
    
    return err;
}

// Simple reshape + transpose kernel for converting
// [batch, seq, hidden] -> [batch, num_heads, seq, head_dim]
__global__ void reshape_transpose_kernel(
    const float* __restrict__ input,   // [batch, seq, hidden]
    float* __restrict__ output,        // [batch, num_heads, seq, head_dim]
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * seq_len * num_heads * head_dim;
    
    if (idx < total_elements) {
        // Output indices
        int b = idx / (num_heads * seq_len * head_dim);
        int remaining = idx % (num_heads * seq_len * head_dim);
        int h = remaining / (seq_len * head_dim);
        remaining = remaining % (seq_len * head_dim);
        int s = remaining / head_dim;
        int d = remaining % head_dim;
        
        // Input is [batch, seq, num_heads * head_dim]
        // = [batch, seq, hidden]
        int input_idx = (b * seq_len + s) * (num_heads * head_dim) + h * head_dim + d;
        
        output[idx] = input[input_idx];
    }
}

// Inverse: [batch, num_heads, seq, head_dim] -> [batch, seq, hidden]
__global__ void transpose_reshape_kernel(
    const float* __restrict__ input,   // [batch, num_heads, seq, head_dim]
    float* __restrict__ output,        // [batch, seq, hidden]
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * seq_len * num_heads * head_dim;
    
    if (idx < total_elements) {
        // Input indices
        int b = idx / (num_heads * seq_len * head_dim);
        int remaining = idx % (num_heads * seq_len * head_dim);
        int h = remaining / (seq_len * head_dim);
        remaining = remaining % (seq_len * head_dim);
        int s = remaining / head_dim;
        int d = remaining % head_dim;
        
        // Output is [batch, seq, num_heads * head_dim]
        int output_idx = (b * seq_len + s) * (num_heads * head_dim) + h * head_dim + d;
        
        output[output_idx] = input[idx];
    }
}

hipError_t launch_reshape_transpose(
    const float* input,
    float* output,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    hipStream_t stream
) {
    int total_elements = batch_size * seq_len * num_heads * head_dim;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    reshape_transpose_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, batch_size, seq_len, num_heads, head_dim
    );
    
    return hipGetLastError();
}

hipError_t launch_transpose_reshape(
    const float* input,
    float* output,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    hipStream_t stream
) {
    int total_elements = batch_size * seq_len * num_heads * head_dim;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    transpose_reshape_kernel<<<grid_size, block_size, 0, stream>>>(
        input, output, batch_size, seq_len, num_heads, head_dim
    );
    
    return hipGetLastError();
}

// ============================================================================
// V2 Kernel: Highly Optimized for Short Sequences
// ============================================================================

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
template<int BLOCK_SIZE, int HEAD_DIM, int SEQ_LEN>
__global__ void fused_gqa_attention_kernel_v2(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float scale,
    int batch_size,
    int num_q_heads,
    int num_kv_heads
) {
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
    
    __shared__ float s_query[HEAD_DIM];
    __shared__ float s_scores[SEQ_LEN];
    __shared__ float s_warp_reduce[NUM_WARPS];
    
    // Load query vector (vectorized)
    int q_offset = ((batch_idx * num_q_heads + q_head_idx) * SEQ_LEN + query_pos) * HEAD_DIM;
    
    if constexpr (HEAD_DIM == 64) {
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
    
    // Compute Q×K^T scores
    int k_base_offset = (batch_idx * num_kv_heads + kv_head_idx) * SEQ_LEN * HEAD_DIM;
    float max_score = -INFINITY;
    
    for (int key_pos = tid; key_pos < SEQ_LEN; key_pos += BLOCK_SIZE) {
        int k_offset = k_base_offset + key_pos * HEAD_DIM;
        float dot_product = 0.0f;
        
        if constexpr (HEAD_DIM == 64) {
            #pragma unroll
            for (int d = 0; d < HEAD_DIM; d += 4) {
                float4 k_vec = *reinterpret_cast<const float4*>(&K[k_offset + d]);
                float4 q_vec = *reinterpret_cast<const float4*>(&s_query[d]);
                dot_product += k_vec.x * q_vec.x + k_vec.y * q_vec.y +
                               k_vec.z * q_vec.z + k_vec.w * q_vec.w;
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
    
    // Final reduction across warps (only warp 0 participates)
    if (warp_id == 0) {
        max_score = (tid < NUM_WARPS) ? s_warp_reduce[tid] : -INFINITY;
        max_score = warp_reduce_max(max_score);
    }
    __syncthreads();
    
    // Broadcast to all threads
    if (tid == 0) {
        s_warp_reduce[0] = max_score;
    }
    __syncthreads();
    max_score = s_warp_reduce[0];
    
    // Softmax: exp and sum
    float sum_exp = 0.0f;
    for (int key_pos = tid; key_pos < SEQ_LEN; key_pos += BLOCK_SIZE) {
        float exp_score = expf(s_scores[key_pos] - max_score);
        s_scores[key_pos] = exp_score;
        sum_exp += exp_score;
    }
    
    sum_exp = warp_reduce_sum(sum_exp);
    if (lane_id == 0) {
        s_warp_reduce[warp_id] = sum_exp;
    }
    __syncthreads();
    
    // Final reduction across warps (only warp 0 participates)
    if (warp_id == 0) {
        sum_exp = (tid < NUM_WARPS) ? s_warp_reduce[tid] : 0.0f;
        sum_exp = warp_reduce_sum(sum_exp);
    }
    __syncthreads();
    
    // Broadcast to all threads
    if (tid == 0) {
        s_warp_reduce[0] = sum_exp;
    }
    __syncthreads();
    sum_exp = s_warp_reduce[0];
    
    // Normalize
    for (int key_pos = tid; key_pos < SEQ_LEN; key_pos += BLOCK_SIZE) {
        s_scores[key_pos] /= sum_exp;
    }
    __syncthreads();
    
    // Output: weighted sum
    int v_base_offset = (batch_idx * num_kv_heads + kv_head_idx) * SEQ_LEN * HEAD_DIM;
    int o_offset = ((batch_idx * num_q_heads + q_head_idx) * SEQ_LEN + query_pos) * HEAD_DIM;
    
    for (int d = tid; d < HEAD_DIM; d += BLOCK_SIZE) {
        float accum = 0.0f;
        #pragma unroll 4
        for (int key_pos = 0; key_pos < SEQ_LEN; key_pos++) {
            accum += s_scores[key_pos] * V[v_base_offset + key_pos * HEAD_DIM + d];
        }
        O[o_offset + d] = accum;
    }
}

// Unified launcher that chooses best kernel
hipError_t launch_fused_gqa_attention_unified(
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
    const int BLOCK_SIZE = 256;
    int total_blocks = batch_size * num_q_heads * seq_len;
    dim3 grid(total_blocks);
    dim3 block(BLOCK_SIZE);
    
    // Use v2 kernel for short sequences (better optimized)
    if (seq_len <= 256 && head_dim == 64) {
        if (seq_len == 128) {
            fused_gqa_attention_kernel_v2<BLOCK_SIZE, 64, 128><<<grid, block, 0, stream>>>(
                Q, K, V, O, scale, batch_size, num_q_heads, num_kv_heads
            );
        } else if (seq_len == 256) {
            fused_gqa_attention_kernel_v2<BLOCK_SIZE, 64, 256><<<grid, block, 0, stream>>>(
                Q, K, V, O, scale, batch_size, num_q_heads, num_kv_heads
            );
        } else {
            // Fall back to v1 for other short sequences
            return launch_fused_gqa_attention(Q, K, V, O, scale, batch_size, 
                                             num_q_heads, num_kv_heads, seq_len, head_dim, stream);
        }
        return hipGetLastError();
    }
    
    // For longer sequences or other head dims, use v1
    return launch_fused_gqa_attention(Q, K, V, O, scale, batch_size,
                                     num_q_heads, num_kv_heads, seq_len, head_dim, stream);
}

}  // namespace hipdnn_ep

