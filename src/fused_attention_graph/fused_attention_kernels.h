// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <hip/hip_runtime.h>

namespace hipdnn_ep {

// Fused GQA attention kernel: Q×K^T + Scale + Softmax + Scores×V
// All inputs and outputs are in format [batch, num_heads, seq_len, head_dim]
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
    hipStream_t stream = 0
);

// Unified launcher that automatically selects the best kernel variant
// Recommended for production use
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
    hipStream_t stream = 0
);

// Reshape and transpose: [batch, seq, hidden] -> [batch, num_heads, seq, head_dim]
hipError_t launch_reshape_transpose(
    const float* input,
    float* output,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    hipStream_t stream = 0
);

// Transpose and reshape: [batch, num_heads, seq, head_dim] -> [batch, seq, hidden]
hipError_t launch_transpose_reshape(
    const float* input,
    float* output,
    int batch_size,
    int seq_len,
    int num_heads,
    int head_dim,
    hipStream_t stream = 0
);

}  // namespace hipdnn_ep

