// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#include <hip/hip_runtime.h>
#include <cmath>
#include <cfloat>

namespace hipdnn_ep {

// Softmax kernel for 2D case (outer_size, axis_size, inner_size=1)
// Each block handles one row (outer_size index)
template<typename T>
__global__ void softmax_kernel_2d(
    const T* input,
    T* output,
    int64_t axis_size,
    int64_t outer_size) {
  
  int64_t outer_idx = blockIdx.x;
  if (outer_idx >= outer_size) return;

  const T* row_input = input + outer_idx * axis_size;
  T* row_output = output + outer_idx * axis_size;

  // Step 1: Find max for numerical stability (parallel reduction)
  __shared__ float shared_max[256];
  float thread_max = -FLT_MAX;
  
  for (int i = threadIdx.x; i < axis_size; i += blockDim.x) {
    float val = static_cast<float>(row_input[i]);
    thread_max = fmaxf(thread_max, val);
  }
  shared_max[threadIdx.x] = thread_max;
  __syncthreads();

  // Reduce to find global max
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared_max[threadIdx.x] = fmaxf(shared_max[threadIdx.x], 
                                       shared_max[threadIdx.x + stride]);
    }
    __syncthreads();
  }
  float max_val = shared_max[0];

  // Step 2: Compute exp(x - max) and sum (parallel reduction)
  __shared__ float shared_sum[256];
  float thread_sum = 0.0f;
  
  for (int i = threadIdx.x; i < axis_size; i += blockDim.x) {
    float val = expf(static_cast<float>(row_input[i]) - max_val);
    row_output[i] = static_cast<T>(val);
    thread_sum += val;
  }
  shared_sum[threadIdx.x] = thread_sum;
  __syncthreads();

  // Reduce to find global sum
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
    }
    __syncthreads();
  }
  float sum_exp = shared_sum[0];

  // Step 3: Normalize
  for (int i = threadIdx.x; i < axis_size; i += blockDim.x) {
    row_output[i] = static_cast<T>(static_cast<float>(row_output[i]) / sum_exp);
  }
}

// Softmax kernel for 3D case (outer_size, axis_size, inner_size)
// Each block handles one (outer, inner) pair
template<typename T>
__global__ void softmax_kernel_3d(
    const T* input,
    T* output,
    int64_t axis_size,
    int64_t inner_size,
    int64_t outer_size) {
  
  int64_t idx = blockIdx.x;
  int64_t outer_idx = idx / inner_size;
  int64_t inner_idx = idx % inner_size;
  
  if (outer_idx >= outer_size || inner_idx >= inner_size) return;

  // Step 1: Find max for numerical stability
  float max_val = -FLT_MAX;
  for (int64_t a = 0; a < axis_size; ++a) {
    int64_t offset = outer_idx * axis_size * inner_size + a * inner_size + inner_idx;
    float val = static_cast<float>(input[offset]);
    max_val = fmaxf(max_val, val);
  }

  // Step 2: Compute exp and sum
  float sum_exp = 0.0f;
  for (int64_t a = 0; a < axis_size; ++a) {
    int64_t offset = outer_idx * axis_size * inner_size + a * inner_size + inner_idx;
    float val = expf(static_cast<float>(input[offset]) - max_val);
    output[offset] = static_cast<T>(val);
    sum_exp += val;
  }

  // Step 3: Normalize
  for (int64_t a = 0; a < axis_size; ++a) {
    int64_t offset = outer_idx * axis_size * inner_size + a * inner_size + inner_idx;
    output[offset] = static_cast<T>(static_cast<float>(output[offset]) / sum_exp);
  }
}

// Element-wise multiplication kernel with broadcasting
template<typename T>
__global__ void elementwise_mul_kernel(
    const T* input_a,
    const T* input_b,
    T* output,
    int64_t size_out,
    int64_t size_a,
    int64_t size_b) {
  
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= size_out) return;

  // Simple broadcasting for scalar cases
  if (size_a == size_out && size_b == 1) {
    // B is scalar
    output[idx] = static_cast<T>(static_cast<float>(input_a[idx]) * 
                                  static_cast<float>(input_b[0]));
  } else if (size_a == 1 && size_b == size_out) {
    // A is scalar
    output[idx] = static_cast<T>(static_cast<float>(input_a[0]) * 
                                  static_cast<float>(input_b[idx]));
  } else if (size_a == size_out && size_b == size_out) {
    // Same shape
    output[idx] = static_cast<T>(static_cast<float>(input_a[idx]) * 
                                  static_cast<float>(input_b[idx]));
  } else {
    // More complex broadcasting - use modulo for now (not fully general)
    int64_t idx_a = (size_a == 1) ? 0 : (idx % size_a);
    int64_t idx_b = (size_b == 1) ? 0 : (idx % size_b);
    output[idx] = static_cast<T>(static_cast<float>(input_a[idx_a]) * 
                                  static_cast<float>(input_b[idx_b]));
  }
}

// Transpose kernel for 4D tensors (most common in GQA)
// This is a simple implementation
template<typename T>
__global__ void transpose_4d_kernel(
    const T* input,
    T* output,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3) {
  
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total_size = d0 * d1 * d2 * d3;
  
  if (idx >= total_size) return;

  // Compute input 4D indices
  int64_t d23 = d2 * d3;
  int64_t d123 = d1 * d23;
  
  int64_t i0 = idx / d123;
  int64_t rem = idx % d123;
  int64_t i1 = rem / d23;
  rem = rem % d23;
  int64_t i2 = rem / d3;
  int64_t i3 = rem % d3;

  // Store indices in array
  int64_t in_idx_arr[4];
  in_idx_arr[0] = i0;
  in_idx_arr[1] = i1;
  in_idx_arr[2] = i2;
  in_idx_arr[3] = i3;
  
  // Apply permutation to get output indices
  int64_t o0 = in_idx_arr[p0];
  int64_t o1 = in_idx_arr[p1];
  int64_t o2 = in_idx_arr[p2];
  int64_t o3 = in_idx_arr[p3];
  
  // Compute output dimensions after permutation
  int64_t dims[4] = {d0, d1, d2, d3};
  int64_t od0 = dims[p0];
  int64_t od1 = dims[p1];
  int64_t od2 = dims[p2];
  int64_t od3 = dims[p3];

  // Compute output linear index
  int64_t od23 = od2 * od3;
  int64_t out_idx = o0 * (od1 * od23) + o1 * od23 + o2 * od3 + o3;
  
  output[out_idx] = input[idx];
}

// Tile kernel - replicates input along specified dimensions
template<typename T>
__global__ void tile_kernel(
    const T* input,
    T* output,
    int64_t rank,
    const int64_t* input_shape,
    const int64_t* output_shape,
    const int64_t* input_strides,
    const int64_t* output_strides,
    int64_t total_elements) {
  
  int64_t out_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) return;

  // Compute output multi-dimensional index
  int64_t rem = out_idx;
  int64_t in_idx = 0;
  
  for (int64_t d = 0; d < rank; ++d) {
    int64_t out_coord = rem / output_strides[d];
    rem = rem % output_strides[d];
    
    // Map output coordinate to input coordinate (modulo for tiling)
    int64_t in_coord = out_coord % input_shape[d];
    in_idx += in_coord * input_strides[d];
  }

  output[out_idx] = input[in_idx];
}

// Concat kernel for concatenating along a specific axis
template<typename T>
__global__ void concat_kernel(
    T* output,
    const T** inputs,
    int64_t num_inputs,
    int64_t axis,
    int64_t rank,
    const int64_t* output_shape,
    const int64_t** input_shapes,
    const int64_t* concat_offsets,
    int64_t total_elements) {
  
  int64_t out_idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_idx >= total_elements) return;

  // Compute output multi-dimensional indices
  int64_t coords[8];  // Support up to 8D
  int64_t rem = out_idx;
  int64_t stride = 1;
  
  // Calculate strides for output
  for (int64_t d = rank - 1; d >= 0; --d) {
    if (d == rank - 1) {
      stride = 1;
    } else {
      stride *= output_shape[d + 1];
    }
    coords[d] = (rem / stride) % output_shape[d];
  }

  // Determine which input this element comes from
  int64_t axis_coord = coords[axis];
  int input_idx = 0;
  int64_t offset_in_input = axis_coord;
  
  for (int64_t i = 0; i < num_inputs; ++i) {
    if (offset_in_input < input_shapes[i][axis]) {
      input_idx = i;
      break;
    }
    offset_in_input -= input_shapes[i][axis];
  }

  // Calculate input linear index
  const T* input = inputs[input_idx];
  const int64_t* in_shape = input_shapes[input_idx];
  
  int64_t in_idx = 0;
  stride = 1;
  for (int64_t d = rank - 1; d >= 0; --d) {
    int64_t coord = (d == axis) ? offset_in_input : coords[d];
    in_idx += coord * stride;
    stride *= in_shape[d];
  }

  output[out_idx] = input[in_idx];
}

// Explicit instantiations for float
template __global__ void softmax_kernel_2d<float>(const float*, float*, int64_t, int64_t);
template __global__ void softmax_kernel_3d<float>(const float*, float*, int64_t, int64_t, int64_t);
template __global__ void elementwise_mul_kernel<float>(const float*, const float*, float*, int64_t, int64_t, int64_t);
template __global__ void transpose_4d_kernel<float>(const float*, float*, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
template __global__ void tile_kernel<float>(const float*, float*, int64_t, const int64_t*, const int64_t*, const int64_t*, const int64_t*, int64_t);
template __global__ void concat_kernel<float>(float*, const float**, int64_t, int64_t, int64_t, const int64_t*, const int64_t**, const int64_t*, int64_t);

// C-style wrappers for calling from .cc files
extern "C" {

void launch_softmax_2d_f32(
    const float* input,
    float* output,
    int64_t axis_size,
    int64_t outer_size,
    hipStream_t stream) {
  
  int threads = std::min(256, static_cast<int>(axis_size));
  softmax_kernel_2d<float><<<outer_size, threads, 0, stream>>>(
      input, output, axis_size, outer_size);
}

void launch_softmax_3d_f32(
    const float* input,
    float* output,
    int64_t axis_size,
    int64_t inner_size,
    int64_t outer_size,
    hipStream_t stream) {
  
  int blocks = outer_size * inner_size;
  softmax_kernel_3d<float><<<blocks, 1, 0, stream>>>(
      input, output, axis_size, inner_size, outer_size);
}

void launch_mul_f32(
    const float* input_a,
    const float* input_b,
    float* output,
    int64_t size_out,
    int64_t size_a,
    int64_t size_b,
    hipStream_t stream) {
  
  int threads = 256;
  int blocks = (size_out + threads - 1) / threads;
  elementwise_mul_kernel<float><<<blocks, threads, 0, stream>>>(
      input_a, input_b, output, size_out, size_a, size_b);
}

void launch_transpose_4d_f32(
    const float* input,
    float* output,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3,
    hipStream_t stream) {
  
  int64_t total = d0 * d1 * d2 * d3;
  int threads = 256;
  int blocks = (total + threads - 1) / threads;
  transpose_4d_kernel<float><<<blocks, threads, 0, stream>>>(
      input, output, d0, d1, d2, d3, p0, p1, p2, p3);
}

void launch_tile_f32(
    const float* input,
    float* output,
    int64_t rank,
    const int64_t* input_shape,
    const int64_t* output_shape,
    const int64_t* input_strides,
    const int64_t* output_strides,
    int64_t total_elements,
    hipStream_t stream) {
  
  int threads = 256;
  int blocks = (total_elements + threads - 1) / threads;
  tile_kernel<float><<<blocks, threads, 0, stream>>>(
      input, output, rank, input_shape, output_shape, 
      input_strides, output_strides, total_elements);
}

void launch_concat_f32(
    float* output,
    const float** inputs,
    int64_t num_inputs,
    int64_t axis,
    int64_t rank,
    const int64_t* output_shape,
    const int64_t** input_shapes,
    const int64_t* concat_offsets,
    int64_t total_elements,
    hipStream_t stream) {
  
  int threads = 256;
  int blocks = (total_elements + threads - 1) / threads;
  concat_kernel<float><<<blocks, threads, 0, stream>>>(
      output, inputs, num_inputs, axis, rank, 
      output_shape, input_shapes, concat_offsets, total_elements);
}

} // extern "C"

} // namespace hipdnn_ep

