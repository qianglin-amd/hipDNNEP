// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#include "hipdnn_ep/elementwise_graph/elementwise_graph.h"
#include "hipdnn_ep/utils/ep_utils.h"

#include <hip/hip_runtime.h>
#include <cmath>
#include <algorithm>

namespace hipdnn_ep {

// Forward declarations of HIP kernel launchers
extern "C" {
void launch_softmax_2d_f32(
    const float* input,
    float* output,
    int64_t axis_size,
    int64_t outer_size,
    hipStream_t stream);

void launch_softmax_3d_f32(
    const float* input,
    float* output,
    int64_t axis_size,
    int64_t inner_size,
    int64_t outer_size,
    hipStream_t stream);

void launch_mul_f32(
    const float* input_a,
    const float* input_b,
    float* output,
    int64_t size_out,
    int64_t size_a,
    int64_t size_b,
    hipStream_t stream);

void launch_transpose_4d_f32(
    const float* input,
    float* output,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int64_t p0, int64_t p1, int64_t p2, int64_t p3,
    hipStream_t stream);

void launch_tile_f32(
    const float* input,
    float* output,
    int64_t rank,
    const int64_t* input_shape,
    const int64_t* output_shape,
    const int64_t* input_strides,
    const int64_t* output_strides,
    int64_t total_elements,
    hipStream_t stream);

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
    hipStream_t stream);
}

//
// ElementwiseGraphImpl
//

struct ElementwiseGraphImpl {
  ElementwiseGraphImpl(const OrtApi& ort_api) : ort_api_(ort_api) {}

  enum class OpType {
    Unknown,
    Reshape,
    Transpose,
    Mul,
    Softmax,
    Tile,
    Concat
  };

  OrtStatus* Build(const std::vector<Ort::ConstValueInfo>& graph_inputs,
                   const std::vector<Ort::ConstValueInfo>& graph_outputs,
                   const std::vector<Ort::ConstNode>& nodes) {
    // Only handle single-node graphs
    if (nodes.size() != 1) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, 
                   "ElementwiseGraph only supports single-node graphs");
    }

    Ort::ConstNode node = nodes[0];
    std::string op_type_str = node.GetOperatorType();

    if (op_type_str == "Reshape") {
      op_type_ = OpType::Reshape;
    } else if (op_type_str == "Transpose") {
      op_type_ = OpType::Transpose;
      
      // Get permutation attribute
      perm_ = GetIntsAttrOrDefault(node, "perm", {});
      if (perm_.empty()) {
        // Default: reverse all dimensions
        auto in_shape = GetTensorShape(graph_inputs[0]);
        if (in_shape.has_value()) {
          size_t rank = in_shape->size();
          perm_.resize(rank);
          for (size_t i = 0; i < rank; ++i) {
            perm_[i] = static_cast<int64_t>(rank - 1 - i);
          }
        }
      }
    } else if (op_type_str == "Mul") {
      op_type_ = OpType::Mul;
      // Store shapes for broadcasting logic
      auto shape_a = GetTensorShape(graph_inputs[0]);
      auto shape_b = GetTensorShape(graph_inputs[1]);
      if (shape_a.has_value()) input_shape_ = shape_a.value();
      if (shape_b.has_value()) input_shape_b_ = shape_b.value();
    } else if (op_type_str == "Softmax") {
      op_type_ = OpType::Softmax;
      // Get axis attribute (default: -1, meaning last dimension)
      softmax_axis_ = GetIntAttrOrDefault(node, "axis", -1);
    } else if (op_type_str == "Tile") {
      op_type_ = OpType::Tile;
      // Tile uses a "repeats" input tensor (input[1])
    } else if (op_type_str == "Concat") {
      op_type_ = OpType::Concat;
      // Get axis attribute (default: 0)
      concat_axis_ = GetIntAttrOrDefault(node, "axis", 0);
      // Store all input shapes for concat
      concat_input_shapes_.clear();
      for (const auto& input : graph_inputs) {
        auto shape = GetTensorShape(input);
        if (shape.has_value()) {
          concat_input_shapes_.push_back(shape.value());
        }
      }
    } else {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                   "ElementwiseGraph: Unsupported op type: " << op_type_str);
    }

    // Store output shape
    auto out_shape = GetTensorShape(graph_outputs[0]);
    if (!out_shape.has_value()) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Output must have static shape");
    }
    output_shape_ = out_shape.value();

    // Store input shape
    auto in_shape = GetTensorShape(graph_inputs[0]);
    if (in_shape.has_value()) {
      input_shape_ = in_shape.value();
    }

    // Get element size based on data type
    ONNXTensorElementDataType dtype = GetTensorElementType(graph_inputs[0]);
    if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      element_size_ = sizeof(float);
      is_float16_ = false;
    } else if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      element_size_ = sizeof(uint16_t);
      is_float16_ = true;
      // TODO: Add float16 kernel support
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Float16 not yet supported in ElementwiseGraph");
    } else {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Unsupported data type");
    }

    initialized_ = true;
    return nullptr;
  }

  OrtStatus* Execute(OrtKernelContext* kernel_ctx) {
    if (!initialized_) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "ElementwiseGraph not initialized");
    }

    try {
      Ort::KernelContext context(kernel_ctx);

      if (op_type_ == OpType::Reshape) {
        return ExecuteReshape(context);
      } else if (op_type_ == OpType::Transpose) {
        return ExecuteTranspose(context);
      } else if (op_type_ == OpType::Mul) {
        return ExecuteMul(context);
      } else if (op_type_ == OpType::Softmax) {
        return ExecuteSoftmax(context);
      } else if (op_type_ == OpType::Tile) {
        return ExecuteTile(context);
      } else if (op_type_ == OpType::Concat) {
        return ExecuteConcat(context);
      }

      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Unknown operation type");
    } catch (const Ort::Exception& ex) {
      Ort::Status status(ex);
      return status.release();
    }
  }

  OrtStatus* ExecuteReshape(Ort::KernelContext& context) {
    // Get input tensor
    Ort::ConstValue input_tensor = context.GetInput(0);
    const void* input_data = input_tensor.GetTensorRawData();

    // Allocate output tensor
    Ort::UnownedValue output = context.GetOutput(0, output_shape_);
    void* output_data = output.GetTensorMutableRawData();

    // Calculate total elements
    size_t num_elements = 1;
    for (auto dim : output_shape_) {
      num_elements *= dim;
    }

    // Reshape is just a memory copy (data layout doesn't change)
    hipError_t err = hipMemcpy(output_data, input_data, 
                               num_elements * element_size_,
                               hipMemcpyDeviceToDevice);
    if (err != hipSuccess) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, 
                   "hipMemcpy failed: " << hipGetErrorString(err));
    }

    return nullptr;
  }

  OrtStatus* ExecuteTranspose(Ort::KernelContext& context) {
    Ort::ConstValue input_tensor = context.GetInput(0);
    const void* input_data = input_tensor.GetTensorRawData();

    Ort::UnownedValue output = context.GetOutput(0, output_shape_);
    void* output_data = output.GetTensorMutableRawData();

    size_t rank = input_shape_.size();

    // For 4D tensors, use GPU kernel
    if (rank == 4 && !is_float16_) {
      launch_transpose_4d_f32(
          static_cast<const float*>(input_data),
          static_cast<float*>(output_data),
          input_shape_[0], input_shape_[1], input_shape_[2], input_shape_[3],
          perm_[0], perm_[1], perm_[2], perm_[3],
          nullptr);  // Use default stream

      hipError_t err = hipGetLastError();
      if (err != hipSuccess) {
        RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                     "Transpose kernel failed: " << hipGetErrorString(err));
      }

      err = hipDeviceSynchronize();
      if (err != hipSuccess) {
        RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                     "hipDeviceSynchronize failed: " << hipGetErrorString(err));
      }

      return nullptr;
    }

    // For other ranks, use CPU fallback
    size_t num_elements = 1;
    for (auto dim : output_shape_) {
      num_elements *= dim;
    }
    return ExecuteTransposeCPU(input_data, output_data, num_elements);
  }

  OrtStatus* ExecuteTransposeCPU(const void* input, void* output, size_t num_elements) {
    // Allocate host buffers
    std::vector<float> h_input(num_elements);
    std::vector<float> h_output(num_elements);

    // Copy input from device to host
    hipError_t err = hipMemcpy(h_input.data(), input, 
                               num_elements * element_size_,
                               hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                   "hipMemcpy D2H failed: " << hipGetErrorString(err));
    }

    // Perform transpose on CPU
    size_t rank = input_shape_.size();
    
    // Calculate strides for input
    std::vector<int64_t> in_strides(rank);
    int64_t stride = 1;
    for (int i = static_cast<int>(rank) - 1; i >= 0; --i) {
      in_strides[i] = stride;
      stride *= input_shape_[i];
    }

    // Calculate strides for output
    std::vector<int64_t> out_strides(rank);
    stride = 1;
    for (int i = static_cast<int>(rank) - 1; i >= 0; --i) {
      out_strides[i] = stride;
      stride *= output_shape_[i];
    }

    // Transpose element by element
    std::vector<int64_t> indices(rank, 0);
    for (size_t i = 0; i < num_elements; ++i) {
      // Calculate input index
      int64_t in_idx = 0;
      for (size_t d = 0; d < rank; ++d) {
        in_idx += indices[d] * in_strides[d];
      }

      // Calculate output index (apply permutation)
      int64_t out_idx = 0;
      for (size_t d = 0; d < rank; ++d) {
        out_idx += indices[perm_[d]] * out_strides[d];
      }

      h_output[out_idx] = h_input[in_idx];

      // Increment indices
      for (int d = static_cast<int>(rank) - 1; d >= 0; --d) {
        indices[d]++;
        if (indices[d] < input_shape_[d]) break;
        indices[d] = 0;
      }
    }

    // Copy output from host to device
    err = hipMemcpy(output, h_output.data(),
                    num_elements * element_size_,
                    hipMemcpyHostToDevice);
    if (err != hipSuccess) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                   "hipMemcpy H2D failed: " << hipGetErrorString(err));
    }

    return nullptr;
  }

  OrtStatus* ExecuteMul(Ort::KernelContext& context) {
    Ort::ConstValue input_a = context.GetInput(0);
    Ort::ConstValue input_b = context.GetInput(1);
    const void* data_a = input_a.GetTensorRawData();
    const void* data_b = input_b.GetTensorRawData();

    Ort::UnownedValue output = context.GetOutput(0, output_shape_);
    void* output_data = output.GetTensorMutableRawData();

    // Calculate sizes
    size_t size_a = 1, size_b = 1, size_out = 1;
    for (auto d : input_shape_) size_a *= d;
    for (auto d : input_shape_b_) size_b *= d;
    for (auto d : output_shape_) size_out *= d;

    // Use GPU kernel for float32
    if (!is_float16_) {
      launch_mul_f32(
          static_cast<const float*>(data_a),
          static_cast<const float*>(data_b),
          static_cast<float*>(output_data),
          size_out, size_a, size_b,
          nullptr);  // Use default stream

      hipError_t err = hipGetLastError();
      if (err != hipSuccess) {
        RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                     "Mul kernel failed: " << hipGetErrorString(err));
      }

      err = hipDeviceSynchronize();
      if (err != hipSuccess) {
        RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                     "hipDeviceSynchronize failed: " << hipGetErrorString(err));
      }

      return nullptr;
    }

    // CPU fallback for float16 or complex broadcasting
    return ExecuteMulCPU(data_a, data_b, output_data, size_a, size_b, size_out);
  }

  OrtStatus* ExecuteMulCPU(const void* data_a, const void* data_b, void* output_data,
                           size_t size_a, size_t size_b, size_t size_out) {
    std::vector<float> h_a(size_a), h_b(size_b), h_out(size_out);

    hipError_t err = hipMemcpy(h_a.data(), data_a, size_a * element_size_, hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "hipMemcpy D2H failed for input A");
    }

    err = hipMemcpy(h_b.data(), data_b, size_b * element_size_, hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "hipMemcpy D2H failed for input B");
    }

    // Element-wise multiplication with broadcasting
    if (size_a == size_out && size_b == size_out) {
      for (size_t i = 0; i < size_out; ++i) {
        h_out[i] = h_a[i] * h_b[i];
      }
    } else if (size_b == 1) {
      float scalar = h_b[0];
      for (size_t i = 0; i < size_out; ++i) {
        h_out[i] = h_a[i] * scalar;
      }
    } else if (size_a == 1) {
      float scalar = h_a[0];
      for (size_t i = 0; i < size_out; ++i) {
        h_out[i] = scalar * h_b[i];
      }
    }

    err = hipMemcpy(output_data, h_out.data(), size_out * element_size_, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "hipMemcpy H2D failed for output");
    }

    return nullptr;
  }

  OrtStatus* ExecuteSoftmax(Ort::KernelContext& context) {
    Ort::ConstValue input_tensor = context.GetInput(0);
    const void* input_data = input_tensor.GetTensorRawData();

    Ort::UnownedValue output = context.GetOutput(0, output_shape_);
    void* output_data = output.GetTensorMutableRawData();

    size_t num_elements = 1;
    for (auto d : output_shape_) num_elements *= d;

    // Determine axis
    int64_t axis = softmax_axis_;
    int64_t rank = static_cast<int64_t>(output_shape_.size());
    if (axis < 0) axis += rank;

    // Calculate dimensions
    int64_t outer_size = 1, inner_size = 1, axis_size = output_shape_[axis];
    for (int64_t i = 0; i < axis; ++i) outer_size *= output_shape_[i];
    for (int64_t i = axis + 1; i < rank; ++i) inner_size *= output_shape_[i];

    // Use GPU kernel for float32
    if (!is_float16_) {
      if (inner_size == 1) {
        // Simple 2D case
        launch_softmax_2d_f32(
            static_cast<const float*>(input_data),
            static_cast<float*>(output_data),
            axis_size, outer_size,
            nullptr);  // Use default stream
      } else {
        // 3D case
        launch_softmax_3d_f32(
            static_cast<const float*>(input_data),
            static_cast<float*>(output_data),
            axis_size, inner_size, outer_size,
            nullptr);  // Use default stream
      }

      hipError_t err = hipGetLastError();
      if (err != hipSuccess) {
        RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                     "Softmax kernel failed: " << hipGetErrorString(err));
      }

      err = hipDeviceSynchronize();
      if (err != hipSuccess) {
        RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                     "hipDeviceSynchronize failed: " << hipGetErrorString(err));
      }

      return nullptr;
    }

    // CPU fallback for float16
    return ExecuteSoftmaxCPU(input_data, output_data, num_elements, axis_size, inner_size, outer_size);
  }

  OrtStatus* ExecuteSoftmaxCPU(const void* input_data, void* output_data, size_t num_elements,
                               int64_t axis_size, int64_t inner_size, int64_t outer_size) {
    std::vector<float> h_input(num_elements), h_output(num_elements);

    hipError_t err = hipMemcpy(h_input.data(), input_data, 
                               num_elements * element_size_, hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "hipMemcpy D2H failed for softmax input");
    }

    // Compute softmax along axis
    for (int64_t outer = 0; outer < outer_size; ++outer) {
      for (int64_t inner = 0; inner < inner_size; ++inner) {
        // Find max for numerical stability
        float max_val = -std::numeric_limits<float>::infinity();
        for (int64_t a = 0; a < axis_size; ++a) {
          int64_t idx = outer * axis_size * inner_size + a * inner_size + inner;
          max_val = std::max(max_val, h_input[idx]);
        }

        // Compute exp and sum
        float sum_exp = 0.0f;
        for (int64_t a = 0; a < axis_size; ++a) {
          int64_t idx = outer * axis_size * inner_size + a * inner_size + inner;
          h_output[idx] = std::exp(h_input[idx] - max_val);
          sum_exp += h_output[idx];
        }

        // Normalize
        for (int64_t a = 0; a < axis_size; ++a) {
          int64_t idx = outer * axis_size * inner_size + a * inner_size + inner;
          h_output[idx] /= sum_exp;
        }
      }
    }

    err = hipMemcpy(output_data, h_output.data(), 
                    num_elements * element_size_, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "hipMemcpy H2D failed for softmax output");
    }

    return nullptr;
  }

  OrtStatus* ExecuteTile(Ort::KernelContext& context) {
    Ort::ConstValue input_tensor = context.GetInput(0);
    const void* input_data = input_tensor.GetTensorRawData();

    Ort::UnownedValue output = context.GetOutput(0, output_shape_);
    void* output_data = output.GetTensorMutableRawData();

    // Calculate total elements
    size_t num_elements = 1;
    for (auto d : output_shape_) num_elements *= d;

    // Use GPU kernel for float32
    if (!is_float16_) {
      // Calculate strides
      int64_t rank = input_shape_.size();
      std::vector<int64_t> in_strides(rank), out_strides(rank);
      int64_t in_stride = 1, out_stride = 1;
      for (int i = rank - 1; i >= 0; --i) {
        in_strides[i] = in_stride;
        out_strides[i] = out_stride;
        in_stride *= input_shape_[i];
        out_stride *= output_shape_[i];
      }

      // Allocate device memory for shape/stride arrays
      int64_t *d_input_shape, *d_output_shape, *d_input_strides, *d_output_strides;
      hipMalloc(&d_input_shape, rank * sizeof(int64_t));
      hipMalloc(&d_output_shape, rank * sizeof(int64_t));
      hipMalloc(&d_input_strides, rank * sizeof(int64_t));
      hipMalloc(&d_output_strides, rank * sizeof(int64_t));

      hipMemcpy(d_input_shape, input_shape_.data(), rank * sizeof(int64_t), hipMemcpyHostToDevice);
      hipMemcpy(d_output_shape, output_shape_.data(), rank * sizeof(int64_t), hipMemcpyHostToDevice);
      hipMemcpy(d_input_strides, in_strides.data(), rank * sizeof(int64_t), hipMemcpyHostToDevice);
      hipMemcpy(d_output_strides, out_strides.data(), rank * sizeof(int64_t), hipMemcpyHostToDevice);

      launch_tile_f32(
          static_cast<const float*>(input_data),
          static_cast<float*>(output_data),
          rank, d_input_shape, d_output_shape,
          d_input_strides, d_output_strides,
          num_elements, nullptr);

      hipError_t err = hipGetLastError();
      hipFree(d_input_shape);
      hipFree(d_output_shape);
      hipFree(d_input_strides);
      hipFree(d_output_strides);

      if (err != hipSuccess) {
        RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                     "Tile kernel failed: " << hipGetErrorString(err));
      }

      err = hipDeviceSynchronize();
      if (err != hipSuccess) {
        RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                     "hipDeviceSynchronize failed: " << hipGetErrorString(err));
      }

      return nullptr;
    }

    // CPU fallback for float16
    return ExecuteTileCPU(input_data, output_data, num_elements);
  }

  OrtStatus* ExecuteTileCPU(const void* input_data, void* output_data, size_t num_elements) {
    std::vector<float> h_input, h_output(num_elements);
    size_t input_size = 1;
    for (auto d : input_shape_) input_size *= d;
    h_input.resize(input_size);

    hipMemcpy(h_input.data(), input_data, input_size * element_size_, hipMemcpyDeviceToHost);

    // Compute tile on CPU
    int64_t rank = input_shape_.size();
    std::vector<int64_t> in_strides(rank), out_strides(rank);
    int64_t in_stride = 1, out_stride = 1;
    for (int i = rank - 1; i >= 0; --i) {
      in_strides[i] = in_stride;
      out_strides[i] = out_stride;
      in_stride *= input_shape_[i];
      out_stride *= output_shape_[i];
    }

    for (size_t out_idx = 0; out_idx < num_elements; ++out_idx) {
      int64_t rem = out_idx;
      int64_t in_idx = 0;
      for (int64_t d = 0; d < rank; ++d) {
        int64_t out_coord = rem / out_strides[d];
        rem = rem % out_strides[d];
        int64_t in_coord = out_coord % input_shape_[d];
        in_idx += in_coord * in_strides[d];
      }
      h_output[out_idx] = h_input[in_idx];
    }

    hipMemcpy(output_data, h_output.data(), num_elements * element_size_, hipMemcpyHostToDevice);
    return nullptr;
  }

  OrtStatus* ExecuteConcat(Ort::KernelContext& context) {
    // Get all inputs
    size_t num_inputs = concat_input_shapes_.size();
    std::vector<Ort::ConstValue> input_tensors;
    std::vector<const void*> input_ptrs;
    
    for (size_t i = 0; i < num_inputs; ++i) {
      input_tensors.push_back(context.GetInput(i));
      input_ptrs.push_back(input_tensors[i].GetTensorRawData());
    }

    Ort::UnownedValue output = context.GetOutput(0, output_shape_);
    void* output_data = output.GetTensorMutableRawData();

    size_t num_elements = 1;
    for (auto d : output_shape_) num_elements *= d;

    // Use GPU kernel for float32
    if (!is_float16_) {
      int64_t rank = output_shape_.size();
      int64_t axis = concat_axis_;
      if (axis < 0) axis += rank;

      // Allocate device arrays
      const float** d_inputs;
      int64_t* d_output_shape;
      int64_t** d_input_shapes;
      int64_t* d_concat_offsets;

      hipMalloc(&d_inputs, num_inputs * sizeof(float*));
      hipMalloc(&d_output_shape, rank * sizeof(int64_t));
      hipMalloc(&d_input_shapes, num_inputs * sizeof(int64_t*));
      hipMalloc(&d_concat_offsets, num_inputs * sizeof(int64_t));

      std::vector<float*> h_inputs(num_inputs);
      for (size_t i = 0; i < num_inputs; ++i) {
        h_inputs[i] = const_cast<float*>(static_cast<const float*>(input_ptrs[i]));
      }
      hipMemcpy(d_inputs, h_inputs.data(), num_inputs * sizeof(float*), hipMemcpyHostToDevice);

      hipMemcpy(d_output_shape, output_shape_.data(), rank * sizeof(int64_t), hipMemcpyHostToDevice);

      // Allocate and copy input shapes
      std::vector<int64_t*> h_input_shape_ptrs(num_inputs);
      for (size_t i = 0; i < num_inputs; ++i) {
        hipMalloc(&h_input_shape_ptrs[i], rank * sizeof(int64_t));
        hipMemcpy(h_input_shape_ptrs[i], concat_input_shapes_[i].data(), 
                  rank * sizeof(int64_t), hipMemcpyHostToDevice);
      }
      hipMemcpy(d_input_shapes, h_input_shape_ptrs.data(), 
                num_inputs * sizeof(int64_t*), hipMemcpyHostToDevice);

      // Not used in current kernel implementation but kept for API compatibility
      std::vector<int64_t> offsets(num_inputs, 0);
      hipMemcpy(d_concat_offsets, offsets.data(), num_inputs * sizeof(int64_t), hipMemcpyHostToDevice);

      launch_concat_f32(
          static_cast<float*>(output_data),
          d_inputs, num_inputs, axis, rank,
          d_output_shape, const_cast<const int64_t**>(d_input_shapes),
          d_concat_offsets, num_elements, nullptr);

      hipError_t err = hipGetLastError();
      
      // Cleanup
      hipFree(d_inputs);
      hipFree(d_output_shape);
      for (auto ptr : h_input_shape_ptrs) hipFree(ptr);
      hipFree(d_input_shapes);
      hipFree(d_concat_offsets);

      if (err != hipSuccess) {
        RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                     "Concat kernel failed: " << hipGetErrorString(err));
      }

      err = hipDeviceSynchronize();
      if (err != hipSuccess) {
        RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                     "hipDeviceSynchronize failed: " << hipGetErrorString(err));
      }

      return nullptr;
    }

    // CPU fallback
    return ExecuteConcatCPU(input_ptrs, output_data, num_elements);
  }

  OrtStatus* ExecuteConcatCPU(const std::vector<const void*>& input_ptrs, void* output_data, size_t num_elements) {
    // Simple CPU concat along axis
    int64_t rank = output_shape_.size();
    int64_t axis = concat_axis_;
    if (axis < 0) axis += rank;

    std::vector<float> h_output(num_elements);
    std::vector<std::vector<float>> h_inputs(input_ptrs.size());
    
    for (size_t i = 0; i < input_ptrs.size(); ++i) {
      size_t size = 1;
      for (auto d : concat_input_shapes_[i]) size *= d;
      h_inputs[i].resize(size);
      hipMemcpy(h_inputs[i].data(), input_ptrs[i], size * element_size_, hipMemcpyDeviceToHost);
    }

    // Concat logic on CPU
    size_t out_idx = 0;
    for (const auto& h_input : h_inputs) {
      for (float val : h_input) {
        h_output[out_idx++] = val;
      }
    }

    hipMemcpy(output_data, h_output.data(), num_elements * element_size_, hipMemcpyHostToDevice);
    return nullptr;
  }

  const OrtApi& ort_api_;
  OpType op_type_{OpType::Unknown};
  std::vector<int64_t> output_shape_;
  std::vector<int64_t> input_shape_;
  std::vector<int64_t> input_shape_b_;  // For Mul
  std::vector<int64_t> perm_;  // For Transpose
  int64_t softmax_axis_{-1};   // For Softmax
  int64_t concat_axis_{0};     // For Concat
  std::vector<std::vector<int64_t>> concat_input_shapes_;  // For Concat
  size_t element_size_{sizeof(float)};
  bool is_float16_{false};
  bool initialized_{false};
};

//
// ElementwiseGraph implementation
//

ElementwiseGraph::ElementwiseGraph(const OrtApi& ort_api)
    : impl_(std::make_unique<ElementwiseGraphImpl>(ort_api)) {}

ElementwiseGraph::~ElementwiseGraph() = default;

OrtStatus* ElementwiseGraph::Build(
    const std::vector<Ort::ConstValueInfo>& graph_inputs,
    const std::vector<Ort::ConstValueInfo>& graph_outputs,
    const std::vector<Ort::ConstNode>& nodes) {
  return impl_->Build(graph_inputs, graph_outputs, nodes);
}

OrtStatus* ElementwiseGraph::Execute(OrtKernelContext* kernel_ctx) {
  return impl_->Execute(kernel_ctx);
}

}  // namespace hipdnn_ep
