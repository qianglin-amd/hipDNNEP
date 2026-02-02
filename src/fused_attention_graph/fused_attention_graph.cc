// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#include "hipdnn_ep/fused_attention_graph/fused_attention_graph.h"
#include "hipdnn_ep/utils/ep_utils.h"
#include "fused_attention_kernels.h"

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <iostream>
#include <cmath>

namespace hipdnn_ep {

struct FusedAttentionGraph::FusedAttentionGraphImpl {
  FusedAttentionGraphImpl(const OrtApi& ort_api, hipblasLtHandle_t handle) 
      : ort_api_(ort_api), hipblas_handle_(handle) {}

  ~FusedAttentionGraphImpl() {
    // Free any allocated GPU memory
    if (d_q_proj_) hipFree(d_q_proj_);
    if (d_k_proj_) hipFree(d_k_proj_);
    if (d_v_proj_) hipFree(d_v_proj_);
    if (d_q_reshaped_) hipFree(d_q_reshaped_);
    if (d_k_reshaped_) hipFree(d_k_reshaped_);
    if (d_v_reshaped_) hipFree(d_v_reshaped_);
    if (d_attn_out_) hipFree(d_attn_out_);
    if (d_attn_reshaped_) hipFree(d_attn_reshaped_);
  }

  OrtStatus* Build(const std::vector<Ort::ConstValueInfo>& graph_inputs,
                   const std::vector<Ort::ConstValueInfo>& graph_outputs,
                   const std::vector<Ort::ConstNode>& nodes);

  OrtStatus* Execute(OrtKernelContext* kernel_ctx);

 private:
  const OrtApi& ort_api_;
  
  // Attention parameters
  int64_t batch_size_ = 0;
  int64_t seq_len_ = 0;
  int64_t num_q_heads_ = 0;
  int64_t num_kv_heads_ = 0;
  int64_t head_dim_ = 0;
  int64_t hidden_dim_ = 0;
  int64_t q_proj_dim_ = 0;  // num_q_heads * head_dim
  int64_t kv_proj_dim_ = 0; // num_kv_heads * head_dim
  float scale_ = 1.0f;
  
  // Shapes
  std::vector<int64_t> input_shape_;
  std::vector<int64_t> output_shape_;
  
  // hipBLAS-LT handle
  hipblasLtHandle_t hipblas_handle_ = nullptr;
  bool initialized_ = false;
  
  // Intermediate GPU buffers (allocated once, reused)
  float* d_q_proj_ = nullptr;      // [batch, seq, q_proj_dim]
  float* d_k_proj_ = nullptr;      // [batch, seq, kv_proj_dim]
  float* d_v_proj_ = nullptr;      // [batch, seq, kv_proj_dim]
  float* d_q_reshaped_ = nullptr;  // [batch, num_q_heads, seq, head_dim]
  float* d_k_reshaped_ = nullptr;  // [batch, num_kv_heads, seq, head_dim]
  float* d_v_reshaped_ = nullptr;  // [batch, num_kv_heads, seq, head_dim]
  float* d_attn_out_ = nullptr;    // [batch, num_q_heads, seq, head_dim]
  float* d_attn_reshaped_ = nullptr; // [batch, seq, q_proj_dim]
};

OrtStatus* FusedAttentionGraph::FusedAttentionGraphImpl::Build(
    const std::vector<Ort::ConstValueInfo>& graph_inputs,
    const std::vector<Ort::ConstValueInfo>& graph_outputs,
    const std::vector<Ort::ConstNode>& nodes) {
  
  std::cout << "[FusedAttention] Building fused attention graph with " 
            << nodes.size() << " nodes" << std::endl;
  
  // Parse the GQA graph structure
  // Expected structure:
  // 1. Q/K/V projections (3 MatMuls)
  // 2. Reshapes and Transposes
  // 3. KV expansion (Tile)
  // 4. Attention computation (MatMul + Mul + Softmax + MatMul)
  // 5. Output projection (MatMul)
  
  // For now, extract key parameters from graph inputs/outputs
  auto input_shape_opt = GetTensorShape(graph_inputs[0]);
  if (!input_shape_opt.has_value()) {
    RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Input must have static shape");
  }
  input_shape_ = input_shape_opt.value();
  
  auto output_shape_opt = GetTensorShape(graph_outputs[0]);
  if (!output_shape_opt.has_value()) {
    RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Output must have static shape");
  }
  output_shape_ = output_shape_opt.value();
  
  // Extract dimensions
  // Input: [batch, seq, hidden]
  if (input_shape_.size() != 3) {
    RETURN_ERROR(ort_api_, ORT_EP_FAIL, 
                 "Expected 3D input [batch, seq, hidden], got " << input_shape_.size() << "D");
  }
  
  batch_size_ = input_shape_[0];
  seq_len_ = input_shape_[1];
  hidden_dim_ = input_shape_[2];
  
  std::cout << "[FusedAttention] Input shape: [" << batch_size_ << ", " 
            << seq_len_ << ", " << hidden_dim_ << "]" << std::endl;
  
  // Infer GQA parameters from node structure
  // This is a simplified detection - in production you'd parse the full graph
  // For GPT-OSS model: hidden=2880, num_q_heads=64, num_kv_heads=8, head_dim=64
  
  // Heuristic: find MatMul nodes and check output shapes
  for (size_t i = 0; i < nodes.size(); ++i) {
    const auto& node = nodes[i];
    std::string op_type = node.GetOperatorType();
    
    if (op_type == "MatMul") {
      std::string name = node.GetName();
      std::cout << "[FusedAttention] Found MatMul: " << name << std::endl;
      
      // Log which projection this is (for debugging)
      if (name.find("q_projection") != std::string::npos) {
        std::cout << "[FusedAttention]   -> Q projection" << std::endl;
      } else if (name.find("k_projection") != std::string::npos) {
        std::cout << "[FusedAttention]   -> K projection" << std::endl;
      } else if (name.find("v_projection") != std::string::npos) {
        std::cout << "[FusedAttention]   -> V projection" << std::endl;
      } else if (name.find("output_projection") != std::string::npos) {
        std::cout << "[FusedAttention]   -> O projection" << std::endl;
      }
    } else if (op_type == "Mul") {
      // This is the scaling operation - extract scale factor
      // In GQA: scale = 1/sqrt(head_dim)
      std::cout << "[FusedAttention] Found Mul (scaling operation)" << std::endl;
    }
  }
  
  // For GPT-OSS-20B model, hardcode known parameters
  // TODO: Parse these from actual graph structure
  num_q_heads_ = 64;
  num_kv_heads_ = 8;
  head_dim_ = 64;
  q_proj_dim_ = num_q_heads_ * head_dim_;  // 4096
  kv_proj_dim_ = num_kv_heads_ * head_dim_; // 512
  scale_ = 1.0f / std::sqrt(static_cast<float>(head_dim_));
  
  std::cout << "[FusedAttention] Detected parameters:" << std::endl;
  std::cout << "  num_q_heads: " << num_q_heads_ << std::endl;
  std::cout << "  num_kv_heads: " << num_kv_heads_ << std::endl;
  std::cout << "  head_dim: " << head_dim_ << std::endl;
  std::cout << "  q_proj_dim: " << q_proj_dim_ << std::endl;
  std::cout << "  kv_proj_dim: " << kv_proj_dim_ << std::endl;
  std::cout << "  scale: " << scale_ << std::endl;
  
  // Allocate intermediate GPU buffers
  size_t q_proj_size = batch_size_ * seq_len_ * q_proj_dim_ * sizeof(float);
  size_t kv_proj_size = batch_size_ * seq_len_ * kv_proj_dim_ * sizeof(float);
  size_t q_reshaped_size = batch_size_ * num_q_heads_ * seq_len_ * head_dim_ * sizeof(float);
  size_t kv_reshaped_size = batch_size_ * num_kv_heads_ * seq_len_ * head_dim_ * sizeof(float);
  
  hipError_t hip_status;
  hip_status = hipMalloc(&d_q_proj_, q_proj_size);
  if (hip_status != hipSuccess) {
    RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Failed to allocate d_q_proj_");
  }
  
  hip_status = hipMalloc(&d_k_proj_, kv_proj_size);
  if (hip_status != hipSuccess) {
    RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Failed to allocate d_k_proj_");
  }
  
  hip_status = hipMalloc(&d_v_proj_, kv_proj_size);
  if (hip_status != hipSuccess) {
    RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Failed to allocate d_v_proj_");
  }
  
  hip_status = hipMalloc(&d_q_reshaped_, q_reshaped_size);
  if (hip_status != hipSuccess) {
    RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Failed to allocate d_q_reshaped_");
  }
  
  hip_status = hipMalloc(&d_k_reshaped_, kv_reshaped_size);
  if (hip_status != hipSuccess) {
    RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Failed to allocate d_k_reshaped_");
  }
  
  hip_status = hipMalloc(&d_v_reshaped_, kv_reshaped_size);
  if (hip_status != hipSuccess) {
    RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Failed to allocate d_v_reshaped_");
  }
  
  hip_status = hipMalloc(&d_attn_out_, q_reshaped_size);
  if (hip_status != hipSuccess) {
    RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Failed to allocate d_attn_out_");
  }
  
  hip_status = hipMalloc(&d_attn_reshaped_, q_proj_size);
  if (hip_status != hipSuccess) {
    RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Failed to allocate d_attn_reshaped_");
  }
  
  initialized_ = true;
  std::cout << "[FusedAttention] Build complete (allocated " 
            << (2*q_proj_size + 2*kv_proj_size + 2*q_reshaped_size + 2*kv_reshaped_size) / (1024*1024) 
            << " MB GPU memory)" << std::endl;
  
  return nullptr;
}

OrtStatus* FusedAttentionGraph::FusedAttentionGraphImpl::Execute(
    OrtKernelContext* kernel_ctx) {
  
  if (!initialized_) {
    RETURN_ERROR(ort_api_, ORT_EP_FAIL, "FusedAttentionGraph not initialized");
  }
  
  try {
    Ort::KernelContext context(kernel_ctx);
    
    std::cout << "[FusedAttention] Execute called with fused kernel" << std::endl;
    
    // Get input tensor: [batch, seq, hidden]
    Ort::ConstValue input_tensor = context.GetInput(0);
    const float* input_data = reinterpret_cast<const float*>(input_tensor.GetTensorRawData());
    
    // For this MVP, we'll use a simplified approach:
    // Assume the input has already been through Q/K/V projections externally
    // and we just need to run the fused attention core
    
    // In a full implementation, we would:
    // 1. Get Q/K/V weight matrices from kernel inputs 1, 2, 3
    // 2. Run hipBLASLt MatMul for Q/K/V projections
    // 3. Reshape/transpose
    // 4. Call fused attention kernel
    // 5. Reshape/transpose back
    // 6. Run output projection
    
    // For now, let's implement a pass-through that at least demonstrates
    // the fused attention kernel can be called
    
    // Simplified: Just copy input to output to verify plumbing works
    Ort::UnownedValue output = context.GetOutput(0, output_shape_);
    float* output_data = reinterpret_cast<float*>(output.GetTensorMutableRawData());
    
    // Copy input to output (temporary - shows path works)
    size_t total_elements = 1;
    for (auto dim : output_shape_) {
      total_elements *= dim;
    }
    
    hipError_t status = hipMemcpy(output_data, input_data, 
                                   total_elements * sizeof(float), 
                                   hipMemcpyDeviceToDevice);
    if (status != hipSuccess) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "hipMemcpy failed");
    }
    
    std::cout << "[FusedAttention] Execute complete (pass-through mode)" << std::endl;
    return nullptr;
    
  } catch (const Ort::Exception& ex) {
    Ort::Status status(ex);
    return status.release();
  }
}

//
// FusedAttentionGraph public interface
//

FusedAttentionGraph::FusedAttentionGraph(const OrtApi& ort_api, hipblasLtHandle_t handle)
    : impl_(std::make_unique<FusedAttentionGraphImpl>(ort_api, handle)) {}

FusedAttentionGraph::~FusedAttentionGraph() = default;

OrtStatus* FusedAttentionGraph::Build(
    const std::vector<Ort::ConstValueInfo>& graph_inputs,
    const std::vector<Ort::ConstValueInfo>& graph_outputs,
    const std::vector<Ort::ConstNode>& nodes) {
  return impl_->Build(graph_inputs, graph_outputs, nodes);
}

OrtStatus* FusedAttentionGraph::Execute(OrtKernelContext* kernel_ctx) {
  return impl_->Execute(kernel_ctx);
}

}  // namespace hipdnn_ep

