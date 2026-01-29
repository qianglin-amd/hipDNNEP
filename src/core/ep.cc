// Copyright (c) 2025, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#include "hipdnn_ep/core/ep.h"
#include "hipdnn_ep/core/ep_factory.h"
#include "hipdnn_ep/core/kernel.h"
#include "hipdnn_ep/core/node_compute_info.h"
#include "hipdnn_ep/utils/ep_utils.h"

#if HIPDNN_EP_HAS_HIPBLASLT
#include "hipdnn_ep/blas_graph/blas_graph.h"
#endif

#if HIPDNN_EP_HAS_HIPDNN
#include <hipdnn_backend.h>
#endif

namespace hipdnn_ep {

namespace {

// Check if a Conv node is supported by this EP
static bool IsSupportedConv(Ort::ConstNode node) {
  try {
    std::vector<Ort::ConstValueInfo> inputs = node.GetInputs();
    std::vector<Ort::ConstValueInfo> outputs = node.GetOutputs();

    // Conv requires at least 2 inputs (X, W) and optionally bias
    if (inputs.size() < 2 || outputs.size() != 1) {
      return false;
    }

    // Check data types - we support float and float16
    ONNXTensorElementDataType x_type = GetTensorElementType(inputs[0]);
    ONNXTensorElementDataType w_type = GetTensorElementType(inputs[1]);
    ONNXTensorElementDataType y_type = GetTensorElementType(outputs[0]);

    bool supported_type =
        (x_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
         x_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) &&
        x_type == w_type && x_type == y_type;

    if (!supported_type) {
      return false;
    }

    // Check if it's a 2D convolution (4D tensors: NCHW)
    auto x_shape = GetTensorShape(inputs[0]);
    auto w_shape = GetTensorShape(inputs[1]);

    if (!x_shape.has_value() || !w_shape.has_value()) {
      return false;  // Dynamic shapes not supported yet
    }

    if (x_shape->size() != 4 || w_shape->size() != 4) {
      return false;  // Only 2D conv supported
    }

    // Check auto_pad - only NOTSET supported (explicit padding)
    std::string auto_pad = GetStringAttrOrDefault(node, "auto_pad", "NOTSET");
    if (auto_pad != "NOTSET") {
      return false;
    }

    // Check group - only 1 supported (no grouped/depthwise convolutions)
    int64_t group = GetIntAttrOrDefault(node, "group", 1);
    if (group != 1) {
      return false;
    }

    // Check dilations - only [1,1] supported (no dilated convolutions)
    std::vector<int64_t> dilations = GetIntsAttrOrDefault(node, "dilations", {1, 1});
    if (dilations.size() != 2 || dilations[0] != 1 || dilations[1] != 1) {
      return false;
    }

    return true;

  } catch (...) {
    return false;
  }
}

// Check if a MatMul node is supported by this EP
// Supports 2D, 3D, and 4D (batched) MatMul operations
static bool IsSupportedMatMul(Ort::ConstNode node) {
  try {
    std::vector<Ort::ConstValueInfo> inputs = node.GetInputs();
    std::vector<Ort::ConstValueInfo> outputs = node.GetOutputs();

    // MatMul requires exactly 2 inputs and 1 output
    if (inputs.size() != 2 || outputs.size() != 1) {
      return false;
    }

    // Check data types - we support float and float16
    ONNXTensorElementDataType a_type = GetTensorElementType(inputs[0]);
    ONNXTensorElementDataType b_type = GetTensorElementType(inputs[1]);
    ONNXTensorElementDataType y_type = GetTensorElementType(outputs[0]);

    bool supported_type =
        (a_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
         a_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) &&
        a_type == b_type && a_type == y_type;

    if (!supported_type) {
      return false;
    }

    // Check shapes - support 2D, 3D, and 4D tensors
    auto a_shape = GetTensorShape(inputs[0]);
    auto b_shape = GetTensorShape(inputs[1]);

    if (!a_shape.has_value() || !b_shape.has_value()) {
      return false;  // Dynamic shapes not supported yet
    }

    size_t a_rank = a_shape->size();
    size_t b_rank = b_shape->size();

    // Support 2D, 3D, and 4D tensors
    if (a_rank < 2 || a_rank > 4 || b_rank < 2 || b_rank > 4) {
      return false;
    }

    // Get the last two dimensions (matrix dimensions)
    // For MatMul: A[..., M, K] @ B[..., K, N] = Y[..., M, N]
    int64_t a_k = (*a_shape)[a_rank - 1];  // K dimension of A
    int64_t b_k = (*b_shape)[b_rank - 2];  // K dimension of B

    // Verify K dimensions match
    if (a_k != b_k) {
      return false;  // K dimensions must match
    }

    // For batched matmul, check batch dimensions are compatible
    // Batch dims must be equal or broadcastable (1 or equal)
    if (a_rank > 2 && b_rank > 2) {
      // Both have batch dimensions - check they're compatible
      size_t max_batch_dims = std::max(a_rank, b_rank) - 2;
      for (size_t i = 0; i < max_batch_dims; ++i) {
        int64_t a_dim = 1, b_dim = 1;
        if (i < a_rank - 2) {
          a_dim = (*a_shape)[a_rank - 3 - i];
        }
        if (i < b_rank - 2) {
          b_dim = (*b_shape)[b_rank - 3 - i];
        }
        // Must be equal or one of them is 1 (broadcastable)
        if (a_dim != b_dim && a_dim != 1 && b_dim != 1) {
          return false;
        }
      }
    }

    return true;

  } catch (...) {
    return false;
  }
}

// Check if a Gemm node is supported by this EP
static bool IsSupportedGemm(Ort::ConstNode node) {
  try {
    std::vector<Ort::ConstValueInfo> inputs = node.GetInputs();
    std::vector<Ort::ConstValueInfo> outputs = node.GetOutputs();

    // Gemm requires 2-3 inputs (A, B, optional C) and 1 output
    if (inputs.size() < 2 || inputs.size() > 3 || outputs.size() != 1) {
      return false;
    }

    // Check data types - we support float and float16
    ONNXTensorElementDataType a_type = GetTensorElementType(inputs[0]);
    ONNXTensorElementDataType b_type = GetTensorElementType(inputs[1]);
    ONNXTensorElementDataType y_type = GetTensorElementType(outputs[0]);

    bool supported_type =
        (a_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
         a_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) &&
        a_type == b_type && a_type == y_type;

    if (!supported_type) {
      return false;
    }

    // Check C input type if present
    if (inputs.size() == 3) {
      ONNXTensorElementDataType c_type = GetTensorElementType(inputs[2]);
      if (c_type != a_type) {
        return false;
      }
    }

    // Check shapes - only 2D matrices supported
    auto a_shape = GetTensorShape(inputs[0]);
    auto b_shape = GetTensorShape(inputs[1]);

    if (!a_shape.has_value() || !b_shape.has_value()) {
      return false;  // Dynamic shapes not supported yet
    }

    if (a_shape->size() != 2 || b_shape->size() != 2) {
      return false;  // Only 2D matrices supported
    }

    // Get transpose attributes
    int64_t trans_a = GetIntAttrOrDefault(node, "transA", 0);
    int64_t trans_b = GetIntAttrOrDefault(node, "transB", 0);

    // Compute effective dimensions after transpose
    // A: transA ? (K, M) : (M, K)
    // B: transB ? (N, K) : (K, N)
    int64_t a_k = trans_a ? (*a_shape)[0] : (*a_shape)[1];
    int64_t b_k = trans_b ? (*b_shape)[1] : (*b_shape)[0];

    if (a_k != b_k) {
      return false;  // K dimensions must match
    }

    // Check C shape if present (must match output shape, no broadcasting)
    if (inputs.size() == 3) {
      auto c_shape = GetTensorShape(inputs[2]);
      if (!c_shape.has_value() || c_shape->size() != 2) {
        return false;
      }

      int64_t m = trans_a ? (*a_shape)[1] : (*a_shape)[0];
      int64_t n = trans_b ? (*b_shape)[0] : (*b_shape)[1];

      if ((*c_shape)[0] != m || (*c_shape)[1] != n) {
        return false;  // C must match output shape (no broadcasting)
      }
    }

    return true;

  } catch (...) {
    return false;
  }
}

// Check if a Reshape node is supported by this EP
// Reshape is a metadata-only operation - no data movement needed
static bool IsSupportedReshape(Ort::ConstNode node) {
  try {
    std::vector<Ort::ConstValueInfo> inputs = node.GetInputs();
    std::vector<Ort::ConstValueInfo> outputs = node.GetOutputs();

    // Reshape requires 2 inputs (data, shape) and 1 output
    if (inputs.size() != 2 || outputs.size() != 1) {
      return false;
    }

    // Check data type - we support float and float16
    ONNXTensorElementDataType dtype = GetTensorElementType(inputs[0]);
    if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      return false;
    }

    // Output type must match input type
    ONNXTensorElementDataType out_type = GetTensorElementType(outputs[0]);
    if (dtype != out_type) {
      return false;
    }

    // Input and output must have static shapes
    auto in_shape = GetTensorShape(inputs[0]);
    auto out_shape = GetTensorShape(outputs[0]);
    if (!in_shape.has_value() || !out_shape.has_value()) {
      return false;
    }

    // Verify element count matches (sanity check)
    int64_t in_elements = 1, out_elements = 1;
    for (auto dim : *in_shape) in_elements *= dim;
    for (auto dim : *out_shape) out_elements *= dim;
    if (in_elements != out_elements) {
      return false;
    }

    return true;
  } catch (...) {
    return false;
  }
}

// Check if a Transpose node is supported by this EP
static bool IsSupportedTranspose(Ort::ConstNode node) {
  try {
    std::vector<Ort::ConstValueInfo> inputs = node.GetInputs();
    std::vector<Ort::ConstValueInfo> outputs = node.GetOutputs();

    // Transpose requires 1 input and 1 output
    if (inputs.size() != 1 || outputs.size() != 1) {
      return false;
    }

    // Check data type - we support float and float16
    ONNXTensorElementDataType dtype = GetTensorElementType(inputs[0]);
    if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      return false;
    }

    // Output type must match input type
    ONNXTensorElementDataType out_type = GetTensorElementType(outputs[0]);
    if (dtype != out_type) {
      return false;
    }

    // Input must have static shape
    auto in_shape = GetTensorShape(inputs[0]);
    if (!in_shape.has_value()) {
      return false;
    }

    // Support 2D, 3D, and 4D tensors
    size_t rank = in_shape->size();
    if (rank < 2 || rank > 4) {
      return false;
    }

    return true;
  } catch (...) {
    return false;
  }
}

// Check if a Mul node is supported by this EP
static bool IsSupportedMul(Ort::ConstNode node) {
  try {
    std::vector<Ort::ConstValueInfo> inputs = node.GetInputs();
    std::vector<Ort::ConstValueInfo> outputs = node.GetOutputs();

    // Mul requires 2 inputs and 1 output
    if (inputs.size() != 2 || outputs.size() != 1) {
      return false;
    }

    // Check data type - we support float and float16
    ONNXTensorElementDataType dtype = GetTensorElementType(inputs[0]);
    if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      return false;
    }

    // All types must match
    if (GetTensorElementType(inputs[1]) != dtype ||
        GetTensorElementType(outputs[0]) != dtype) {
      return false;
    }

    // All shapes must be static for now
    auto shape_a = GetTensorShape(inputs[0]);
    auto shape_b = GetTensorShape(inputs[1]);
    auto shape_out = GetTensorShape(outputs[0]);
    if (!shape_a.has_value() || !shape_b.has_value() || !shape_out.has_value()) {
      return false;
    }

    return true;
  } catch (...) {
    return false;
  }
}

// Check if a Softmax node is supported by this EP
static bool IsSupportedSoftmax(Ort::ConstNode node) {
  try {
    std::vector<Ort::ConstValueInfo> inputs = node.GetInputs();
    std::vector<Ort::ConstValueInfo> outputs = node.GetOutputs();

    // Softmax requires 1 input and 1 output
    if (inputs.size() != 1 || outputs.size() != 1) {
      return false;
    }

    // Check data type - we support float and float16
    ONNXTensorElementDataType dtype = GetTensorElementType(inputs[0]);
    if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      return false;
    }

    // Output type must match input type
    if (GetTensorElementType(outputs[0]) != dtype) {
      return false;
    }

    // Shape must be static
    auto shape = GetTensorShape(inputs[0]);
    if (!shape.has_value()) {
      return false;
    }

    return true;
  } catch (...) {
    return false;
  }
}

// Check if a Tile node is supported by this EP
static bool IsSupportedTile(Ort::ConstNode node) {
  try {
    std::vector<Ort::ConstValueInfo> inputs = node.GetInputs();
    std::vector<Ort::ConstValueInfo> outputs = node.GetOutputs();

    // Tile requires 2 inputs (data, repeats) and 1 output
    if (inputs.size() != 2 || outputs.size() != 1) {
      return false;
    }

    // Check data type - we support float and float16
    ONNXTensorElementDataType dtype = GetTensorElementType(inputs[0]);
    if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      return false;
    }

    // Output type must match input type
    if (GetTensorElementType(outputs[0]) != dtype) {
      return false;
    }

    // Repeats input must be an initializer (constant)
    // For now, we'll just check that input exists - actual initializer check needs graph context
    // This is sufficient for GQA models where repeats are always constant

    // Input and output shapes must be static
    auto input_shape = GetTensorShape(inputs[0]);
    auto output_shape = GetTensorShape(outputs[0]);
    if (!input_shape.has_value() || !output_shape.has_value()) {
      return false;
    }

    return true;
  } catch (...) {
    return false;
  }
}

// Check if a Concat node is supported by this EP
static bool IsSupportedConcat(Ort::ConstNode node) {
  try {
    std::vector<Ort::ConstValueInfo> inputs = node.GetInputs();
    std::vector<Ort::ConstValueInfo> outputs = node.GetOutputs();

    // Concat requires at least 2 inputs and 1 output
    if (inputs.size() < 2 || outputs.size() != 1) {
      return false;
    }

    // Check data type - we support float and float16
    ONNXTensorElementDataType dtype = GetTensorElementType(inputs[0]);
    if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      return false;
    }

    // All inputs and output must have same type
    for (const auto& input : inputs) {
      if (GetTensorElementType(input) != dtype) {
        return false;
      }
    }
    if (GetTensorElementType(outputs[0]) != dtype) {
      return false;
    }

    // All shapes must be static
    for (const auto& input : inputs) {
      auto shape = GetTensorShape(input);
      if (!shape.has_value()) {
        return false;
      }
    }
    auto output_shape = GetTensorShape(outputs[0]);
    if (!output_shape.has_value()) {
      return false;
    }

    return true;
  } catch (...) {
    return false;
  }
}

// Check if an op is supported by this EP
static bool IsSupportedOp(Ort::ConstNode node, bool matmul_supported) {
  std::string op_type = node.GetOperatorType();

  if (op_type == "Conv") {
    return IsSupportedConv(node);
  }

  if (matmul_supported) {
    if (op_type == "MatMul") {
      return IsSupportedMatMul(node);
    }

    if (op_type == "Gemm") {
      return IsSupportedGemm(node);
    }
  }

  // Reshape and Transpose - metadata/memory layout operations
  if (op_type == "Reshape") {
    return IsSupportedReshape(node);
  }

  if (op_type == "Transpose") {
    return IsSupportedTranspose(node);
  }

  // Element-wise operations
  if (op_type == "Mul") {
    return IsSupportedMul(node);
  }

  // Softmax
  if (op_type == "Softmax") {
    return IsSupportedSoftmax(node);
  }

  // Tile and Concat
  if (op_type == "Tile") {
    return IsSupportedTile(node);
  }

  if (op_type == "Concat") {
    return IsSupportedConcat(node);
  }

  // Add more operations here as we implement them
  return false;
}

}  // namespace

HipDNNEp::HipDNNEp(HipDNNEpFactory& factory, const Config& config, const OrtLogger& logger)
    : OrtEp{},
      ApiPtrs(static_cast<const ApiPtrs&>(factory)),
      factory_(factory),
      config_(config),
      logger_(logger) {
  // TODO: Do better version management.
  ort_version_supported = ORT_API_VERSION;

  // Initialize function pointers
  GetName = GetNameImpl;
  GetCapability = GetCapabilityImpl;
  Compile = CompileImpl;
  ReleaseNodeComputeInfos = ReleaseNodeComputeInfosImpl;
  CreateAllocator = CreateAllocatorImpl;
  CreateSyncStreamForDevice = CreateSyncStreamForDeviceImpl;

#if HIPDNN_EP_HAS_HIPDNN
  // Initialize hipDNN
  hipdnnStatus_t status = hipdnnCreate(&hipdnn_handle_);
  if (status != HIPDNN_STATUS_SUCCESS) {
    throw std::runtime_error("Failed to create hipDNN handle");
  }
#endif

#if HIPDNN_EP_HAS_HIPBLASLT
  // Initialize hipBLAS-LT for MatMul/Gemm operations (nullptr if unavailable)
  hipblaslt_handle_ = CreateHipBlasLtHandle();
#endif

  IGNORE_ORTSTATUS(ort_api.Logger_LogMessage(
      &logger_, ORT_LOGGING_LEVEL_INFO,
      (std::string("HipDNN EP created: ") + factory_.GetName(&factory_)).c_str(),
      EP_FILE, __LINE__, __FUNCTION__));
}

HipDNNEp::~HipDNNEp() {
  kernels_.clear();

#if HIPDNN_EP_HAS_HIPBLASLT
  DestroyHipBlasLtHandle(hipblaslt_handle_);
  hipblaslt_handle_ = nullptr;
#endif

#if HIPDNN_EP_HAS_HIPDNN
  if (hipdnn_handle_) {
    hipdnnDestroy(hipdnn_handle_);
    hipdnn_handle_ = nullptr;
  }
#endif
}

Kernel* HipDNNEp::GetKernel(const std::string& name) {
  auto it = kernels_.find(name);
  if (it == kernels_.end()) {
    return nullptr;
  }
  return it->second.get();
}

/*static*/
const char* ORT_API_CALL HipDNNEp::GetNameImpl(const OrtEp* this_ptr) noexcept {
  const auto* ep = static_cast<const HipDNNEp*>(this_ptr);
  return ep->factory_.GetName(&ep->factory_);
}

/*static*/
OrtStatus* ORT_API_CALL HipDNNEp::GetCapabilityImpl(
    OrtEp* this_ptr,
    const OrtGraph* ort_graph,
    OrtEpGraphSupportInfo* graph_support_info) noexcept {
  try {
    auto* ep = static_cast<HipDNNEp*>(this_ptr);

    Ort::ConstGraph graph{ort_graph};
    std::vector<Ort::ConstNode> nodes = graph.GetNodes();

    if (nodes.empty()) {
      return nullptr;
    }

    std::vector<Ort::ConstNode> supported_nodes;
    bool matmul_supported = (ep->hipblaslt_handle_ != nullptr);

    // Log all nodes for debugging
    LOG(ep->ort_api, ep->logger_, INFO,
        "HipDNN EP: Analyzing " << nodes.size() << " nodes, hipBLAS-LT=" << matmul_supported);

    for (const auto& node : nodes) {
      std::string op_type = node.GetOperatorType();
      bool is_supported = IsSupportedOp(node, matmul_supported);
      
      if (is_supported) {
        supported_nodes.push_back(node);
        LOG(ep->ort_api, ep->logger_, INFO,
            "HipDNN EP: CLAIMING node: " << op_type);
      }
    }

    if (supported_nodes.empty()) {
      LOG(ep->ort_api, ep->logger_, INFO,
          "HipDNN EP: No supported nodes found, falling back to CPU");
      return nullptr;
    }

    LOG(ep->ort_api, ep->logger_, INFO,
        "HipDNN EP: Found " << supported_nodes.size() << " supported nodes out of " << nodes.size());

    // For now, claim nodes individually (no fusion)
    // TODO: Add fusion support for Conv+Bias+Relu patterns
    for (const auto& node : supported_nodes) {
      OrtNodeFusionOptions node_fusion_options = {};
      node_fusion_options.ort_version_supported = ORT_API_VERSION;
      node_fusion_options.drop_constant_initializers = false;  // We need weights

      // ConstNode has implicit conversion to const OrtNode*
      const OrtNode* node_ptr = static_cast<const OrtNode*>(node);
      RETURN_IF_ERROR(ep->ep_api.EpGraphSupportInfo_AddNodesToFuse(
          graph_support_info,
          &node_ptr,
          1,
          &node_fusion_options));
    }

  } catch (const Ort::Exception& ex) {
    Ort::Status status(ex);
    return status.release();
  }

  return nullptr;
}

/*static*/
OrtStatus* ORT_API_CALL HipDNNEp::CompileImpl(
    OrtEp* this_ptr,
    const OrtGraph** ort_graphs,
    const OrtNode** fused_nodes,
    size_t count,
    OrtNodeComputeInfo** node_compute_infos,
    OrtNode** /*ep_context_nodes*/) noexcept {
  try {
    auto* ep = static_cast<HipDNNEp*>(this_ptr);

    for (size_t i = 0; i < count; ++i) {
      Ort::ConstGraph graph{ort_graphs[i]};
      Ort::ConstNode fused_node{fused_nodes[i]};

      std::vector<Ort::ConstNode> nodes = graph.GetNodes();
      if (nodes.empty()) {
        RETURN_ERROR(ep->ort_api, ORT_EP_FAIL, "Empty graph provided for compilation");
      }

      // Create kernel and build/compile the graph
      KernelConfig kernel_config;
#if HIPDNN_EP_HAS_HIPDNN
      kernel_config.setHipDNNHandle(ep->hipdnn_handle_);
#endif
#if HIPDNN_EP_HAS_HIPBLASLT
      kernel_config.setHipBlasLtHandle(ep->hipblaslt_handle_);
#endif
      if (ep->config_.use_torch_mlir) {
        kernel_config.setUseTorchMlir(ep->config_.dump_torch_mlir);
      }
      auto kernel = std::make_unique<Kernel>(ep->ort_api, ep->logger_, std::move(kernel_config));
      RETURN_IF_ERROR(kernel->BuildAndCompile(graph));

      std::string fused_node_name = fused_node.GetName();
      ep->kernels_.emplace(fused_node_name, std::move(kernel));

      // Create node compute info
      auto compute_info = std::make_unique<NodeComputeInfo>(*ep);
      node_compute_infos[i] = compute_info.release();
    }

  } catch (const Ort::Exception& ex) {
    Ort::Status status(ex);
    return status.release();
  }

  return nullptr;
}

/*static*/
void ORT_API_CALL HipDNNEp::ReleaseNodeComputeInfosImpl(
    OrtEp* /*this_ptr*/,
    OrtNodeComputeInfo** node_compute_infos,
    size_t num_node_compute_infos) noexcept {
  for (size_t i = 0; i < num_node_compute_infos; ++i) {
    delete static_cast<NodeComputeInfo*>(node_compute_infos[i]);
  }
}

/*static*/
OrtStatus* ORT_API_CALL HipDNNEp::CreateAllocatorImpl(
    OrtEp* this_ptr,
    const OrtMemoryInfo* memory_info,
    OrtAllocator** allocator) noexcept {
  auto* ep = static_cast<HipDNNEp*>(this_ptr);
  return ep->factory_.CreateAllocator(&ep->factory_, memory_info, nullptr, allocator);
}

/*static*/
OrtStatus* ORT_API_CALL HipDNNEp::CreateSyncStreamForDeviceImpl(
    OrtEp* /*this_ptr*/,
    const OrtMemoryDevice* /*memory_device*/,
    OrtSyncStreamImpl** stream) noexcept {
  // TODO: Implement stream support
  *stream = nullptr;
  return nullptr;
}

}  // namespace hipdnn_ep
