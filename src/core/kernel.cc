// Copyright (c) 2025, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#include "hipdnn_ep/core/kernel.h"

#include <iostream>

// Convert Status to OrtStatus* at API boundaries.
#define HIPDNN_STATUS_TO_ORT(ort_api, expr)                           \
  [&]() -> OrtStatus* {                                               \
    ::hipdnn_ep::Status _s = (expr);                                  \
    if (_s.ok()) return nullptr;                                      \
    return (ort_api).CreateStatus(ORT_EP_FAIL, _s.message().c_str()); \
  }()

namespace hipdnn_ep {

//
// Kernel implementation
//

Kernel::Kernel(const OrtApi& ort_api, const OrtLogger& logger, KernelConfig&& config)
    : ort_api_(ort_api), logger_(logger), config_(std::move(config)) {}

Kernel::~Kernel() = default;

OrtStatus* Kernel::BuildAndCompile(Ort::ConstGraph graph) {
  // Extract graph input/output info
  std::vector<Ort::ConstValueInfo> graph_inputs = graph.GetInputs();
  std::vector<Ort::ConstValueInfo> graph_outputs = graph.GetOutputs();
  std::vector<Ort::ConstNode> nodes = graph.GetNodes();

#ifdef HIPDNN_EP_ENABLE_TORCH_MLIR
  // Use Torch-MLIR path if requested
  if (config_.useTorchMlir()) {
    if (config_.getHipDNNHandle() == nullptr) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "hipDNN handle is not set for Torch-MLIR path");
    }

    ir_builder_ = std::make_unique<IRBuilder>();
    if (!ir_builder_->BuildModule(graph_inputs, graph_outputs, nodes)) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Failed to build Torch-MLIR module");
    }

    // Run the offload pipeline and compile graphs
    if (!ir_builder_->RunOffloadPipeline(config_.getHipDNNHandle())) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Failed to run hipDNN offload pipeline");
    }

    // TODO: Lower and compile the MLIR module
    if (config_.dumpTorchMlir()) {
      // Print to stdout for lit testing
      std::cout << ir_builder_->PrintModule() << std::flush;
    } else {
      LOG(ort_api_, logger_, INFO, "Generated Torch-MLIR:\n"
                                       << ir_builder_->PrintModule());
    }
    return nullptr;
  }
#endif

#if HIPDNN_EP_HAS_HIPBLASLT
  // Check if this is an element-wise/simple operation
  if (nodes.size() == 1) {
    std::string op_type = nodes[0].GetOperatorType();
    if (op_type == "Reshape" || op_type == "Transpose" || 
        op_type == "Mul" || op_type == "Softmax" ||
        op_type == "Tile" || op_type == "Concat") {
      elementwise_graph_ = std::make_unique<ElementwiseGraph>(ort_api_);
      OrtStatus* status = elementwise_graph_->Build(graph_inputs, graph_outputs, nodes);
      if (status == nullptr) {
        return nullptr;  // Success
      }
      // ElementwiseGraph failed, fall back
      ort_api_.ReleaseStatus(status);
      elementwise_graph_.reset();
    }
  }

  // Try hipBLAS-LT for MatMul/Gemm
  if (config_.useHipBlasLT()) {
    blas_graph_ = std::make_unique<BlasGraph>(ort_api_, config_.getHipBlasLtHandle());
    OrtStatus* status = blas_graph_->Build(graph_inputs, graph_outputs, nodes);
    if (status == nullptr) {
      return nullptr;  // Success
    }
    // BlasGraph can't handle this graph, fall back to hipDNN
    ort_api_.ReleaseStatus(status);
    blas_graph_.reset();
  }
#endif

#if HIPDNN_EP_HAS_HIPDNN
  // Standard hipDNN graph path
  if (config_.useHipDNN()) {
    hipdnn_graph_ = std::make_unique<HipDNNGraph>(config_.getHipDNNHandle());
    Status build_status = hipdnn_graph_->Build(graph_inputs, graph_outputs, nodes);
    if (build_status.failed()) {
      return HIPDNN_STATUS_TO_ORT(ort_api_, build_status);
    }
    return HIPDNN_STATUS_TO_ORT(ort_api_, hipdnn_graph_->Compile());
  }
#endif

  RETURN_ERROR(ort_api_, ORT_EP_FAIL, "Unable to build and compile graph - no backend available");
}

OrtStatus* Kernel::Execute(OrtKernelContext* kernel_ctx) {
#if HIPDNN_EP_HAS_HIPBLASLT
  if (elementwise_graph_) {
    return elementwise_graph_->Execute(kernel_ctx);
  }
  if (blas_graph_) {
    return blas_graph_->Execute(kernel_ctx);
  }
#endif
#if HIPDNN_EP_HAS_HIPDNN
  if (hipdnn_graph_) {
    return HIPDNN_STATUS_TO_ORT(ort_api_, hipdnn_graph_->Execute(kernel_ctx));
  }
#endif
  RETURN_ERROR(ort_api_, ORT_EP_FAIL, "No compiled graph available for execution");
}

}  // namespace hipdnn_ep
