// Copyright (c) 2025, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "hipdnn_ep/blas_graph/blas_graph.h"
#if HIPDNN_EP_HAS_HIPBLASLT
#include "hipdnn_ep/elementwise_graph/elementwise_graph.h"
#include "hipdnn_ep/fused_attention_graph/fused_attention_graph.h"
#endif
#if HIPDNN_EP_HAS_HIPDNN
#include "hipdnn_ep/hipdnn_graph/hipdnn_graph.h"
#endif
#ifdef HIPDNN_EP_ENABLE_TORCH_MLIR
#include "hipdnn_ep/torch_mlir_graph/ir_builder.h"
#endif

#include <memory>
#include <vector>

namespace hipdnn_ep {

/// @brief Configuration for Kernel construction using builder pattern
struct KernelConfig {
#if HIPDNN_EP_HAS_HIPDNN
  // hipDNN
  hipdnnHandle_t getHipDNNHandle() const { return hipdnn_handle_; }
  KernelConfig& setHipDNNHandle(hipdnnHandle_t handle) {
    hipdnn_handle_ = handle;
    return *this;
  }
  bool useHipDNN() const { return hipdnn_handle_ != nullptr; }
#else
  void* getHipDNNHandle() const { return nullptr; }
  KernelConfig& setHipDNNHandle(void*) { return *this; }
  bool useHipDNN() const { return false; }
#endif

  // hipBLAS-LT
  hipblaslt_handle_t getHipBlasLtHandle() const { return hipblaslt_handle_; }
  KernelConfig& setHipBlasLtHandle(hipblaslt_handle_t handle) {
    hipblaslt_handle_ = handle;
    return *this;
  }
  bool useHipBlasLT() const { return hipblaslt_handle_ != nullptr; }

  // Torch-MLIR
  bool dumpTorchMlir() const { return dump_torch_mlir_; }
  KernelConfig& setUseTorchMlir(bool dump = false) {
    use_torch_mlir_ = true;
    dump_torch_mlir_ = dump;
    return *this;
  }
  bool useTorchMlir() const { return use_torch_mlir_; }

 private:
#if HIPDNN_EP_HAS_HIPDNN
  hipdnnHandle_t hipdnn_handle_{nullptr};
#endif
#if HIPDNN_EP_HAS_HIPBLASLT
  hipblaslt_handle_t hipblaslt_handle_{nullptr};
#endif
  bool dump_torch_mlir_{false};
  bool use_torch_mlir_{false};
};

/// @brief Generic kernel that builds and executes hipDNN graphs or hipBLAS-LT matmuls
struct Kernel {
  Kernel(const OrtApi& ort_api, const OrtLogger& logger, KernelConfig&& config);
  ~Kernel();

  /// @brief Build and compile graph from an ORT graph
  OrtStatus* BuildAndCompile(Ort::ConstGraph graph);

  /// @brief Execute the compiled graph
  OrtStatus* Execute(OrtKernelContext* kernel_ctx);

 private:
  const OrtApi& ort_api_;
  const OrtLogger& logger_;
  KernelConfig config_;

#if HIPDNN_EP_HAS_HIPDNN
  // hipDNN graph (nullptr when using blas_graph_)
  std::unique_ptr<HipDNNGraph> hipdnn_graph_;
#endif

#if HIPDNN_EP_HAS_HIPBLASLT
  // hipBLAS-LT support (nullptr if unavailable or not used)
  std::unique_ptr<BlasGraph> blas_graph_;
  
  // ElementwiseGraph for Reshape, Transpose, etc. (nullptr if not used)
  std::unique_ptr<ElementwiseGraph> elementwise_graph_;
  
  // FusedAttentionGraph for fused GQA operations (nullptr if not used)
  std::unique_ptr<FusedAttentionGraph> fused_attention_graph_;
#endif

#ifdef HIPDNN_EP_ENABLE_TORCH_MLIR
  // Torch-MLIR support
  std::unique_ptr<IRBuilder> ir_builder_;
#endif
};

}  // namespace hipdnn_ep
