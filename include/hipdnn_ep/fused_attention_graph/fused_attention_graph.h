// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include "hipdnn_ep/core/ort_api.h"
#include <hipblaslt/hipblaslt.h>
#include <vector>
#include <memory>

namespace hipdnn_ep {

class FusedAttentionGraph {
 public:
  explicit FusedAttentionGraph(const OrtApi& ort_api, hipblasLtHandle_t handle);
  ~FusedAttentionGraph();

  // Build the fused attention graph from ONNX nodes
  OrtStatus* Build(const std::vector<Ort::ConstValueInfo>& graph_inputs,
                   const std::vector<Ort::ConstValueInfo>& graph_outputs,
                   const std::vector<Ort::ConstNode>& nodes);

  // Execute the fused attention
  OrtStatus* Execute(OrtKernelContext* kernel_ctx);

 private:
  class FusedAttentionGraphImpl;
  std::unique_ptr<FusedAttentionGraphImpl> impl_;
};

}  // namespace hipdnn_ep

