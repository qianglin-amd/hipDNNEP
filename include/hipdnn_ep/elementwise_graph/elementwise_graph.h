// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <memory>
#include <vector>

#include "hipdnn_ep/core/ort_api.h"

namespace hipdnn_ep {

// Forward declaration
struct ElementwiseGraphImpl;

// ElementwiseGraph handles simple element-wise and memory layout operations
// like Reshape, Transpose, Mul, etc. on GPU
class ElementwiseGraph {
 public:
  ElementwiseGraph(const OrtApi& ort_api);
  ~ElementwiseGraph();

  // Build the graph from ONNX nodes
  OrtStatus* Build(const std::vector<Ort::ConstValueInfo>& graph_inputs,
                   const std::vector<Ort::ConstValueInfo>& graph_outputs,
                   const std::vector<Ort::ConstNode>& nodes);

  // Execute the graph
  OrtStatus* Execute(OrtKernelContext* kernel_ctx);

 private:
  std::unique_ptr<ElementwiseGraphImpl> impl_;
};

}  // namespace hipdnn_ep

