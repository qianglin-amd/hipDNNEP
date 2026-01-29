# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

# ElementwiseGraph for handling Reshape, Transpose, etc.
target_sources(hipdnn_ep PRIVATE
  elementwise_graph.cc
  elementwise_kernels.hip
)

