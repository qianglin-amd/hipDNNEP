# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

target_sources(hipdnn_ep PRIVATE
  fused_attention_graph.cc
  fused_attention_kernels.hip
)

target_include_directories(hipdnn_ep PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
)

# Mark the HIP file explicitly
set_source_files_properties(fused_attention_kernels.hip PROPERTIES LANGUAGE HIP)

