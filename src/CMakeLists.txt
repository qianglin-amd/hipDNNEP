# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

# Include subdirectory CMakeLists for modular source/config management
# (must be after add_library since they use target_sources/target_link_libraries)
add_subdirectory(utils)
add_subdirectory(core)

if(HIPDNN_FOUND)
  add_subdirectory(hipdnn_graph)
endif()

if(hipblaslt_FOUND)
  add_subdirectory(blas_graph)
  add_subdirectory(elementwise_graph)  # Reshape, Transpose support
  add_subdirectory(fused_attention_graph)  # Fused GQA attention
endif()

if(HIPDNN_EP_ENABLE_TORCH_MLIR)
  add_subdirectory(torch_mlir_graph)
endif()
