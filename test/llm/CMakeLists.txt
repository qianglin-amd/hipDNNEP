# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

# Generate GQA test models
find_package(Python3 COMPONENTS Interpreter REQUIRED)

set(GQA_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}")
set(GQA_MODELS
  ${GQA_MODEL_DIR}/gqa_small.onnx
  ${GQA_MODEL_DIR}/gqa_medium.onnx
  ${GQA_MODEL_DIR}/gqa_large.onnx
  ${GQA_MODEL_DIR}/mha_standard.onnx
)

add_custom_command(
  OUTPUT ${GQA_MODELS}
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/gen_gqa_model.py
    --output-dir ${GQA_MODEL_DIR}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gen_gqa_model.py
  COMMENT "Generating GQA test models..."
  VERBATIM
)

add_custom_target(generate_gqa_models
  DEPENDS ${GQA_MODELS}
)

# Add to main test target
target_sources(hipdnn_ep_tests PRIVATE test_gqa.cc)
add_dependencies(hipdnn_ep_tests generate_gqa_models)

# Benchmark executable
add_executable(gqa_benchmark benchmark_gqa.cc)

target_include_directories(gqa_benchmark PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(gqa_benchmark PRIVATE
  ${ONNXRUNTIME_LIB}
  hip::host
)

target_compile_definitions(gqa_benchmark PRIVATE
  HIPDNN_EP_LIB_PATH="$<TARGET_FILE:hipdnn_ep>"
  ORT_API_MANUAL_INIT
)

add_dependencies(gqa_benchmark generate_gqa_models)

add_executable(gqa_test_run run_gqa_test.cc)

target_include_directories(gqa_test_run PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(gqa_test_run PRIVATE
  ${ONNXRUNTIME_LIB}
  hip::host
)

target_compile_definitions(gqa_test_run PRIVATE
  HIPDNN_EP_LIB_PATH="$<TARGET_FILE:hipdnn_ep>"
  ORT_API_MANUAL_INIT
)

add_dependencies(gqa_test_run generate_gqa_models)

# Accuracy test executable
add_executable(gqa_accuracy accuracy_gqa.cc)

target_include_directories(gqa_accuracy PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(gqa_accuracy PRIVATE
  ${ONNXRUNTIME_LIB}
  hip::host
)

target_compile_definitions(gqa_accuracy PRIVATE
  HIPDNN_EP_LIB_PATH="$<TARGET_FILE:hipdnn_ep>"
  ORT_API_MANUAL_INIT
)

add_dependencies(gqa_accuracy generate_gqa_models)

# Profiling executable
add_executable(gqa_profile profile_gqa_ops.cc)

target_include_directories(gqa_profile PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(gqa_profile PRIVATE
  ${ONNXRUNTIME_LIB}
  hip::host
)

target_compile_definitions(gqa_profile PRIVATE
  HIPDNN_EP_LIB_PATH="$<TARGET_FILE:hipdnn_ep>"
  ORT_API_MANUAL_INIT
)

add_dependencies(gqa_profile generate_gqa_models)

# Fused attention test executable
add_executable(test_fused_attention 
  test_fused_attention.cc
  ${CMAKE_SOURCE_DIR}/src/fused_attention_graph/fused_attention_kernels.hip
)

target_include_directories(test_fused_attention PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/src/fused_attention_graph
)

target_link_libraries(test_fused_attention PRIVATE
  hip::host
)

target_compile_definitions(test_fused_attention PRIVATE
  ORT_API_MANUAL_INIT
)

# Mark HIP file
set_source_files_properties(${CMAKE_SOURCE_DIR}/src/fused_attention_graph/fused_attention_kernels.hip 
  PROPERTIES LANGUAGE HIP)

# Fused attention 30-second benchmark
add_executable(benchmark_fused_30s
  benchmark_fused_30s.cc
  ${CMAKE_SOURCE_DIR}/src/fused_attention_graph/fused_attention_kernels.hip
)

target_include_directories(benchmark_fused_30s PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_SOURCE_DIR}/src/fused_attention_graph
)

target_link_libraries(benchmark_fused_30s PRIVATE
  hip::host
)

target_compile_definitions(benchmark_fused_30s PRIVATE
  ORT_API_MANUAL_INIT
)

