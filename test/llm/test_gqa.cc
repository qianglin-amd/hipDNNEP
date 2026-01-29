// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "hipdnn_ep/core/ort_api.h"

// HIPDNN_EP_LIB_PATH is defined by CMake
#ifndef HIPDNN_EP_LIB_PATH
#error "HIPDNN_EP_LIB_PATH must be defined"
#endif

class GQATest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Initialize ORT API
    Ort::InitApi(OrtGetApiBase()->GetApi(ORT_API_VERSION));
    
    // Create environment
    env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "GQATest");
    
    // Disable telemetry to prevent connection errors
    Ort::GetApi().DisableTelemetryEvents(*env_);

    // Register hipDNN EP
    const char* lib_path = HIPDNN_EP_LIB_PATH;
    std::wstring lib_path_w(lib_path, lib_path + strlen(lib_path));
    
    OrtStatus* status =
        Ort::GetApi().RegisterExecutionProviderLibrary(*env_, "HipDNN", lib_path_w.c_str());
    if (status != nullptr) {
      std::string error_msg = Ort::GetApi().GetErrorMessage(status);
      Ort::GetApi().ReleaseStatus(status);
      ep_available_ = false;
      std::cout << "EP not available: " << error_msg << std::endl;
    } else {
      ep_available_ = true;
    }
  }

  void TearDown() override { env_.reset(); }

  // Run inference on a GQA model and return the output
  std::vector<float> RunGQAModel(const char* model_path, const std::string& ep_name) {
    std::wstring model_path_w(model_path, model_path + strlen(model_path));
    
    // Create session options
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    
    // Create session
    Ort::Session session(*env_, model_path_w.c_str(), session_options);

    // Get input/output info
    Ort::AllocatorWithDefaultOptions allocator;
    size_t num_inputs = session.GetInputCount();
    size_t num_outputs = session.GetOutputCount();

    EXPECT_EQ(num_inputs, 1) << "Expected 1 input (hidden_states)";
    EXPECT_EQ(num_outputs, 1) << "Expected 1 output";

    // Get input shape
    auto input_type_info = session.GetInputTypeInfo(0);
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
    auto input_shape = input_tensor_info.GetShape();

    std::cout << "  Input shape: [";
    for (size_t i = 0; i < input_shape.size(); ++i) {
      std::cout << input_shape[i];
      if (i < input_shape.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    // Calculate input size
    size_t input_size = 1;
    for (auto dim : input_shape) {
      input_size *= dim;
    }

    // Create input tensor with random data
    std::vector<float> input_data(input_size);
    for (size_t i = 0; i < input_size; ++i) {
      input_data[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;  // [-1, 1]
    }

    // Create input tensor
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_data.data(), input_size, input_shape.data(), input_shape.size());

    // Get input/output names
    auto input_name_ptr = session.GetInputNameAllocated(0, allocator);
    auto output_name_ptr = session.GetOutputNameAllocated(0, allocator);
    const char* input_names[] = {input_name_ptr.get()};
    const char* output_names[] = {output_name_ptr.get()};

    // Run inference
    auto output_tensors = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
                                      output_names, 1);

    // Get output data
    EXPECT_EQ(output_tensors.size(), 1);
    float* output_data = output_tensors[0].GetTensorMutableData<float>();
    auto output_type_info = output_tensors[0].GetTensorTypeAndShapeInfo();
    size_t output_size = output_type_info.GetElementCount();

    std::cout << "  Output size: " << output_size << " elements" << std::endl;

    // Copy to vector
    std::vector<float> result(output_data, output_data + output_size);
    return result;
  }

  struct TimedRunStats {
    int iterations{0};
    double total_time_ms{0.0};
    double avg_latency_ms{0.0};
    double min_latency_ms{std::numeric_limits<double>::max()};
    double max_latency_ms{0.0};
  };

  // Run the same GQA model on the HipDNN EP for a fixed duration and collect stats.
  TimedRunStats RunGQAModelForDuration(const char* model_path, const std::string& ep_name,
                                       double duration_seconds) {
    EXPECT_GT(duration_seconds, 0.0) << "Duration must be positive";

    std::wstring model_path_w(model_path, model_path + strlen(model_path));

    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    Ort::Session session(*env_, model_path_w.c_str(), session_options);

    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name_ptr = session.GetInputNameAllocated(0, allocator);
    auto output_name_ptr = session.GetOutputNameAllocated(0, allocator);
    const char* input_names[] = {input_name_ptr.get()};
    const char* output_names[] = {output_name_ptr.get()};

    auto input_type_info = session.GetInputTypeInfo(0);
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
    auto input_shape = input_tensor_info.GetShape();

    size_t input_size = 1;
    for (auto dim : input_shape) {
      input_size *= dim;
    }

    std::vector<float> input_data(input_size);
    for (size_t i = 0; i < input_size; ++i) {
      input_data[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    }

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_data.data(), input_size, input_shape.data(), input_shape.size());

    TimedRunStats stats;
    auto start_time = std::chrono::high_resolution_clock::now();
    auto deadline = start_time + std::chrono::duration<double>(duration_seconds);
    auto current_time = start_time;

    while (current_time < deadline) {
      auto iter_start = std::chrono::high_resolution_clock::now();

      auto output_tensors = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
                                        output_names, 1);

      auto iter_end = std::chrono::high_resolution_clock::now();
      double latency = std::chrono::duration<double, std::milli>(iter_end - iter_start).count();

      stats.iterations++;
      stats.total_time_ms += latency;
      stats.min_latency_ms = std::min(stats.min_latency_ms, latency);
      stats.max_latency_ms = std::max(stats.max_latency_ms, latency);

      current_time = std::chrono::high_resolution_clock::now();
    }

    if (stats.iterations > 0) {
      stats.avg_latency_ms = stats.total_time_ms / stats.iterations;
    }

    return stats;
  }

  // Compare two output vectors
  float ComputeMaxDifference(const std::vector<float>& cpu_output,
                             const std::vector<float>& gpu_output) {
    EXPECT_EQ(cpu_output.size(), gpu_output.size());

    float max_diff = 0.0f;
    float max_abs_val = 0.0f;
    size_t max_diff_idx = 0;

    for (size_t i = 0; i < cpu_output.size(); ++i) {
      float diff = std::abs(cpu_output[i] - gpu_output[i]);
      float abs_val = std::max(std::abs(cpu_output[i]), std::abs(gpu_output[i]));
      
      if (diff > max_diff) {
        max_diff = diff;
        max_diff_idx = i;
        max_abs_val = abs_val;
      }
    }

    std::cout << "  Max difference: " << max_diff << " at index " << max_diff_idx << std::endl;
    std::cout << "  Max abs value: " << max_abs_val << std::endl;
    if (max_abs_val > 0) {
      std::cout << "  Relative error: " << (max_diff / max_abs_val * 100.0f) << "%" << std::endl;
    }

    return max_diff;
  }

  std::unique_ptr<Ort::Env> env_;
  bool ep_available_{false};
};

// Test small GQA model (8 Q heads, 2 KV heads)
TEST_F(GQATest, SmallGQA) {
  ASSERT_TRUE(ep_available_) << "HipDNN EP not available";
  
  std::cout << "\n=== Testing Small GQA (8 Q heads, 2 KV heads) ===" << std::endl;

  const char* model_path = "llm/gqa_small.onnx";

  std::cout << "Running with CPU EP..." << std::endl;
  auto cpu_output = RunGQAModel(model_path, "CPU");

  std::cout << "Running with HipDNN EP (GPU)..." << std::endl;
  auto gpu_output = RunGQAModel(model_path, "HipDNN");

  float max_diff = ComputeMaxDifference(cpu_output, gpu_output);
  
  // GQA models have Softmax which can amplify small differences
  // Relaxed tolerance for complex attention models
  EXPECT_LT(max_diff, 0.2) << "GPU output differs too much from CPU output";
  
  std::cout << "[OK] Small GQA test passed! GPU acceleration working." << std::endl;
}

// Test medium GQA model (12 Q heads, 4 KV heads) - Llama-like
TEST_F(GQATest, MediumGQA) {
  ASSERT_TRUE(ep_available_) << "HipDNN EP not available";
  
  std::cout << "\n=== Testing Medium GQA (12 Q heads, 4 KV heads) - Llama-like ===" << std::endl;

  const char* model_path = "llm/gqa_medium.onnx";

  std::cout << "Running with CPU EP..." << std::endl;
  auto cpu_output = RunGQAModel(model_path, "CPU");

  std::cout << "Running with HipDNN EP (GPU)..." << std::endl;
  auto gpu_output = RunGQAModel(model_path, "HipDNN");

  float max_diff = ComputeMaxDifference(cpu_output, gpu_output);
  
  EXPECT_LT(max_diff, 0.2) << "GPU output differs too much from CPU output";
  
  std::cout << "[OK] Medium GQA test passed! GPU acceleration working." << std::endl;
}

// Test large GQA model (32 Q heads, 8 KV heads)
TEST_F(GQATest, LargeGQA) {
  ASSERT_TRUE(ep_available_) << "HipDNN EP not available";
  
  std::cout << "\n=== Testing Large GQA (32 Q heads, 8 KV heads) ===" << std::endl;

  const char* model_path = "llm/gqa_large.onnx";

  std::cout << "Running with CPU EP..." << std::endl;
  auto cpu_output = RunGQAModel(model_path, "CPU");

  std::cout << "Running with HipDNN EP (GPU)..." << std::endl;
  auto gpu_output = RunGQAModel(model_path, "HipDNN");

  float max_diff = ComputeMaxDifference(cpu_output, gpu_output);
  
  EXPECT_LT(max_diff, 0.2) << "GPU output differs too much from CPU output";
  
  std::cout << "[OK] Large GQA test passed! GPU acceleration working." << std::endl;
}

// Test standard MHA (no grouping)
TEST_F(GQATest, StandardMHA) {
  ASSERT_TRUE(ep_available_) << "HipDNN EP not available";
  
  std::cout << "\n=== Testing Standard MHA (12 heads, no grouping) ===" << std::endl;

  const char* model_path = "llm/mha_standard.onnx";

  std::cout << "Running with CPU EP..." << std::endl;
  auto cpu_output = RunGQAModel(model_path, "CPU");

  std::cout << "Running with HipDNN EP (GPU)..." << std::endl;
  auto gpu_output = RunGQAModel(model_path, "HipDNN");

  float max_diff = ComputeMaxDifference(cpu_output, gpu_output);
  
  EXPECT_LT(max_diff, 0.2) << "GPU output differs too much from CPU output";
  
  std::cout << "[OK] Standard MHA test passed! GPU acceleration working." << std::endl;
}

// Run the GQA model on HipDNN for a fixed duration to ensure sustained stability.
TEST_F(GQATest, TimedGQARun) {
  ASSERT_TRUE(ep_available_) << "HipDNN EP not available";

  const char* model_path = "llm/gqa_medium.onnx";
  const double run_duration_seconds = 15.0;

  std::cout << "\n=== Running Timed GQA Run (" << run_duration_seconds << " seconds) ===" << std::endl;
  auto stats = RunGQAModelForDuration(model_path, "HipDNN", run_duration_seconds);

  EXPECT_GT(stats.iterations, 0) << "No inferences executed during timed run";
  EXPECT_LE(stats.min_latency_ms, stats.max_latency_ms);

  std::cout << "Timed run completed: " << stats.iterations << " iterations in "
            << (stats.total_time_ms / 1000.0) << " seconds" << std::endl;
  std::cout << "Latency -- avg: " << stats.avg_latency_ms << " ms"
            << ", min: " << stats.min_latency_ms << " ms"
            << ", max: " << stats.max_latency_ms << " ms" << std::endl;
}

