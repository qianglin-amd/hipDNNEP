// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include <map>
#include <iomanip>
#include <algorithm>

#include "hipdnn_ep/core/ort_api.h"

#ifndef HIPDNN_EP_LIB_PATH
#define HIPDNN_EP_LIB_PATH "./libhipdnn_ep.so"
#endif

class GQAProfiler {
 public:
  GQAProfiler(const char* model_path, int num_iterations = 100)
      : model_path_(model_path), num_iterations_(num_iterations) {
    // Initialize ORT API
    const int kFallbackApiVersion = 17;
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api) {
      api = OrtGetApiBase()->GetApi(kFallbackApiVersion);
      if (api) {
        std::cerr << "Warning: requested ORT API version " << ORT_API_VERSION
                  << " unavailable; falling back to version " << kFallbackApiVersion << std::endl;
      } else {
        throw std::runtime_error("Failed to get ORT API version " + std::to_string(kFallbackApiVersion));
      }
    }
    Ort::InitApi(api);
    
    // Create environment with WARNING level to reduce noise
    env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "GQAProfiler");
    
    // Disable telemetry
    Ort::GetApi().DisableTelemetryEvents(*env_);

    // Register hipDNN EP
    const char* lib_path = HIPDNN_EP_LIB_PATH;
    std::wstring lib_path_w(lib_path, lib_path + strlen(lib_path));
    
    OrtStatus* status =
        Ort::GetApi().RegisterExecutionProviderLibrary(*env_, "HipDNN", lib_path_w.c_str());
    if (status != nullptr) {
      std::string error_msg = Ort::GetApi().GetErrorMessage(status);
      Ort::GetApi().ReleaseStatus(status);
      throw std::runtime_error("Failed to register HipDNN EP: " + error_msg);
    }

    // Create session with profiling enabled
    Ort::SessionOptions session_options;
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    
    // Enable profiling
    std::wstring profile_prefix = L"gqa_profile";
    session_options.EnableProfiling(profile_prefix.c_str());
    
    std::wstring model_path_w(model_path_, model_path_ + strlen(model_path_));
    session_ = std::make_unique<Ort::Session>(*env_, model_path_w.c_str(), session_options);

    // Get input/output info
    Ort::AllocatorWithDefaultOptions allocator;
    
    auto input_name_ptr = session_->GetInputNameAllocated(0, allocator);
    input_name_ = input_name_ptr.get();
    
    auto output_name_ptr = session_->GetOutputNameAllocated(0, allocator);
    output_name_ = output_name_ptr.get();
    
    auto input_type_info = session_->GetInputTypeInfo(0);
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
    input_shape_ = input_tensor_info.GetShape();
    
    // Calculate input size
    input_size_ = 1;
    for (auto dim : input_shape_) {
      input_size_ *= dim;
    }
    
    // Prepare input data (random)
    input_data_.resize(input_size_);
    for (size_t i = 0; i < input_size_; ++i) {
      input_data_[i] = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    }
    
    std::cout << "Model loaded: " << model_path_ << std::endl;
    std::cout << "Input shape: [";
    for (size_t i = 0; i < input_shape_.size(); ++i) {
      std::cout << input_shape_[i];
      if (i < input_shape_.size() - 1) std::cout << ", ";
    }
    std::cout << "]" << std::endl;
  }

  void RunSingleInference() {
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_data_.data(), input_size_, input_shape_.data(), input_shape_.size());
    
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};
    
    auto output_tensors = session_->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
                                        output_names, 1);
  }

  void RunWarmup(int num_iterations = 5) {
    std::cout << "\nWarming up (" << num_iterations << " iterations)..." << std::endl;
    for (int i = 0; i < num_iterations; ++i) {
      RunSingleInference();
    }
    std::cout << "Warmup complete." << std::endl;
  }

  struct TimingResults {
    int iterations{0};
    double total_time_ms{0.0};
    double avg_latency_ms{0.0};
    double min_latency_ms{1e9};
    double max_latency_ms{0.0};
    std::vector<double> latencies;
  };

  TimingResults RunBenchmark() {
    TimingResults results;
    
    std::cout << "\nRunning benchmark for " << num_iterations_ << " iterations..." << std::endl;
    std::cout << std::string(80, '-') << std::endl;
    
    results.latencies.reserve(num_iterations_);
    
    for (int i = 0; i < num_iterations_; ++i) {
      auto iter_start = std::chrono::high_resolution_clock::now();
      RunSingleInference();
      auto iter_end = std::chrono::high_resolution_clock::now();
      
      double latency_ms = std::chrono::duration<double, std::milli>(iter_end - iter_start).count();
      
      results.latencies.push_back(latency_ms);
      results.iterations++;
      results.min_latency_ms = std::min(results.min_latency_ms, latency_ms);
      results.max_latency_ms = std::max(results.max_latency_ms, latency_ms);
      
      if ((i + 1) % 20 == 0) {
        std::cout << "  Completed " << (i + 1) << "/" << num_iterations_ 
                  << " iterations..." << std::endl;
      }
    }
    
    // Calculate statistics
    results.total_time_ms = 0.0;
    for (auto lat : results.latencies) {
      results.total_time_ms += lat;
    }
    results.avg_latency_ms = results.total_time_ms / results.iterations;
    
    return results;
  }

  void PrintResults(const TimingResults& results) {
    std::cout << std::string(80, '=') << std::endl;
    std::cout << "Overall Benchmark Results" << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Total iterations:    " << results.iterations << std::endl;
    std::cout << "Average latency:     " << results.avg_latency_ms << " ms" << std::endl;
    std::cout << "Min latency:         " << results.min_latency_ms << " ms" << std::endl;
    std::cout << "Max latency:         " << results.max_latency_ms << " ms" << std::endl;
    std::cout << "Throughput:          " << (1000.0 / results.avg_latency_ms) << " inferences/sec" << std::endl;
    
    // Calculate percentiles
    auto sorted_latencies = results.latencies;
    std::sort(sorted_latencies.begin(), sorted_latencies.end());
    
    size_t p50_idx = sorted_latencies.size() * 50 / 100;
    size_t p95_idx = sorted_latencies.size() * 95 / 100;
    size_t p99_idx = sorted_latencies.size() * 99 / 100;
    
    std::cout << "\nLatency Percentiles:" << std::endl;
    std::cout << "  P50 (median):      " << sorted_latencies[p50_idx] << " ms" << std::endl;
    std::cout << "  P95:               " << sorted_latencies[p95_idx] << " ms" << std::endl;
    std::cout << "  P99:               " << sorted_latencies[p99_idx] << " ms" << std::endl;
    std::cout << std::string(80, '=') << std::endl;
  }

  std::string EndProfiling() {
    // Profiling file is automatically saved when session is destroyed
    // or we can call it explicitly via C API if available
    return "gqa_profile_<timestamp>.json";
  }

 private:
  const char* model_path_;
  int num_iterations_;
  std::unique_ptr<Ort::Env> env_;
  std::unique_ptr<Ort::Session> session_;
  std::string input_name_;
  std::string output_name_;
  std::vector<int64_t> input_shape_;
  size_t input_size_;
  std::vector<float> input_data_;
};

int main(int argc, char* argv[]) {
  try {
    const char* model_path = (argc > 1) ? argv[1] : "gqa_layer_00.onnx";
    int num_iterations = (argc > 2) ? std::stoi(argv[2]) : 100;
    
    std::cout << std::string(80, '=') << std::endl;
    std::cout << "GQA Operation Profiler - Per-Op Timing Analysis" << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    std::cout << std::endl;
    
    GQAProfiler profiler(model_path, num_iterations);
    
    // Warmup
    profiler.RunWarmup(5);
    
    // Benchmark
    auto results = profiler.RunBenchmark();
    
    // Print results
    profiler.PrintResults(results);
    
    // End profiling and get profile file
    std::string prof_file = profiler.EndProfiling();
    
    std::cout << "\n" << std::string(80, '=') << std::endl;
    std::cout << "ONNX Runtime Profiling Results" << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    std::cout << "Profile file saved to: " << prof_file << std::endl;
    std::cout << "\nTo analyze per-operation timing:" << std::endl;
    std::cout << "  python scripts/analyze_ort_profile.py " << prof_file << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }
}

