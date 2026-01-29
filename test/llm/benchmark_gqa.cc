// Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
// Licensed under the MIT License.

#include <chrono>
#include <iostream>
#include <string>
#include <vector>
#include <thread>
#include <iomanip>
#include <algorithm>

#include "hipdnn_ep/core/ort_api.h"

#ifndef HIPDNN_EP_LIB_PATH
#define HIPDNN_EP_LIB_PATH "./libhipdnn_ep.so"
#endif

class GQABenchmark {
 public:
  GQABenchmark(const char* model_path) : model_path_(model_path) {
    // Initialize ORT API: prefer the version defined in the headers, but fall back to 17 if necessary.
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
    
    // Create environment with telemetry disabled
    env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "GQABenchmark");
    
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
      throw std::runtime_error("Failed to register HipDNN EP: " + error_msg);
    }

    // Create session with GPU EP
    Ort::SessionOptions session_options;
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    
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
    std::cout << "Input size: " << input_size_ << " elements" << std::endl;
  }

  void RunSingleInference() {
    // BREAKPOINT 5: Set breakpoint here - at start of inference
    std::cout << "[DEBUG] RunSingleInference: Creating memory info..." << std::endl;
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    
    std::cout << "[DEBUG] RunSingleInference: Creating input tensor..." << std::endl;
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_data_.data(), input_size_, input_shape_.data(), input_shape_.size());
    
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};
    
    std::cout << "[DEBUG] RunSingleInference: Running inference session..." << std::endl;
    auto output_tensors = session_->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
                                        output_names, 1);
    std::cout << "[DEBUG] RunSingleInference: Inference complete." << std::endl;
  }

  void RunWarmup(int num_iterations = 5) {
    std::cout << "\nWarming up (" << num_iterations << " iterations)..." << std::endl;
    for (int i = 0; i < num_iterations; ++i) {
      RunSingleInference();
    }
    std::cout << "Warmup complete." << std::endl;
  }

  struct BenchmarkResults {
    int total_iterations{0};
    double total_time_ms{0.0};
    double avg_latency_ms{0.0};
    double min_latency_ms{1e9};
    double max_latency_ms{0.0};
    double throughput_fps{0.0};
    std::vector<double> latencies;
  };

  BenchmarkResults RunBenchmark(double duration_seconds) {
    BenchmarkResults results;
    
    std::cout << "\nRunning benchmark for " << duration_seconds << " seconds..." << std::endl;
    std::cout << std::string(80, '-') << std::endl;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    auto current_time = start_time;
    auto last_print = start_time;
    
    // Limit latency storage to avoid memory issues
    const size_t MAX_LATENCIES = 100000;  // ~800KB for 100k doubles
    results.latencies.reserve(MAX_LATENCIES);
    
    while (true) {
      // Run one inference with error handling
      double latency_ms = 0.0;
      try {
        auto iter_start = std::chrono::high_resolution_clock::now();
        RunSingleInference();
        auto iter_end = std::chrono::high_resolution_clock::now();
        
        latency_ms = std::chrono::duration<double, std::milli>(iter_end - iter_start).count();
        
        // Only store latencies up to max limit for percentile calculation
        if (results.latencies.size() < MAX_LATENCIES) {
          results.latencies.push_back(latency_ms);
        }
        
        results.total_iterations++;
        results.min_latency_ms = std::min(results.min_latency_ms, latency_ms);
        results.max_latency_ms = std::max(results.max_latency_ms, latency_ms);
      } catch (const std::exception& e) {
        std::cerr << "\nInference failed: " << e.what() << std::endl;
        break;
      }
      
      current_time = std::chrono::high_resolution_clock::now();
      auto elapsed = std::chrono::duration<double>(current_time - start_time).count();
      
      // Print progress every 5 seconds to reduce output verbosity
      auto print_elapsed = std::chrono::duration<double>(current_time - last_print).count();
      if (print_elapsed >= 5.0) {
        double current_fps = results.total_iterations / elapsed;
        std::cout << std::fixed << std::setprecision(1)
                  << "[" << std::setw(5) << elapsed << "s] "
                  << "Iterations: " << std::setw(4) << results.total_iterations
                  << " | FPS: " << std::setw(6) << current_fps
                  << " | Last Latency: " << std::setw(6) << latency_ms << " ms"
                  << std::endl;
        last_print = current_time;
      }
      
      if (elapsed >= duration_seconds) {
        break;
      }
    }
    
    // Calculate statistics
    results.total_time_ms = std::chrono::duration<double, std::milli>(current_time - start_time).count();
    if (results.total_iterations > 0) {
      results.avg_latency_ms = results.total_time_ms / results.total_iterations;
      results.throughput_fps = results.total_iterations / (results.total_time_ms / 1000.0);
    }
    
    return results;
  }

  void PrintResults(const BenchmarkResults& results) {
    std::cout << std::string(80, '=') << std::endl;
    std::cout << "Benchmark Results" << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Total iterations:    " << results.total_iterations << std::endl;
    std::cout << "Total time:          " << results.total_time_ms / 1000.0 << " seconds" << std::endl;
    std::cout << "Average latency:     " << results.avg_latency_ms << " ms" << std::endl;
    std::cout << "Min latency:         " << results.min_latency_ms << " ms" << std::endl;
    std::cout << "Max latency:         " << results.max_latency_ms << " ms" << std::endl;
    std::cout << "Throughput:          " << results.throughput_fps << " inferences/sec" << std::endl;
    
    // Calculate percentiles only if we have enough data
    if (results.latencies.size() >= 10) {
      auto sorted_latencies = results.latencies;
      std::sort(sorted_latencies.begin(), sorted_latencies.end());
      
      size_t p50_idx = std::min(sorted_latencies.size() * 50 / 100, sorted_latencies.size() - 1);
      size_t p95_idx = std::min(sorted_latencies.size() * 95 / 100, sorted_latencies.size() - 1);
      size_t p99_idx = std::min(sorted_latencies.size() * 99 / 100, sorted_latencies.size() - 1);
      
      std::cout << "\nLatency Percentiles:" << std::endl;
      std::cout << "  P50 (median):      " << sorted_latencies[p50_idx] << " ms" << std::endl;
      std::cout << "  P95:               " << sorted_latencies[p95_idx] << " ms" << std::endl;
      std::cout << "  P99:               " << sorted_latencies[p99_idx] << " ms" << std::endl;
    } else {
      std::cout << "\nNot enough samples for percentile calculation." << std::endl;
    }
    std::cout << std::string(80, '=') << std::endl;
  }

 private:
  const char* model_path_;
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
    const char* model_path = (argc > 1) ? argv[1] : "llm/gqa_medium.onnx";
    double duration = (argc > 2) ? std::stod(argv[2]) : 30.0;
    
    std::cout << std::string(80, '=') << std::endl;
    std::cout << "GQA Attention Benchmark - GPU Performance Profiling" << std::endl;
    std::cout << std::string(80, '=') << std::endl;
    
    // BREAKPOINT 1: Set breakpoint here - before benchmark initialization
    std::cout << "[DEBUG] Creating GQABenchmark object..." << std::endl;
    GQABenchmark benchmark(model_path);
    
    // BREAKPOINT 2: Set breakpoint here - after initialization, before warmup
    std::cout << "[DEBUG] Benchmark initialized, starting warmup..." << std::endl;
    
    // Skip warmup for debugging (set to 1 iteration)
    benchmark.RunWarmup(1);
    
    // BREAKPOINT 3: Set breakpoint here - before main benchmark run
    std::cout << "[DEBUG] Warmup complete, starting benchmark run..." << std::endl;
    
    // Run benchmark
    auto results = benchmark.RunBenchmark(duration);
    
    // BREAKPOINT 4: Set breakpoint here - after benchmark, before results
    std::cout << "[DEBUG] Benchmark complete, printing results..." << std::endl;
    
    // Print results (enabled for debugging)
    benchmark.PrintResults(results);
    
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }
}



