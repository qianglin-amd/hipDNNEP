#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "hipdnn_ep/core/ort_api.h"

#ifndef HIPDNN_EP_LIB_PATH
#error "HIPDNN_EP_LIB_PATH must be defined"
#endif

static std::wstring ToWideString(const char* utf8_str) {
  std::wstring wstr;
  if (utf8_str == nullptr) {
    return wstr;
  }
  while (*utf8_str) {
    wstr.push_back(static_cast<wchar_t>(*utf8_str));
    ++utf8_str;
  }
  return wstr;
}

// Calculate L2 norm between two vectors
double CalculateL2Norm(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return -1.0;
  }
  
  double sum_sq_diff = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double diff = a[i] - b[i];
    sum_sq_diff += diff * diff;
  }
  
  return std::sqrt(sum_sq_diff);
}

// Calculate relative L2 norm (normalized by output magnitude)
double CalculateRelativeL2Norm(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return -1.0;
  }
  
  double sum_sq_diff = 0.0;
  double sum_sq_b = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double diff = a[i] - b[i];
    sum_sq_diff += diff * diff;
    sum_sq_b += b[i] * b[i];
  }
  
  if (sum_sq_b == 0.0) {
    return 0.0;
  }
  
  return std::sqrt(sum_sq_diff / sum_sq_b);
}

// Calculate max absolute difference
double CalculateMaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return -1.0;
  }
  
  double max_diff = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double diff = std::abs(a[i] - b[i]);
    max_diff = std::max(max_diff, diff);
  }
  
  return max_diff;
}

int main(int argc, char* argv[]) {
  try {
    const char* model_path = (argc > 1) ? argv[1] : "gqa_large.onnx";
    uint32_t random_seed = (argc > 2) ? std::atoi(argv[2]) : 42;

    std::cout << "\n";
    std::cout << "================================================================================\n";
    std::cout << "GQA Accuracy Test - GPU vs CPU Output Comparison\n";
    std::cout << "================================================================================\n\n";
    std::cout << "Model: " << model_path << "\n";
    std::cout << "Random seed: " << random_seed << "\n\n";

    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api) {
      std::cerr << "Failed to get ORT API\n";
      return 1;
    }

    Ort::InitApi(api);
    auto env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "AccuracyTest");
    Ort::GetApi().DisableTelemetryEvents(*env);

    // Register HipDNN EP for GPU test
    std::wstring lib_path_w = ToWideString(HIPDNN_EP_LIB_PATH);
    OrtStatus* status = Ort::GetApi().RegisterExecutionProviderLibrary(
        *env, "HipDNN", lib_path_w.c_str());
    if (status != nullptr) {
      std::string error_msg = Ort::GetApi().GetErrorMessage(status);
      Ort::GetApi().ReleaseStatus(status);
      std::cerr << "HipDNN EP registration failed: " << error_msg << "\n";
      return 1;
    }

    // Find HipDNN device
    std::vector<Ort::ConstEpDevice> devices = env->GetEpDevices();
    const OrtEpDevice* hipdnn_device = nullptr;
    for (const auto& device : devices) {
      if (std::string(device.EpName()) == "HipDNN") {
        hipdnn_device = static_cast<const OrtEpDevice*>(device);
        break;
      }
    }

    if (hipdnn_device == nullptr) {
      std::cerr << "HipDNN device not found!\n";
      return 1;
    }

    std::cout << "✓ HipDNN EP registered\n\n";

    // Create shared input data
    std::wstring model_path_w = ToWideString(model_path);
    Ort::SessionOptions temp_options;
    temp_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    Ort::Session temp_session(*env, model_path_w.c_str(), temp_options);

    auto input_type_info = temp_session.GetInputTypeInfo(0);
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
    auto input_shape = input_tensor_info.GetShape();

    size_t input_size = 1;
    for (auto dim : input_shape) {
      input_size *= dim;
    }

    std::cout << "Input shape: [";
    for (size_t i = 0; i < input_shape.size(); ++i) {
      std::cout << input_shape[i];
      if (i + 1 < input_shape.size()) std::cout << ", ";
    }
    std::cout << "]\n";
    std::cout << "Total input elements: " << input_size << "\n\n";

    // Generate deterministic random input
    std::vector<float> input_data(input_size);
    std::mt19937 rng(random_seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < input_size; ++i) {
      input_data[i] = dist(rng);
    }

    Ort::MemoryInfo memory_info = 
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, input_data.data(), input_size, 
        input_shape.data(), input_shape.size());

    // ========== GPU RUN ==========
    std::cout << "Running on GPU (HipDNN EP)...\n";
    
    Ort::SessionOptions gpu_options;
    gpu_options.SetIntraOpNumThreads(1);
    gpu_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    
    status = Ort::GetApi().SessionOptionsAppendExecutionProvider_V2(
        gpu_options, *env, &hipdnn_device, 1, nullptr, nullptr, 0);
    if (status != nullptr) {
      std::string error_msg = Ort::GetApi().GetErrorMessage(status);
      Ort::GetApi().ReleaseStatus(status);
      std::cerr << "Failed to add HipDNN EP to session: " << error_msg << "\n";
      return 1;
    }

    Ort::Session gpu_session(*env, model_path_w.c_str(), gpu_options);

    Ort::AllocatorWithDefaultOptions allocator;
    auto input_name_ptr = gpu_session.GetInputNameAllocated(0, allocator);
    auto output_name_ptr = gpu_session.GetOutputNameAllocated(0, allocator);
    const char* input_names[] = {input_name_ptr.get()};
    const char* output_names[] = {output_name_ptr.get()};

    auto gpu_start = std::chrono::high_resolution_clock::now();
    auto gpu_output_tensors = gpu_session.Run(
        Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    auto gpu_end = std::chrono::high_resolution_clock::now();
    
    double gpu_time_ms = 
        std::chrono::duration<double, std::milli>(gpu_end - gpu_start).count();

    // Get GPU output
    auto gpu_output_info = gpu_output_tensors[0].GetTensorTypeAndShapeInfo();
    size_t gpu_output_size = gpu_output_info.GetElementCount();
    const float* gpu_output_ptr = gpu_output_tensors[0].GetTensorData<float>();
    std::vector<float> gpu_output(gpu_output_ptr, gpu_output_ptr + gpu_output_size);

    std::cout << "  ✓ GPU execution time: " << std::fixed << std::setprecision(2) 
              << gpu_time_ms << " ms\n";
    std::cout << "  ✓ Output elements: " << gpu_output_size << "\n\n";

    // ========== CPU RUN ==========
    std::cout << "Running on CPU (default provider)...\n";
    
    Ort::SessionOptions cpu_options;
    cpu_options.SetIntraOpNumThreads(1);
    cpu_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    
    Ort::Session cpu_session(*env, model_path_w.c_str(), cpu_options);

    auto cpu_start = std::chrono::high_resolution_clock::now();
    auto cpu_output_tensors = cpu_session.Run(
        Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    
    double cpu_time_ms = 
        std::chrono::duration<double, std::milli>(cpu_end - cpu_start).count();

    // Get CPU output
    auto cpu_output_info = cpu_output_tensors[0].GetTensorTypeAndShapeInfo();
    size_t cpu_output_size = cpu_output_info.GetElementCount();
    const float* cpu_output_ptr = cpu_output_tensors[0].GetTensorData<float>();
    std::vector<float> cpu_output(cpu_output_ptr, cpu_output_ptr + cpu_output_size);

    std::cout << "  ✓ CPU execution time: " << std::fixed << std::setprecision(2) 
              << cpu_time_ms << " ms\n";
    std::cout << "  ✓ Output elements: " << cpu_output_size << "\n\n";

    // ========== ACCURACY COMPARISON ==========
    std::cout << "================================================================================\n";
    std::cout << "Accuracy Analysis\n";
    std::cout << "================================================================================\n\n";

    if (gpu_output_size != cpu_output_size) {
      std::cerr << "ERROR: Output sizes don't match!\n";
      std::cerr << "  GPU output size: " << gpu_output_size << "\n";
      std::cerr << "  CPU output size: " << cpu_output_size << "\n";
      return 1;
    }

    double l2_norm = CalculateL2Norm(gpu_output, cpu_output);
    double relative_l2_norm = CalculateRelativeL2Norm(gpu_output, cpu_output);
    double max_abs_diff = CalculateMaxAbsDiff(gpu_output, cpu_output);

    std::cout << "Error Metrics:\n";
    std::cout << "  L2 Norm (absolute):  " << std::scientific << std::setprecision(6) 
              << l2_norm << "\n";
    std::cout << "  L2 Norm (relative):  " << std::scientific << std::setprecision(6) 
              << relative_l2_norm << "\n";
    std::cout << "  Max Absolute Diff:   " << std::scientific << std::setprecision(6) 
              << max_abs_diff << "\n\n";

    // Performance comparison
    double speedup = cpu_time_ms / gpu_time_ms;
    std::cout << "Performance:\n";
    std::cout << "  GPU time:  " << std::fixed << std::setprecision(2) << gpu_time_ms << " ms\n";
    std::cout << "  CPU time:  " << std::fixed << std::setprecision(2) << cpu_time_ms << " ms\n";
    std::cout << "  Speedup:   " << std::fixed << std::setprecision(2) << speedup << "x\n\n";

    // Accuracy verdict
    std::cout << "Verdict:\n";
    const double ACCEPTABLE_RELATIVE_ERROR = 1e-5;  // 0.001% relative error
    const double ACCEPTABLE_MAX_DIFF = 1e-4;        // 0.0001 absolute difference
    
    bool passed = (relative_l2_norm < ACCEPTABLE_RELATIVE_ERROR) && 
                  (max_abs_diff < ACCEPTABLE_MAX_DIFF);

    if (passed) {
      std::cout << "  ✓ PASS - GPU and CPU outputs match within acceptable tolerance\n";
      std::cout << "    (relative L2 norm < " << std::scientific << ACCEPTABLE_RELATIVE_ERROR 
                << ", max diff < " << ACCEPTABLE_MAX_DIFF << ")\n";
    } else {
      std::cout << "  ✗ FAIL - GPU and CPU outputs differ beyond acceptable tolerance\n";
      if (relative_l2_norm >= ACCEPTABLE_RELATIVE_ERROR) {
        std::cout << "    Relative L2 norm: " << std::scientific << relative_l2_norm 
                  << " >= " << ACCEPTABLE_RELATIVE_ERROR << "\n";
      }
      if (max_abs_diff >= ACCEPTABLE_MAX_DIFF) {
        std::cout << "    Max absolute diff: " << std::scientific << max_abs_diff 
                  << " >= " << ACCEPTABLE_MAX_DIFF << "\n";
      }
    }

    std::cout << "\n";
    std::cout << "================================================================================\n";
    std::cout << "Test " << (passed ? "PASSED" : "FAILED") << "\n";
    std::cout << "================================================================================\n\n";

    return passed ? 0 : 1;

  } catch (const Ort::Exception& e) {
    std::cerr << "ONNXRuntime error: " << e.what() << "\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}

