#include <chrono>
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

int main(int argc, char* argv[]) {
  try {
    const char* model_path = (argc > 1) ? argv[1] : "gqa_large.onnx";
    double duration_seconds = (argc > 2) ? std::max(1.0, std::atof(argv[2])) : 30.0;
    bool cpu_only = (argc > 3) && (std::string(argv[3]) == "--cpu-only");

    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api) {
      std::cerr << "Failed to get ORT API (" << ORT_API_VERSION << ")" << std::endl;
      return 1;
    }

    Ort::InitApi(api);
    // Use INFO level to see EP node claiming logs
    auto env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_INFO, "RunGQATest");
    Ort::GetApi().DisableTelemetryEvents(*env);

    std::string ep_name = "CPU";
    const OrtEpDevice* hipdnn_device = nullptr;
    
    if (!cpu_only) {
      std::wstring lib_path_w = ToWideString(HIPDNN_EP_LIB_PATH);
      OrtStatus* status =
          Ort::GetApi().RegisterExecutionProviderLibrary(*env, "HipDNN", lib_path_w.c_str());
      if (status != nullptr) {
        std::string error_msg = Ort::GetApi().GetErrorMessage(status);
        Ort::GetApi().ReleaseStatus(status);
        std::cerr << "HipDNN EP registration failed: " << error_msg << std::endl;
        return 1;
      }
      
      // Find the HipDNN device
      std::vector<Ort::ConstEpDevice> devices = env->GetEpDevices();
      std::cout << "\nAvailable Execution Providers:" << std::endl;
      for (const auto& device : devices) {
        std::cout << "  - " << device.EpName() << std::endl;
        if (std::string(device.EpName()) == "HipDNN") {
          hipdnn_device = static_cast<const OrtEpDevice*>(device);
        }
      }
      
      if (hipdnn_device == nullptr) {
        std::cerr << "HipDNN device not found!" << std::endl;
        return 1;
      }
      
      ep_name = "HipDNN (GPU)";
      std::cout << "[GPU MODE] HipDNN EP registered and device found" << std::endl;
    } else {
      std::cout << "\n[CPU-ONLY MODE] Running without GPU acceleration" << std::endl;
    }

    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    
    // Add HipDNN EP to session if in GPU mode
    if (hipdnn_device != nullptr) {
      OrtStatus* status = Ort::GetApi().SessionOptionsAppendExecutionProvider_V2(
          session_options, *env, &hipdnn_device, 1, nullptr, nullptr, 0);
      if (status != nullptr) {
        std::string error_msg = Ort::GetApi().GetErrorMessage(status);
        Ort::GetApi().ReleaseStatus(status);
        std::cerr << "Failed to add HipDNN EP to session: " << error_msg << std::endl;
        return 1;
      }
      std::cout << "[GPU MODE] HipDNN EP added to session" << std::endl;
    }

    std::wstring model_path_w = ToWideString(model_path);
    Ort::Session session(*env, model_path_w.c_str(), session_options);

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
    std::mt19937 rng(static_cast<unsigned int>(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (size_t i = 0; i < input_size; ++i) {
      input_data[i] = dist(rng);
    }

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor =
        Ort::Value::CreateTensor<float>(memory_info, input_data.data(), input_size, input_shape.data(),
                                        input_shape.size());

    std::cout << "\nRunning GQA model: " << model_path << std::endl;
    std::cout << "Execution Provider: " << ep_name << std::endl;
    std::cout << "Test duration: " << duration_seconds << " seconds" << std::endl;
    std::cout << "Input shape: [";
    for (size_t i = 0; i < input_shape.size(); ++i) {
      std::cout << input_shape[i];
      if (i + 1 < input_shape.size()) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    double total_time_ms = 0.0;
    double min_latency_ms = std::numeric_limits<double>::infinity();
    double max_latency_ms = 0.0;
    size_t output_size = 0;
    int iterations = 0;

    auto test_start = std::chrono::high_resolution_clock::now();
    
    while (true) {
      auto iter_start = std::chrono::high_resolution_clock::now();

      auto output_tensors = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
                                        output_names, 1);

      auto iter_end = std::chrono::high_resolution_clock::now();
      double latency_ms =
          std::chrono::duration<double, std::milli>(iter_end - iter_start).count();

      total_time_ms += latency_ms;
      min_latency_ms = std::min(min_latency_ms, latency_ms);
      max_latency_ms = std::max(max_latency_ms, latency_ms);
      iterations++;

      if (iterations == 1 && !output_tensors.empty()) {
        auto output_info = output_tensors[0].GetTensorTypeAndShapeInfo();
        output_size = output_info.GetElementCount();
        std::cout << "Output size: " << output_size << " elements" << std::endl;
      }

      // Check if we've exceeded the duration
      auto current_time = std::chrono::high_resolution_clock::now();
      double elapsed_seconds = std::chrono::duration<double>(current_time - test_start).count();
      if (elapsed_seconds >= duration_seconds) {
        break;
      }
    }

    double avg_latency_ms = (iterations > 0) ? (total_time_ms / iterations) : 0.0;
    double throughput_fps = (total_time_ms > 0.0) ? (iterations * 1000.0 / total_time_ms) : 0.0;
    
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\nTest completed:" << std::endl;
    std::cout << "  Iterations: " << iterations << std::endl;
    std::cout << "  Total time: " << total_time_ms << " ms" << std::endl;
    std::cout << "  Avg latency: " << avg_latency_ms << " ms" << std::endl;
    std::cout << "  Min latency: " << min_latency_ms << " ms" << std::endl;
    std::cout << "  Max latency: " << max_latency_ms << " ms" << std::endl;
    std::cout << "  Throughput: " << throughput_fps << " inferences/sec" << std::endl;

    std::cout << "HipDNN GQA test run finished successfully." << std::endl;
    return 0;
  } catch (const Ort::Exception& e) {
    std::cerr << "ONNXRuntime error: " << e.what() << std::endl;
    return 1;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }
}

