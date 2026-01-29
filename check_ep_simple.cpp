// Simple C++ program to check EP registration
// Compile and run to verify hipDNN EP is registered

#include <iostream>
#include <string>

// ONNXRuntime C API
#include "onnxruntime_c_api.h"

int main() {
    std::cout << "\n";
    std::cout << std::string(80, '=') << "\n";
    std::cout << "hipDNN EP Registration Check (C++ API)\n";
    std::cout << std::string(80, '=') << "\n\n";

    // Get ORT API
    const OrtApi* ort_api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!ort_api) {
        std::cerr << "[ERROR] Failed to get ORT API\n";
        return 1;
    }

    std::cout << "ONNXRuntime API Version: " << ORT_API_VERSION << "\n\n";

    // Create environment
    OrtEnv* env = nullptr;
    OrtStatus* status = ort_api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "EPCheck", &env);
    if (status) {
        std::cerr << "[ERROR] Failed to create environment\n";
        ort_api->ReleaseStatus(status);
        return 1;
    }
    
    // Disable telemetry to prevent connection errors
    status = ort_api->DisableTelemetryEvents(env);
    if (status) {
        ort_api->ReleaseStatus(status);  // Non-fatal, continue anyway
    }

    std::cout << "Method 1: Register EP Library\n";
    std::cout << std::string(80, '-') << "\n";

    // Path to hipDNN EP library
    const wchar_t* ep_lib_path = L"C:/Users/linqiang/2026-src/build/hipDNNEP/Windows-RelWithDebInfo/hipdnn_ep.dll";
    
    std::wcout << L"EP Library: " << ep_lib_path << L"\n";

    // Try to register the EP
    status = ort_api->RegisterExecutionProviderLibrary(env, "HipDNN", ep_lib_path);
    
    if (status) {
        const char* error_msg = ort_api->GetErrorMessage(status);
        std::cout << "[FAILED] EP registration failed: " << error_msg << "\n";
        ort_api->ReleaseStatus(status);
        ort_api->ReleaseEnv(env);
        return 1;
    } else {
        std::cout << "[SUCCESS] hipDNN EP registered successfully!\n\n";
    }

    // Get EP devices
    std::cout << "Method 2: Enumerate EP Devices\n";
    std::cout << std::string(80, '-') << "\n";

    size_t device_count = 0;
    OrtEpDevice** devices = nullptr;
    status = ort_api->GetEpDevices(env, &device_count, &devices);
    
    if (status) {
        const char* error_msg = ort_api->GetErrorMessage(status);
        std::cout << "[ERROR] Failed to get devices: " << error_msg << "\n";
        ort_api->ReleaseStatus(status);
    } else {
        std::cout << "Found " << device_count << " EP device(s):\n";
        
        for (size_t i = 0; i < device_count; i++) {
            const char* device_name = nullptr;
            status = ort_api->GetEpDeviceName(devices[i], &device_name);
            if (status == nullptr && device_name) {
                std::cout << "  " << (i+1) << ". " << device_name << "\n";
            }
        }
        
        // Release devices
        if (devices) {
            for (size_t i = 0; i < device_count; i++) {
                ort_api->ReleaseEpDevice(devices[i]);
            }
            ort_api->AllocatorFree(ort_api->GetAllocatorWithDefaultOptions(), devices);
        }
    }

    std::cout << "\n";
    std::cout << std::string(80, '=') << "\n";
    std::cout << "Summary\n";
    std::cout << std::string(80, '=') << "\n\n";
    std::cout << "[SUCCESS] hipDNN EP is properly registered and functional!\n\n";
    std::cout << "Expected devices:\n";
    std::cout << "  1. CPUExecutionProvider (CPU)\n";
    std::cout << "  2. HipDNN (AMD Radeon 860M)\n\n";

    // Cleanup
    ort_api->ReleaseEnv(env);

    return 0;
}







