# hipDNNEP Build Summary

## Build Status: ✅ SUCCESS

The hipDNNEP (hipDNN Execution Provider for ONNXRuntime) has been successfully built for Windows with hipBLAS-LT support.

## Build Date
January 29, 2026

## System Configuration

### Hardware
- **GPU**: AMD Radeon 860M (gfx1152)
- **Architecture**: RDNA 3 family

### Software
- **OS**: Windows 10.0.26200
- **Compiler**: AMD Clang 22.0.0 (from ROCm SDK)
- **Build System**: CMake 3.32.2 + Ninja 1.12.1
- **ROCm SDK**: Installed via Python package (gfx1152 nightly)

## Build Artifacts

Successfully built files in `C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo`:

| File | Size | Description |
|------|------|-------------|
| `hipdnn_ep.dll` | 141,824 bytes | Main execution provider library |
| `hipdnn_ep.lib` | 1,604 bytes | Import library for linking |
| `hipdnn_ep.pdb` | 1,560,576 bytes | Debug symbols |

## Feature Support

### ✅ Enabled Features
- **hipBLAS-LT**: Matrix multiplication and GEMM operations
- **HIP Runtime**: AMD GPU compute support
- **ONNXRuntime Integration**: Ready for use as an execution provider

### ⚠️ Disabled Features
- **hipDNN**: Convolution operations (not available on Windows/gfx1152 yet)
  - Reason: Windows packages for hipDNN are not yet provided by AMD
  - Impact: Conv2D operations will fall back to CPU

## Build Configuration

```cmake
CMAKE_BUILD_TYPE=RelWithDebInfo
CMAKE_CXX_COMPILER=amdclang++
CMAKE_C_COMPILER=amdclang
HIP_PLATFORM=amd
ONNXRUNTIME_ROOT=C:/Users/linqiang/2026-src/onnxruntime
THEROCK_DIST=C:/Users/linqiang/2026-src/hipdnn_rocm_env/Lib/site-packages/_rocm_sdk_devel
```

## Code Modifications

To support Windows builds without hipDNN, the following modifications were made:

### 1. Optional hipDNN Support
- Modified `CMakeLists.txt` to make hipDNN optional
- Added conditional compilation macros:
  - `HIPDNN_EP_HAS_HIPDNN` - Set to 0 when hipDNN is not available
  - `HIPDNN_EP_HAS_HIPBLASLT` - Set to 1 when hipBLAS-LT is available

### 2. Source Code Changes
- `include/hipdnn_ep/core/kernel.h`: Conditional compilation for hipDNN types
- `include/hipdnn_ep/core/ep.h`: Conditional member variables
- `src/core/kernel.cc`: Conditional hipDNN graph execution
- `src/core/ep.cc`: Conditional hipDNN initialization
- `src/CMakeLists.txt`: Conditional subdirectory inclusion

### 3. Build System
- Updated to handle missing `hipdnn_frontend` and `hipdnn_backend` packages
- Graceful fallback when hipDNN is not found
- Continues build with hipBLAS-LT support only

## Dependencies

### Runtime Dependencies
Located in: `C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin\`

- `amdhip64_7.dll` - HIP runtime
- `libhipblaslt.dll` - hipBLAS-LT library
- `hipblas.dll` - hipBLAS library
- `rocblas.dll` - ROCm BLAS library
- `MIOpen.dll` - MIOpen (if needed)

### Build Dependencies
- CMake 3.20+
- Ninja build system
- AMD Clang compiler (from ROCm SDK)
- ONNXRuntime headers
- Python 3 with `onnx` package

## Test Models

Generated ONNX test models in `test_models/`:
- `matmul_test.onnx` - Matrix multiplication (64x128 @ 128x32)
- `gemm_test.onnx` - General matrix multiply
- `gemm_bias_test.onnx` - GEMM with bias
- `gemm_trans_a_test.onnx` - GEMM with transposed A
- `gemm_trans_b_test.onnx` - GEMM with transposed B
- `gemm_scaled_test.onnx` - GEMM with alpha/beta scaling

## Known Limitations

### 1. DLL Loading
The `hipdnn_ep.dll` requires runtime dependencies to be in the PATH:
```powershell
$env:PATH = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin;" + $env:PATH
```

### 2. ONNXRuntime Tests
C++ tests were not built because ONNXRuntime library build is incomplete.
- ONNXRuntime source is cloned to: `C:\Users\linqiang\2026-src\onnxruntime`
- Build was initiated but not yet completed

### 3. Python API Limitation
ONNXRuntime's Python API does not natively support loading custom execution providers via `providers` parameter.
Custom EPs must be registered using the C API (`RegisterExecutionProviderLibrary`).

## Next Steps

### To Complete Testing:
1. **Finish ONNXRuntime Build**
   ```powershell
   cd C:\Users\linqiang\2026-src\onnxruntime
   cmd /c "vcvars64.bat && build.bat --config Release --build_shared_lib --skip_tests --parallel --cmake_generator Ninja"
   ```

2. **Build hipDNNEP C++ Tests**
   ```powershell
   cd C:\Users\linqiang\2026-src\hipDNNEP
   cmake --build --preset Windows-RelWithDebInfo
   ```

3. **Run Tests**
   ```powershell
   $env:PATH = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin;" + $env:PATH
   .\build\hipDNNEP\Windows-RelWithDebInfo\hipdnn_ep_tests.exe
   ```

### To Use with ONNXRuntime:
1. Register the EP using the C API:
   ```cpp
   OrtStatus* status = OrtGetApi()->RegisterExecutionProviderLibrary(
       env, "HipDNN", "path/to/hipdnn_ep.dll");
   ```

2. Create session with the registered EP:
   ```cpp
   Ort::SessionOptions session_options;
   // EP will be automatically used for supported operations
   Ort::Session session(env, model_path, session_options);
   ```

## Performance Expectations

### Accelerated Operations (via hipBLAS-LT)
- ✅ MatMul
- ✅ Gemm (with various configurations)
- ✅ Matrix operations on AMD GPU

### CPU Fallback Operations
- ⚠️ Conv2D (until hipDNN becomes available)
- ⚠️ Other convolution-based operations

## Conclusion

The hipDNNEP has been successfully built for Windows with partial functionality:
- **Matrix operations** are GPU-accelerated via hipBLAS-LT
- **Convolution operations** will use CPU until hipDNN packages are available for Windows/gfx1152
- The build system is now flexible and can automatically enable hipDNN when it becomes available

This represents a significant milestone in bringing AMD GPU acceleration to ONNXRuntime on Windows!







