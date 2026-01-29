# How to Check if hipDNN EP is Registered

## Quick Answer

Yes! There are **3 easy methods** to check if hipDNN Execution Provider is properly registered:

---

## Method 1: PowerShell Script (Recommended)

**Quickest and easiest method:**

```powershell
cd C:\Users\linqiang\2026-src\hipDNNEP
.\check_ep_registration.ps1
```

**What it does:**
- Runs the C++ test binary to verify registration
- Shows EP devices detected
- Confirms functionality

**Expected Output:**
```
================================================================================
hipDNNEP Registration Checker
================================================================================

Method 1: Using C++ Test Binary
--------------------------------------------------------------------------------
  [SUCCESS] hipDNN EP is registered!
  [INFO] Found 2 EP devices
    - CPUExecutionProvider
    - HipDNN

Summary
--------------------------------------------------------------------------------
[SUCCESS] hipDNN EP is properly registered and functional!
```

---

## Method 2: Python Script

**Check using Python:**

```powershell
cd C:\Users\linqiang\2026-src\hipDNNEP
python check_ep_python.py
```

**What it checks:**
- Available ONNXRuntime providers
- DLL dependencies present
- File sizes and locations

**Expected Output:**
```
================================================================================
hipDNNEP Registration Check (Python)
================================================================================

Method 1: Check Available Providers
--------------------------------------------------------------------------------
Available providers: 2
  1. AzureExecutionProvider
  2. CPUExecutionProvider

Method 3: Check DLL Dependencies
--------------------------------------------------------------------------------
  [OK] hipDNNEP        (138.5 KB)
  [OK] ONNXRuntime     (13500 KB)
  [OK] hipBLAS-LT      (5234 KB)
  [OK] HIP Runtime     (8432 KB)

Summary
--------------------------------------------------------------------------------
[SUCCESS] All components present for hipDNN EP
```

**Note:** Python's `get_available_providers()` may not show custom EPs directly, but the C++ test confirms registration.

---

## Method 3: Run Demo Tests

**Verify with actual operation:**

```powershell
.\run_demo.ps1
```

**What it tests:**
1. EP Registration (confirms DLL loads)
2. Device Enumeration (shows detected devices)
3. MatMul Operation (verifies GPU acceleration works)

**Expected Output:**
```
================================================================================
Demo Summary
================================================================================

[OK] EP Registration: Success
[OK] Device Enumeration: Found 2 devices
[OK] MatMul Operation: Success (Perfect accuracy)

================================================================================
DEMO PASSED - hipDNNEP is working correctly!
================================================================================
```

---

## Method 4: Command Line Test

**Single command verification:**

```powershell
cd C:\Users\linqiang\2026-src\hipDNNEP
.\run_tests.ps1 -TestFilter "HipDNNEpLoadTest.*"
```

**What it runs:**
- `RegisterEpLibrary` test
- `GetEpDevices` test

**Expected Output:**
```
[==========] Running 2 tests from 1 test suite.
[ RUN      ] HipDNNEpLoadTest.RegisterEpLibrary
[       OK ] HipDNNEpLoadTest.RegisterEpLibrary (78 ms)
[ RUN      ] HipDNNEpLoadTest.GetEpDevices
Found 2 EP devices
[       OK ] HipDNNEpLoadTest.GetEpDevices (3 ms)
[  PASSED  ] 2 tests.
```

---

## Method 5: Programmatic Check (C++)

**For integration into your application:**

```cpp
#include "onnxruntime_c_api.h"

// Get ORT API
const OrtApi* ort_api = OrtGetApiBase()->GetApi(ORT_API_VERSION);

// Create environment
OrtEnv* env = nullptr;
ort_api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "MyApp", &env);

// Register EP library
const wchar_t* ep_lib_path = L"path/to/hipdnn_ep.dll";
OrtStatus* status = ort_api->RegisterExecutionProviderLibrary(
    env, "HipDNN", ep_lib_path);

if (status == nullptr) {
    // SUCCESS: EP registered!
    
    // Enumerate devices
    size_t device_count = 0;
    OrtEpDevice** devices = nullptr;
    ort_api->GetEpDevices(env, &device_count, &devices);
    
    // device_count should be 2 (CPU + HipDNN)
} else {
    // FAILED: Check error message
    const char* error = ort_api->GetErrorMessage(status);
    // Handle error...
}
```

---

## What to Look For

### ✅ Signs of Successful Registration:

1. **No Error Messages** during EP registration
2. **2 EP Devices Found**:
   - `CPUExecutionProvider` (always present)
   - `HipDNN` (your AMD GPU)
3. **Tests Pass**: All EP load tests complete successfully
4. **GPU Operations Work**: MatMul shows 0.00 difference

### ❌ Signs of Registration Failure:

1. **Error Messages** like:
   - "Failed to load library"
   - "DLL not found"
   - "Symbol not found"
2. **Only 1 Device** (CPU only, no HipDNN)
3. **Test Failures** in `RegisterEpLibrary` test
4. **Crashes** or access violations

---

## Troubleshooting

### "DLL not found" Error

**Check dependencies are in PATH:**
```powershell
$env:PATH = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin;" + $env:PATH
```

### "Only 1 device found"

**Possible causes:**
1. GPU not detected by system
2. HIP runtime not properly installed
3. hipBLAS-LT DLL missing

**Verify with:**
```powershell
# Check GPU is visible
$env:HIP_VISIBLE_DEVICES = "0"

# Check DLLs exist
Test-Path "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin\amdhip64_7.dll"
Test-Path "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin\libhipblaslt.dll"
```

### "API version mismatch"

**Ensure correct ONNXRuntime DLL:**
```powershell
# Copy correct version to test directory
Copy-Item "C:\Users\linqiang\2026-src\onnxruntime\build\Windows\Release\onnxruntime.dll" `
          "C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo\test\"
```

---

## Summary of Commands

| Method | Command | What it Checks |
|--------|---------|---------------|
| **Quick Check** | `.\check_ep_registration.ps1` | Registration + Devices |
| **Python Check** | `python check_ep_python.py` | Dependencies + Providers |
| **Demo Test** | `.\run_demo.ps1` | Registration + GPU Operation |
| **Specific Test** | `.\run_tests.ps1 -TestFilter "*Load*"` | EP Load Tests Only |
| **Full Suite** | `.\run_tests.ps1` | All 11 Tests |

---

## Your Current Status

Based on your test run:

✅ **EP Registration**: SUCCESS (78 ms)  
✅ **Device Detection**: SUCCESS (Found 2 devices)  
✅ **GPU Acceleration**: SUCCESS (0.00 error)  

**Conclusion: Your hipDNN EP is properly registered and fully functional!**

---

**Created:** January 29, 2026  
**For:** hipDNNEP on Windows with AMD Radeon 860M (gfx1152)







