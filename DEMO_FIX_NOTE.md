# Demo Script Fix - January 29, 2026

## Issue

The `run_demo.ps1` script was incorrectly parsing test results, showing:
```
[FAIL] EP Registration: Failed
[FAIL] MatMul Operation: Failed
```

Even though all tests actually **passed**:
```
[       OK ] HipDNNEpLoadTest.RegisterEpLibrary (78 ms)
[       OK ] HipDNNEpLoadTest.GetEpDevices (3 ms)
[       OK ] HipDNNMatMulTest.BasicMatMul (290 ms)
[  PASSED  ] 3 tests.
```

## Root Cause

The regex patterns in the script were looking for simple patterns like:
```powershell
"HipDNNEpLoadTest\.RegisterEpLibrary.*OK"
```

But GoogleTest output format uses brackets with spacing:
```
[       OK ] HipDNNEpLoadTest.RegisterEpLibrary (78 ms)
```

## Fix Applied

Updated regex patterns to match the actual GoogleTest output format:
```powershell
# Before (incorrect)
if ($output_str -match "HipDNNEpLoadTest\.RegisterEpLibrary.*OK")

# After (correct)
if ($output_str -match "\[\s+OK\s+\]\s+HipDNNEpLoadTest\.RegisterEpLibrary")
```

## Verification

The fix was tested and confirmed working:
```
[OK] EP Registration: Success
[OK] Device Enumeration: Found 2 devices
[OK] MatMul Operation: Success (Perfect accuracy)
```

## Your Test Results

From your run, all tests passed successfully:

1. **EP Registration**: ✅ Passed (78 ms)
   - hipDNNEP library loaded correctly
   - No errors during registration

2. **Device Enumeration**: ✅ Passed (3 ms)
   - Found 2 EP devices:
     - CPUExecutionProvider
     - HipDNN (your AMD Radeon 860M)

3. **MatMul Operation**: ✅ Passed (290 ms)
   - CPU and GPU results match perfectly
   - Max difference: 0.00
   - hipBLAS-LT acceleration working

## Conclusion

**Your hipDNNEP installation is working perfectly!**

The demo will now correctly show:
```
========================================
DEMO PASSED - hipDNNEP is working correctly!
========================================

Your AMD Radeon 860M is ready for GPU-accelerated inference!
```

## Next Steps

Run the demo again to see the corrected output:
```powershell
.\run_demo.ps1
```

Or run the full test suite:
```powershell
.\run_tests.ps1
```

---

**Status**: Fixed and verified  
**Date**: January 29, 2026







