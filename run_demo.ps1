#!/usr/bin/env pwsh
# hipDNNEP Demo Script - Quick verification of EP functionality
# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

Write-Host ""
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "hipDNNEP Quick Demo" -ForegroundColor Green
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host ""

$ROOT_DIR = $PSScriptRoot
$BUILD_DIR = "C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo"
$TEST_DIR = Join-Path $BUILD_DIR "test"
$TEST_EXE = Join-Path $TEST_DIR "hipdnn_ep_tests.exe"

# Check if test executable exists
if (-not (Test-Path $TEST_EXE)) {
    Write-Host "[ERROR] Test executable not found. Please build first:" -ForegroundColor Red
    Write-Host "  .\run_build.ps1" -ForegroundColor Yellow
    Write-Host ""
    exit 1
}

Write-Host "This demo will run a quick verification of hipDNNEP functionality." -ForegroundColor White
Write-Host ""
Write-Host "What will be tested:" -ForegroundColor Yellow
Write-Host "  1. EP Registration - Verify EP library loads correctly" -ForegroundColor White
Write-Host "  2. Device Enumeration - Check GPU device detection" -ForegroundColor White
Write-Host "  3. MatMul Operation - Test basic matrix multiplication with hipBLAS-LT" -ForegroundColor White
Write-Host ""

Read-Host "Press Enter to start the demo"

    Write-Host ""
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host "Running Demo Tests" -ForegroundColor Green
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host ""

# Setup environment
$ROCM_SDK_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin"
$ROCM_CORE_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_core\lib\llvm\bin"
$ONNXRUNTIME_BIN = "C:\Users\linqiang\2026-src\onnxruntime\build\Windows\Release"

$env:PATH = "$ROCM_SDK_BIN;$ROCM_CORE_BIN;$BUILD_DIR;$env:PATH"
$env:HIP_VISIBLE_DEVICES = "0"

# Ensure ONNXRuntime DLLs are in test directory
$ort_dll = Join-Path $ONNXRUNTIME_BIN "onnxruntime.dll"
if (Test-Path $ort_dll) {
    Copy-Item $ort_dll $TEST_DIR -Force -ErrorAction SilentlyContinue
}

Push-Location $TEST_DIR
try {
    # Run only the quick demo tests
    $demo_tests = "HipDNNEpLoadTest.RegisterEpLibrary:HipDNNEpLoadTest.GetEpDevices:HipDNNMatMulTest.BasicMatMul"
    
    & $TEST_EXE --gtest_filter="$demo_tests" --gtest_color=yes 2>&1 | Tee-Object -Variable output
    
    $exit_code = $LASTEXITCODE
    
    Write-Host ""
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host "Demo Summary" -ForegroundColor Green
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host ""
    
    $output_str = $output -join "`n"
    
    # Check EP registration
    if ($output_str -match "\[\s+OK\s+\]\s+HipDNNEpLoadTest\.RegisterEpLibrary") {
        Write-Host "[OK] EP Registration: Success" -ForegroundColor Green
    } else {
        Write-Host "[FAIL] EP Registration: Failed" -ForegroundColor Red
    }
    
    # Check device enumeration
    if ($output_str -match "Found (\d+) EP devices") {
        $device_count = $matches[1]
        Write-Host "[OK] Device Enumeration: Found $device_count devices" -ForegroundColor Green
    } else {
        Write-Host "[FAIL] Device Enumeration: Failed" -ForegroundColor Red
    }
    
    # Check MatMul
    if ($output_str -match "\[\s+OK\s+\]\s+HipDNNMatMulTest\.BasicMatMul" -and $output_str -match "Max difference.*0\.00") {
        Write-Host "[OK] MatMul Operation: Success (Perfect accuracy)" -ForegroundColor Green
    } else {
        Write-Host "[FAIL] MatMul Operation: Failed" -ForegroundColor Red
    }
    
    Write-Host ""
    
    if ($exit_code -eq 0) {
        Write-Host ("=" * 80) -ForegroundColor Green
        Write-Host "DEMO PASSED - hipDNNEP is working correctly!" -ForegroundColor Green
        Write-Host ("=" * 80) -ForegroundColor Green
        Write-Host ""
        Write-Host "Your AMD Radeon 860M is ready for GPU-accelerated inference!" -ForegroundColor Cyan
        Write-Host ""
        Write-Host "Next steps:" -ForegroundColor Yellow
        Write-Host "  - Run full test suite: .\run_tests.ps1" -ForegroundColor White
        Write-Host "  - Integrate with your application" -ForegroundColor White
        Write-Host "  - See README.md for usage examples" -ForegroundColor White
    } else {
        Write-Host ("=" * 80) -ForegroundColor Red
        Write-Host "DEMO FAILED - Please check the error messages above" -ForegroundColor Red
        Write-Host ("=" * 80) -ForegroundColor Red
    }
    
    Write-Host ""
    
} finally {
    Pop-Location
}

