#!/usr/bin/env pwsh
# hipDNNEP Test Runner Script
# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

param(
    [string]$TestFilter = "",
    [switch]$Verbose = $false,
    [switch]$ShowHelp = $false
)

function Show-Help {
    Write-Host @"

hipDNNEP Test Runner
====================

Usage: .\run_tests.ps1 [options]

Options:
  -TestFilter <pattern>    Run only tests matching the pattern (e.g., "MatMul*")
  -Verbose                 Enable verbose test output
  -ShowHelp               Show this help message

Examples:
  .\run_tests.ps1                          # Run all tests
  .\run_tests.ps1 -TestFilter "MatMul*"    # Run only MatMul tests
  .\run_tests.ps1 -Verbose                 # Run with verbose output

"@
    exit 0
}

if ($ShowHelp) {
    Show-Help
}

# Configuration
$ROOT_DIR = $PSScriptRoot
$BUILD_DIR = "C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo"
$TEST_DIR = Join-Path $BUILD_DIR "test"
$TEST_EXE = Join-Path $TEST_DIR "hipdnn_ep_tests.exe"

# Paths for dependencies
$ROCM_SDK_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin"
$ROCM_CORE_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_core\lib\llvm\bin"
$ONNXRUNTIME_BIN = "C:\Users\linqiang\2026-src\onnxruntime\build\Windows\Release"
$HIPDNN_EP_BIN = Join-Path $BUILD_DIR ""

Write-Host ""
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "hipDNNEP Test Runner" -ForegroundColor Green
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host ""

# Check if test executable exists
if (-not (Test-Path $TEST_EXE)) {
    Write-Host "[ERROR] Test executable not found: $TEST_EXE" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please build the tests first:" -ForegroundColor Yellow
    Write-Host "  cd $ROOT_DIR" -ForegroundColor White
    Write-Host "  cmake --build --preset Windows-RelWithDebInfo --target hipdnn_ep_tests" -ForegroundColor White
    Write-Host ""
    exit 1
}

Write-Host "Configuration:" -ForegroundColor Yellow
Write-Host "  Test executable: $TEST_EXE" -ForegroundColor White
Write-Host "  Working directory: $TEST_DIR" -ForegroundColor White
if ($TestFilter) {
    Write-Host "  Test filter: $TestFilter" -ForegroundColor White
}
Write-Host ""

# Check for required DLLs
Write-Host "Checking dependencies..." -ForegroundColor Yellow

$REQUIRED_DLLS = @{
    "hipdnn_ep.dll" = $BUILD_DIR
    "onnxruntime.dll" = $ONNXRUNTIME_BIN
    "libhipblaslt.dll" = $ROCM_SDK_BIN
    "amdhip64_7.dll" = $ROCM_SDK_BIN
}

$missing_deps = @()
foreach ($dll in $REQUIRED_DLLS.Keys) {
    $path = Join-Path $REQUIRED_DLLS[$dll] $dll
    if (Test-Path $path) {
        Write-Host "  [OK] $dll" -ForegroundColor Green
    } else {
        Write-Host "  [MISSING] $dll" -ForegroundColor Red
        $missing_deps += $dll
    }
}

if ($missing_deps.Count -gt 0) {
    Write-Host ""
    Write-Host "[ERROR] Missing required DLLs. Please build hipDNNEP first." -ForegroundColor Red
    exit 1
}

Write-Host ""

# Copy ONNXRuntime DLLs to test directory if needed
Write-Host "Setting up test environment..." -ForegroundColor Yellow

$ort_dll_in_test = Join-Path $TEST_DIR "onnxruntime.dll"
$ort_dll_source = Join-Path $ONNXRUNTIME_BIN "onnxruntime.dll"

if (-not (Test-Path $ort_dll_in_test)) {
    Write-Host "  Copying ONNXRuntime DLLs to test directory..." -ForegroundColor White
    Copy-Item $ort_dll_source $TEST_DIR -Force
    
    # Also copy providers DLL if it exists
    $providers_dll = Join-Path $ONNXRUNTIME_BIN "onnxruntime_providers_shared.dll"
    if (Test-Path $providers_dll) {
        Copy-Item $providers_dll $TEST_DIR -Force
    }
    Write-Host "  [OK] DLLs copied" -ForegroundColor Green
} else {
    Write-Host "  [OK] ONNXRuntime DLLs already in test directory" -ForegroundColor Green
}

Write-Host ""

# Set environment variables
$env:PATH = "$ROCM_SDK_BIN;$ROCM_CORE_BIN;$HIPDNN_EP_BIN;$env:PATH"
$env:HIP_VISIBLE_DEVICES = "0"

# Build test command
$test_args = @("--gtest_color=yes")

if ($TestFilter) {
    $test_args += "--gtest_filter=$TestFilter"
}

if ($Verbose) {
    $test_args += "--gtest_verbose"
}

# Run tests
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "Running Tests" -ForegroundColor Green
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host ""

Push-Location $TEST_DIR
try {
    $start_time = Get-Date
    
    & $TEST_EXE @test_args 2>&1 | Tee-Object -Variable test_output
    
    $exit_code = $LASTEXITCODE
    $end_time = Get-Date
    $duration = ($end_time - $start_time).TotalSeconds
    
    Write-Host ""
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host "Test Execution Summary" -ForegroundColor Green
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Duration: $([math]::Round($duration, 2)) seconds" -ForegroundColor White
    
    # Parse test results
    $test_output_str = $test_output -join "`n"
    
    if ($test_output_str -match '\[  PASSED  \] (\d+) tests?') {
        $passed = $matches[1]
        Write-Host "Passed:   $passed tests" -ForegroundColor Green
    }
    
    if ($test_output_str -match '\[  FAILED  \] (\d+) tests?') {
        $failed = $matches[1]
        Write-Host "Failed:   $failed tests" -ForegroundColor Red
    } else {
        Write-Host "Failed:   0 tests" -ForegroundColor Green
    }
    
    Write-Host ""
    
    if ($exit_code -eq 0) {
        Write-Host "[SUCCESS] All tests passed!" -ForegroundColor Green
    } else {
        Write-Host "[INFO] Some tests failed (see details above)" -ForegroundColor Yellow
        
        # Check if it's the expected Conv2D failure
        if ($test_output_str -match "HipDNNConvTest\.BasicConv2D.*FAILED") {
            Write-Host ""
            Write-Host "Note: Conv2D test failure is expected (hipDNN not available on Windows)" -ForegroundColor Yellow
        }
    }
    
    Write-Host ""
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host ""
    
    exit $exit_code
    
} finally {
    Pop-Location
}

