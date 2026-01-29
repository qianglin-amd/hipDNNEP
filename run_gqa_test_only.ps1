#!/usr/bin/env pwsh
# GQA Test Runner Script - Standalone GQA Testing
# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

param(
    [string]$Model = "gqa_large",
    [double]$Duration = 30.0,
    [switch]$CpuOnly = $false,
    [switch]$ShowHelp = $false
)

function Show-Help {
    Write-Host @"

GQA Test Runner - Standalone GQA Testing
=========================================

Usage: .\run_gqa_test_only.ps1 [options]

Options:
  -Model <name>       Model to test (default: gqa_large)
                      Available: gqa_small, gqa_medium, gqa_large, mha_standard
  -Duration <secs>    Test duration in seconds (default: 30.0)
  -CpuOnly           Run on CPU only (for comparison with GPU)
  -ShowHelp          Show this help message

Examples:
  .\run_gqa_test_only.ps1                                  # Run gqa_large for 30s on GPU
  .\run_gqa_test_only.ps1 -Model gqa_medium -Duration 60  # Run gqa_medium for 60s
  .\run_gqa_test_only.ps1 -Model gqa_small -Duration 10   # Run gqa_small for 10s
  .\run_gqa_test_only.ps1 -CpuOnly -Duration 10           # Run on CPU only (compare)

Available Models:
  gqa_small       - 8 Q heads, 2 KV heads (smallest, fastest)
  gqa_medium      - 12 Q heads, 4 KV heads (Llama-like, balanced)
  gqa_large       - 32 Q heads, 8 KV heads (largest, slowest)
  mha_standard    - 12 heads, no grouping (standard MHA)

"@
    exit 0
}

if ($ShowHelp) {
    Show-Help
}

# Configuration
$ROOT_DIR = $PSScriptRoot
$BUILD_DIR = "C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo"
$TEST_DIR = Join-Path $BUILD_DIR "test\llm"
$TEST_EXE = Join-Path $TEST_DIR "gqa_test_run.exe"

# Paths for dependencies
$ROCM_SDK_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin"
$ROCM_CORE_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_core\lib\llvm\bin"
$ONNXRUNTIME_BIN = "C:\Users\linqiang\2026-src\onnxruntime\build\Windows\Release"
$HIPDNN_EP_BIN = $BUILD_DIR

Write-Host ""
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "GQA Test Runner - Standalone Testing" -ForegroundColor Green
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host ""

# Check if test executable exists
if (-not (Test-Path $TEST_EXE)) {
    Write-Host "[ERROR] Test executable not found: $TEST_EXE" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please build the project first:" -ForegroundColor Yellow
    Write-Host "  .\run_build.ps1" -ForegroundColor White
    Write-Host ""
    exit 1
}

# Validate model name
$valid_models = @("gqa_small", "gqa_medium", "gqa_large", "mha_standard")
if ($valid_models -notcontains $Model) {
    Write-Host "[ERROR] Invalid model name: $Model" -ForegroundColor Red
    Write-Host "Valid models: $($valid_models -join ', ')" -ForegroundColor Yellow
    Write-Host ""
    exit 1
}

# Construct model path
$model_file = "$Model.onnx"
$model_path = Join-Path $TEST_DIR $model_file

# Check if model exists
if (-not (Test-Path $model_path)) {
    Write-Host "[ERROR] Model file not found: $model_path" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please ensure the test models are generated during build." -ForegroundColor Yellow
    Write-Host ""
    exit 1
}

Write-Host "Test Configuration:" -ForegroundColor Yellow
Write-Host "  Test executable: $TEST_EXE" -ForegroundColor White
Write-Host "  Model: $Model" -ForegroundColor White
Write-Host "  Model path: $model_path" -ForegroundColor White
Write-Host "  Duration: $Duration seconds" -ForegroundColor White
if ($CpuOnly) {
    Write-Host "  Mode: CPU ONLY (no GPU)" -ForegroundColor Yellow
} else {
    Write-Host "  Mode: GPU (HipDNN EP)" -ForegroundColor Green
}
Write-Host "  Working directory: $TEST_DIR" -ForegroundColor White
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

# Run test
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "Running GQA Test: $Model" -ForegroundColor Green
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host ""

Push-Location $TEST_DIR
try {
    $start_time = Get-Date
    
    # Run the test with model and duration arguments
    if ($CpuOnly) {
        & $TEST_EXE $model_file $Duration "--cpu-only"
    } else {
        & $TEST_EXE $model_file $Duration
    }
    
    $exit_code = $LASTEXITCODE
    $end_time = Get-Date
    $actual_duration = ($end_time - $start_time).TotalSeconds
    
    Write-Host ""
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host "Test Execution Summary" -ForegroundColor Green
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Model:           $Model" -ForegroundColor White
    Write-Host "Test Duration:   $([math]::Round($actual_duration, 2)) seconds" -ForegroundColor White
    
    if ($exit_code -eq 0) {
        Write-Host "Status:          SUCCESS" -ForegroundColor Green
    } else {
        Write-Host "Status:          FAILED" -ForegroundColor Red
    }
    
    Write-Host ""
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host ""
    
    exit $exit_code
    
} finally {
    Pop-Location
}

