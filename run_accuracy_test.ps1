# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

<#
.SYNOPSIS
    Runs accuracy comparison test between GPU and CPU for GQA models

.DESCRIPTION
    Compares GPU (HipDNN EP) and CPU outputs using the same input data
    and calculates L2 norm to verify accuracy

.PARAMETER Model
    Model size to test: small, medium, large, or mha (default: large)

.PARAMETER Seed
    Random seed for input generation (default: 42)

.EXAMPLE
    .\run_accuracy_test.ps1
    Runs accuracy test with gqa_large model

.EXAMPLE
    .\run_accuracy_test.ps1 -Model small -Seed 123
    Runs accuracy test with gqa_small model and seed 123
#>

param(
    [ValidateSet("small", "medium", "large", "mha")]
    [string]$Model = "large",
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"

# Paths
$ROOT_DIR = $PSScriptRoot
$BUILD_DIR = "C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo"
$TEST_DIR = "$BUILD_DIR\test\llm"
$TEST_EXE = "$TEST_DIR\gqa_accuracy.exe"

# Model path mapping
$MODEL_MAP = @{
    "small"  = "gqa_small.onnx"
    "medium" = "gqa_medium.onnx"
    "large"  = "gqa_large.onnx"
    "mha"    = "mha_standard.onnx"
}

$MODEL_FILE = $MODEL_MAP[$Model]
$MODEL_PATH = "$TEST_DIR\$MODEL_FILE"

Write-Host ""
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host "GQA Accuracy Test - GPU vs CPU Comparison" -ForegroundColor Cyan
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Configuration:" -ForegroundColor Yellow
Write-Host "  Test executable: $TEST_EXE"
Write-Host "  Model: $Model ($MODEL_FILE)"
Write-Host "  Model path: $MODEL_PATH"
Write-Host "  Random seed: $Seed"
Write-Host "  Working directory: $TEST_DIR"
Write-Host ""

# Check if test executable exists
if (-not (Test-Path $TEST_EXE)) {
    Write-Host "[ERROR] Test executable not found: $TEST_EXE" -ForegroundColor Red
    Write-Host "Please build the project first: .\run_build.ps1" -ForegroundColor Yellow
    exit 1
}

# Check if model exists
if (-not (Test-Path $MODEL_PATH)) {
    Write-Host "[ERROR] Model file not found: $MODEL_PATH" -ForegroundColor Red
    Write-Host "Please build the project first: .\run_build.ps1" -ForegroundColor Yellow
    exit 1
}

# Check dependencies
Write-Host "Checking dependencies..." -ForegroundColor Yellow
$REQUIRED_DLLS = @(
    "$BUILD_DIR\onnxruntime.dll",
    "$BUILD_DIR\amdhip64_7.dll",
    "$BUILD_DIR\libhipblaslt.dll",
    "$BUILD_DIR\hipdnn_ep.dll"
)

$missing_dlls = @()
foreach ($dll in $REQUIRED_DLLS) {
    if (Test-Path $dll) {
        Write-Host "  [OK] $(Split-Path $dll -Leaf)" -ForegroundColor Green
    } else {
        Write-Host "  [MISSING] $(Split-Path $dll -Leaf)" -ForegroundColor Red
        $missing_dlls += $dll
    }
}

if ($missing_dlls.Count -gt 0) {
    Write-Host ""
    Write-Host "[ERROR] Missing required DLLs. Please ensure the project is built." -ForegroundColor Red
    exit 1
}

# Copy DLLs to test directory if needed
Write-Host ""
Write-Host "Setting up test environment..." -ForegroundColor Yellow
$TEST_DLLS_NEEDED = @("onnxruntime.dll", "amdhip64_7.dll", "libhipblaslt.dll")
$dlls_copied = $false

foreach ($dll_name in $TEST_DLLS_NEEDED) {
    $src = "$BUILD_DIR\$dll_name"
    $dst = "$TEST_DIR\$dll_name"
    
    if (Test-Path $src) {
        if (-not (Test-Path $dst)) {
            if (-not $dlls_copied) {
                Write-Host "  Copying required DLLs to test directory..."
                $dlls_copied = $true
            }
            Copy-Item $src $dst -Force
        }
    }
}

if ($dlls_copied) {
    Write-Host "  [OK] DLLs copied" -ForegroundColor Green
} else {
    Write-Host "  [OK] DLLs already in test directory" -ForegroundColor Green
}

Write-Host ""
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host "Running Accuracy Test" -ForegroundColor Cyan
Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host ""

# Run the test
Push-Location $TEST_DIR
try {
    $start_time = Get-Date
    
    & $TEST_EXE $MODEL_FILE $Seed
    $exit_code = $LASTEXITCODE
    
    $end_time = Get-Date
    $duration = ($end_time - $start_time).TotalSeconds
    
    Write-Host ""
    Write-Host "================================================================================" -ForegroundColor Cyan
    Write-Host "Test Execution Summary" -ForegroundColor Cyan
    Write-Host "================================================================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Model:           $Model"
    Write-Host "Test Duration:   $([math]::Round($duration, 2)) seconds"
    
    if ($exit_code -eq 0) {
        Write-Host "Status:          " -NoNewline
        Write-Host "SUCCESS" -ForegroundColor Green
    } else {
        Write-Host "Status:          " -NoNewline
        Write-Host "FAILED" -ForegroundColor Red
    }
    
    Write-Host ""
    Write-Host "================================================================================" -ForegroundColor Cyan
    Write-Host ""
    
    exit $exit_code
    
} finally {
    Pop-Location
}

