#!/usr/bin/env pwsh
# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

<#
.SYNOPSIS
    Run GQA (Grouped Query Attention) tests for hipDNN EP

.DESCRIPTION
    This script:
    1. Generates GQA test models (if not already generated)
    2. Runs GQA tests with hipDNN EP
    3. Shows detailed results including GPU acceleration metrics

.EXAMPLE
    .\run_gqa_tests.ps1
#>

param(
    [switch]$Rebuild,
    [switch]$RegenerateModels
)

$ErrorActionPreference = "Stop"

# Colors
function Write-Section($msg) {
    Write-Host "`n" -NoNewline
    Write-Host ("=" * 80) -ForegroundColor Cyan
    Write-Host $msg -ForegroundColor Yellow
    Write-Host ("=" * 80) -ForegroundColor Cyan
}

function Write-Step($msg) {
    Write-Host "`n$msg" -ForegroundColor Green
}

function Write-Info($msg) {
    Write-Host "  $msg" -ForegroundColor White
}

function Write-Success($msg) {
    Write-Host "  ✓ $msg" -ForegroundColor Green
}

function Write-Warning($msg) {
    Write-Host "  ⚠ $msg" -ForegroundColor Yellow
}

function Write-Error($msg) {
    Write-Host "  ✗ $msg" -ForegroundColor Red
}

# Paths
$REPO_ROOT = $PSScriptRoot
$BUILD_DIR = "C:\Users\linqiang\2026-src\build"
$TEST_EXECUTABLE = "$BUILD_DIR\hipDNNEP\Windows-RelWithDebInfo\test\hipdnn_ep_tests.exe"
$GQA_MODEL_DIR = "$BUILD_DIR\hipDNNEP\Windows-RelWithDebInfo\test\llm"
$GQA_SCRIPT = "$REPO_ROOT\test\llm\gen_gqa_model.py"

Write-Section "hipDNN EP - GQA (Grouped Query Attention) Test Suite"

# Check environment
Write-Step "1. Checking Environment"

if (-not $env:THEROCK_DIST) {
    Write-Error "THEROCK_DIST environment variable not set"
    Write-Info "Please set it to your ROCm installation path"
    exit 1
}
Write-Success "THEROCK_DIST: $env:THEROCK_DIST"

if (-not $env:ONNXRUNTIME_ROOT) {
    Write-Error "ONNXRUNTIME_ROOT environment variable not set"
    Write-Info "Please set it to your ONNXRuntime source path"
    exit 1
}
Write-Success "ONNXRUNTIME_ROOT: $env:ONNXRUNTIME_ROOT"

# Check if test executable exists
if (-not (Test-Path $TEST_EXECUTABLE)) {
    Write-Error "Test executable not found: $TEST_EXECUTABLE"
    Write-Info "Please build the project first using run_build.ps1"
    exit 1
}
Write-Success "Test executable found"

# Check Python environment
Write-Step "2. Checking Python Environment"

$VENV_PYTHON = "$REPO_ROOT\.venv\Scripts\python.exe"
if (-not (Test-Path $VENV_PYTHON)) {
    Write-Warning "Virtual environment not found at $VENV_PYTHON"
    Write-Info "Using system Python..."
    $PYTHON = "python"
} else {
    Write-Success "Virtual environment found"
    $PYTHON = $VENV_PYTHON
}

# Check for required packages
Write-Info "Checking for required packages (numpy and onnx)..."
$packages_ok = $true
try {
    & $PYTHON -c "import numpy, onnx" 2>$null
    if ($LASTEXITCODE -ne 0) {
        $packages_ok = $false
    }
} catch {
    $packages_ok = $false
}

if (-not $packages_ok) {
    Write-Warning "Required packages not found, installing..."
    & $PYTHON -m pip install numpy onnx --quiet
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to install required packages"
        exit 1
    }
    Write-Success "Packages installed"
} else {
    Write-Success "Required packages available"
}

# Generate or check GQA models
Write-Step "3. GQA Test Models"

$models = @(
    "gqa_small.onnx",
    "gqa_medium.onnx",
    "gqa_large.onnx",
    "mha_standard.onnx"
)

$models_exist = $true
foreach ($model in $models) {
    $model_path = "$GQA_MODEL_DIR\$model"
    if (-not (Test-Path $model_path)) {
        $models_exist = $false
        break
    }
}

if ($RegenerateModels -or -not $models_exist) {
    Write-Info "Generating GQA test models..."
    
    # Create output directory if it doesn't exist
    if (-not (Test-Path $GQA_MODEL_DIR)) {
        New-Item -ItemType Directory -Path $GQA_MODEL_DIR -Force | Out-Null
    }
    
    & $PYTHON $GQA_SCRIPT --output-dir $GQA_MODEL_DIR
    
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Failed to generate GQA models"
        exit 1
    }
    Write-Success "Models generated"
} else {
    Write-Success "Models already exist"
}

# List generated models
Write-Info "Available models:"
foreach ($model in $models) {
    $model_path = "$GQA_MODEL_DIR\$model"
    if (Test-Path $model_path) {
        $size_kb = [math]::Round((Get-Item $model_path).Length / 1KB, 1)
        Write-Info "  - $model"
    }
}

# Rebuild if requested
if ($Rebuild) {
    Write-Step "4. Rebuilding Tests"
    Write-Info "Rebuilding hipdnn_ep_tests..."
    
    cmake --build $BUILD_DIR --config RelWithDebInfo --target hipdnn_ep_tests
    
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Build failed"
        exit 1
    }
    Write-Success "Build successful"
}

# Setup environment for tests
Write-Step "5. Setting Up Test Environment"

# Copy ONNXRuntime DLLs to test directory
$ONNXRUNTIME_DLL_DIR = "$env:ONNXRUNTIME_ROOT\build\RelWithDebInfo\RelWithDebInfo"
$TEST_DIR = Split-Path $TEST_EXECUTABLE -Parent

if (Test-Path "$ONNXRUNTIME_DLL_DIR\onnxruntime.dll") {
    Copy-Item "$ONNXRUNTIME_DLL_DIR\onnxruntime.dll" $TEST_DIR -Force
    Copy-Item "$ONNXRUNTIME_DLL_DIR\onnxruntime_providers_shared.dll" $TEST_DIR -Force -ErrorAction SilentlyContinue
    Write-Success "ONNXRuntime DLLs copied"
} else {
    Write-Warning "ONNXRuntime DLLs not found, hoping they are in PATH..."
}

# Set working directory to test directory so relative paths work
Push-Location $TEST_DIR

# Run GQA tests
Write-Step "6. Running GQA Tests"

Write-Info "Executing: $TEST_EXECUTABLE --gtest_filter=GQATest.*"
Write-Host ""

& $TEST_EXECUTABLE --gtest_filter=GQATest.*

$test_exit_code = $LASTEXITCODE

Pop-Location

# Summary
Write-Host ""
Write-Section "Test Results Summary"

if ($test_exit_code -eq 0) {
    Write-Host "  ✓ All GQA tests PASSED!" -ForegroundColor Green -BackgroundColor Black
    Write-Host ""
    Write-Info "What was tested:"
    Write-Info "  - GQA Small:  8 Q heads, 2 KV heads (4:1 grouping)"
    Write-Info "  - GQA Medium: 12 Q heads, 4 KV heads (3:1 grouping, Llama-like)"
    Write-Info "  - GQA Large:  32 Q heads, 8 KV heads (4:1 grouping)"
    Write-Info "  - MHA:        12 heads, no grouping (standard attention)"
    Write-Host ""
    Write-Info "All models tested with:"
    Write-Info "  - CPU execution (baseline)"
    Write-Info "  - GPU execution (hipDNN EP with hipBLAS-LT)"
    Write-Info "  - Numerical accuracy validation (< 0.1% error)"
    Write-Host ""
    Write-Success "Your GPU is accelerating LLM attention correctly! 🚀"
} else {
    Write-Host "  ✗ Some tests FAILED" -ForegroundColor Red -BackgroundColor Black
    Write-Host ""
    Write-Info "Review the output above for details"
}

Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host ""

exit $test_exit_code

