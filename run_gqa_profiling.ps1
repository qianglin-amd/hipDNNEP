#!/usr/bin/env pwsh
# GQA Profiling Script - Profile per-operation timing
# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

param(
    [string]$Model = "gqa_layer_00.onnx",
    [int]$Iterations = 100,
    [switch]$SkipBuild = $false,
    [switch]$ShowHelp = $false
)

function Show-Help {
    Write-Host @"

GQA Profiling Script - Per-Operation Timing Analysis
=====================================================

Usage: .\run_gqa_profiling.ps1 [options]

Options:
  -Model <name>       Model to profile (default: gqa_layer_00.onnx)
  -Iterations <n>     Number of iterations (default: 100)
  -SkipBuild         Skip rebuild (use existing executable)
  -ShowHelp          Show this help message

Examples:
  .\run_gqa_profiling.ps1                                    # Profile layer 0
  .\run_gqa_profiling.ps1 -Model gqa_layer_12.onnx         # Profile layer 12
  .\run_gqa_profiling.ps1 -Iterations 200                   # More iterations
  .\run_gqa_profiling.ps1 -Model gqa_large.onnx            # Test model

Available Models:
  GPT-OSS layers:
    - gqa_layer_00.onnx (first layer)
    - gqa_layer_06.onnx (early layer)
    - gqa_layer_12.onnx (middle layer)
    - gqa_layer_18.onnx (late layer)
    - gqa_layer_23.onnx (last layer)
  
  Test models:
    - gqa_small.onnx
    - gqa_medium.onnx
    - gqa_large.onnx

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
$PROFILE_EXE = Join-Path $TEST_DIR "gqa_profile.exe"

# Paths for dependencies
$ROCM_SDK_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin"
$ROCM_CORE_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_core\lib\llvm\bin"
$ONNXRUNTIME_BIN = "C:\Users\linqiang\2026-src\onnxruntime\build\Windows\Release"
$HIPDNN_EP_BIN = $BUILD_DIR

Write-Host ""
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "GQA Operation Profiler - Per-Op Timing Analysis" -ForegroundColor Green
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host ""

# Build if needed
if (-not $SkipBuild) {
    Write-Host "Building profiling executable..." -ForegroundColor Cyan
    & $ROOT_DIR\run_build.ps1
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] Build failed" -ForegroundColor Red
        exit 1
    }
    Write-Host "[OK] Build complete" -ForegroundColor Green
    Write-Host ""
}

# Check if executable exists
if (-not (Test-Path $PROFILE_EXE)) {
    Write-Host "[ERROR] Profile executable not found: $PROFILE_EXE" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please build the project first:" -ForegroundColor Yellow
    Write-Host "  .\run_build.ps1" -ForegroundColor White
    Write-Host ""
    exit 1
}

# Find model path
$model_paths = @(
    (Join-Path $ROOT_DIR "test_models\gpt_oss_20b_gqa_layers\$Model"),
    (Join-Path $TEST_DIR $Model),
    $Model
)

$model_path = $null
foreach ($path in $model_paths) {
    if (Test-Path $path) {
        $model_path = $path
        break
    }
}

if (-not $model_path) {
    Write-Host "[ERROR] Model not found: $Model" -ForegroundColor Red
    Write-Host ""
    Write-Host "Searched in:" -ForegroundColor Yellow
    foreach ($path in $model_paths) {
        Write-Host "  - $path" -ForegroundColor White
    }
    exit 1
}

Write-Host "Configuration:" -ForegroundColor Cyan
Write-Host "  Model: $Model"
Write-Host "  Model path: $model_path"
Write-Host "  Iterations: $Iterations"
Write-Host ""

# Copy required DLLs
Write-Host "Setting up test environment..." -ForegroundColor Cyan
$dlls_to_copy = @(
    @{Src = Join-Path $ROCM_SDK_BIN "amdhip64.dll"; Dst = Join-Path $TEST_DIR "amdhip64.dll"},
    @{Src = Join-Path $ROCM_SDK_BIN "hipblas.dll"; Dst = Join-Path $TEST_DIR "hipblas.dll"},
    @{Src = Join-Path $ROCM_SDK_BIN "hipblaslt.dll"; Dst = Join-Path $TEST_DIR "hipblaslt.dll"},
    @{Src = Join-Path $ROCM_SDK_BIN "rocblas.dll"; Dst = Join-Path $TEST_DIR "rocblas.dll"},
    @{Src = Join-Path $ONNXRUNTIME_BIN "onnxruntime.dll"; Dst = Join-Path $TEST_DIR "onnxruntime.dll"},
    @{Src = Join-Path $HIPDNN_EP_BIN "hipdnn_ep.dll"; Dst = Join-Path $TEST_DIR "hipdnn_ep.dll"}
)

foreach ($dll in $dlls_to_copy) {
    if (Test-Path $dll.Src) {
        Copy-Item -Path $dll.Src -Destination $dll.Dst -Force
    }
}

Write-Host "[OK] Environment ready" -ForegroundColor Green
Write-Host ""

# Change to test directory
Push-Location $TEST_DIR

try {
    # Run profiling
    Write-Host ("=" * 80) -ForegroundColor Yellow
    Write-Host "Running Profiler..." -ForegroundColor White
    Write-Host ("=" * 80) -ForegroundColor Yellow
    Write-Host ""
    
    & $PROFILE_EXE $model_path $Iterations
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "[ERROR] Profiling failed with exit code: $LASTEXITCODE" -ForegroundColor Red
        exit 1
    }
    
    # Find the generated profile JSON file
    $profile_files = Get-ChildItem -Path $TEST_DIR -Filter "gqa_profile_*.json" | Sort-Object LastWriteTime -Descending
    
    if ($profile_files.Count -eq 0) {
        Write-Host ""
        Write-Host "[WARNING] No profile file found" -ForegroundColor Yellow
        Write-Host "Expected: gqa_profile_*.json in $TEST_DIR" -ForegroundColor Yellow
        exit 0
    }
    
    $profile_file = $profile_files[0].FullName
    
    Write-Host ""
    Write-Host ("=" * 80) -ForegroundColor Yellow
    Write-Host "Analyzing Profiling Data..." -ForegroundColor White
    Write-Host ("=" * 80) -ForegroundColor Yellow
    Write-Host ""
    
    # Run analysis script
    python (Join-Path $ROOT_DIR "scripts\analyze_ort_profile.py") $profile_file
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "[WARNING] Analysis script failed" -ForegroundColor Yellow
    }
    
    Write-Host ""
    Write-Host "[SUCCESS] Profiling complete!" -ForegroundColor Green
    Write-Host "Profile file: $profile_file" -ForegroundColor Cyan
    
} finally {
    Pop-Location
}

