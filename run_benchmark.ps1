#!/usr/bin/env pwsh
# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

<#
.SYNOPSIS
    Run GQA benchmark

.DESCRIPTION
    This script runs the GQA benchmark
    
.PARAMETER Model
    Model to benchmark (small, medium, large, or mha). Default: medium

.PARAMETER Duration
    Benchmark duration in seconds. Default: 30
#>

param(
    [string]$Model = "medium",
    [int]$Duration = 30
)

$ErrorActionPreference = "Stop"

$REPO_ROOT = $PSScriptRoot
$BUILD_DIR = "C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo"
$BENCHMARK_EXE = "$BUILD_DIR\test\llm\gqa_benchmark.exe"
$TEST_DIR = "$BUILD_DIR\test"

# Model path mapping
$model_files = @{
    "small" = "llm/gqa_small.onnx"
    "medium" = "llm/gqa_medium.onnx"
    "large" = "llm/gqa_large.onnx"
    "mha" = "llm/mha_standard.onnx"
}

if (-not $model_files.ContainsKey($Model)) {
    Write-Host "Error: Invalid model '$Model'. Choose: small, medium, large, or mha" -ForegroundColor Red
    exit 1
}

$model_path = $model_files[$Model]

Write-Host ("=" * 80) -ForegroundColor Green
Write-Host "GQA Benchmark" -ForegroundColor Yellow
Write-Host ("=" * 80) -ForegroundColor Green
Write-Host ""
Write-Host "Configuration:" -ForegroundColor Cyan
Write-Host "  Model: $Model ($model_path)" -ForegroundColor White
Write-Host "  Duration: $Duration seconds" -ForegroundColor White
Write-Host "  Benchmark executable: $BENCHMARK_EXE" -ForegroundColor White
Write-Host ""

# Check if benchmark exists
if (-not (Test-Path $BENCHMARK_EXE)) {
    Write-Host "Benchmark executable not found. Building..." -ForegroundColor Yellow
    cmake --build $BUILD_DIR --config RelWithDebInfo --target gqa_benchmark
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Build failed!" -ForegroundColor Red
        exit 1
    }
}

# Setup environment
$ONNXRUNTIME_DLL_DIR = "$env:ONNXRUNTIME_ROOT\build\RelWithDebInfo\RelWithDebInfo"
if (Test-Path "$ONNXRUNTIME_DLL_DIR\onnxruntime.dll") {
    Copy-Item "$ONNXRUNTIME_DLL_DIR\onnxruntime.dll" $TEST_DIR -Force
    Copy-Item "$ONNXRUNTIME_DLL_DIR\onnxruntime_providers_shared.dll" $TEST_DIR -Force -ErrorAction SilentlyContinue
}

# Change to test directory
Push-Location $TEST_DIR

Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "Starting benchmark..." -ForegroundColor Yellow
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host ""

# Run benchmark
Write-Host "Running benchmark..." -ForegroundColor Green
Write-Host ""

& $BENCHMARK_EXE $model_path $Duration

$benchmark_exit = $LASTEXITCODE

Pop-Location

Write-Host ""
Write-Host ("=" * 80) -ForegroundColor Green
if ($benchmark_exit -eq 0) {
    Write-Host "Benchmark completed successfully!" -ForegroundColor Green
} else {
    Write-Host "Benchmark failed!" -ForegroundColor Red
}
Write-Host ("=" * 80) -ForegroundColor Green
Write-Host ""

exit $benchmark_exit




