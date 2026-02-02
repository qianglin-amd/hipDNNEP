#!/usr/bin/env pwsh
# GPT-OSS GQA Test Runner - Test extracted GPT-OSS-20B GQA layers
# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

param(
    [string]$Layer = "all",
    [double]$Duration = 10.0,
    [switch]$CpuOnly = $false,
    [switch]$ShowHelp = $false
)

function Show-Help {
    Write-Host @"

GPT-OSS GQA Test Runner - Test GPT-OSS-20B GQA Layers
======================================================

Usage: .\run_gpt_oss_gqa_test.ps1 [options]

Options:
  -Layer <number>     Layer to test: 0, 6, 12, 18, 23, or "all" (default: all)
  -Duration <secs>    Test duration per layer in seconds (default: 10.0)
  -CpuOnly           Run on CPU only (for comparison with GPU)
  -ShowHelp          Show this help message

Examples:
  .\run_gpt_oss_gqa_test.ps1                        # Test all 5 layers (10s each)
  .\run_gpt_oss_gqa_test.ps1 -Layer 0              # Test only layer 0
  .\run_gpt_oss_gqa_test.ps1 -Layer 12 -Duration 30  # Test layer 12 for 30s
  .\run_gpt_oss_gqa_test.ps1 -CpuOnly              # CPU-only comparison

Available Layers:
  Layer 0  - First transformer layer (early patterns)
  Layer 6  - Early layer
  Layer 12 - Middle layer
  Layer 18 - Late layer
  Layer 23 - Last transformer layer (late patterns)

Model Characteristics:
  - Hidden dim: 2880 (much larger than test models)
  - Q heads: 64 (vs 32 in gqa_large)
  - KV heads: 8 (same as gqa_large)
  - GQA ratio: 8:1 (vs 4:1 in gqa_large)
  - Real pretrained weights from GPT-OSS-20B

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
$MODEL_DIR = Join-Path $ROOT_DIR "test_models\gpt_oss_20b_gqa_layers"

# Paths for dependencies
$ROCM_SDK_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin"
$ROCM_CORE_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_core\lib\llvm\bin"
$ONNXRUNTIME_BIN = "C:\Users\linqiang\2026-src\onnxruntime\build\Windows\Release"
$HIPDNN_EP_BIN = $BUILD_DIR

Write-Host ""
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "GPT-OSS GQA Test Runner - Testing Real Transformer Layers" -ForegroundColor Green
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

# Check if model directory exists
if (-not (Test-Path $MODEL_DIR)) {
    Write-Host "[ERROR] Model directory not found: $MODEL_DIR" -ForegroundColor Red
    Write-Host ""
    Write-Host "Please extract GQA models first:" -ForegroundColor Yellow
    Write-Host "  python scripts\extract_gqa_from_gpt_oss.py" -ForegroundColor White
    Write-Host ""
    exit 1
}

# Determine which layers to test
$available_layers = @("00", "06", "12", "18", "23")
if ($Layer -eq "all") {
    $layers_to_test = $available_layers
} else {
    $layer_padded = $Layer.ToString().PadLeft(2, '0')
    if ($available_layers -notcontains $layer_padded) {
        Write-Host "[ERROR] Invalid layer: $Layer" -ForegroundColor Red
        Write-Host "Available layers: 0, 6, 12, 18, 23, or 'all'" -ForegroundColor Yellow
        exit 1
    }
    $layers_to_test = @($layer_padded)
}

# Copy required DLLs to test directory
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
    } else {
        Write-Host "[WARNING] DLL not found: $($dll.Src)" -ForegroundColor Yellow
    }
}

Write-Host "Test environment ready." -ForegroundColor Green
Write-Host ""

# Test configuration
$execution_mode = if ($CpuOnly) { "CPU" } else { "GPU (HipDNN EP)" }
Write-Host "Configuration:" -ForegroundColor Cyan
Write-Host "  Execution Mode: $execution_mode"
Write-Host "  Test Duration: $Duration seconds per layer"
Write-Host "  Layers to test: $($layers_to_test.Count)"
Write-Host ""

# Run tests for each layer
$results = @()

foreach ($layer_num in $layers_to_test) {
    $model_file = "gqa_layer_$layer_num.onnx"
    $model_path = Join-Path $MODEL_DIR $model_file
    
    if (-not (Test-Path $model_path)) {
        Write-Host "[ERROR] Model not found: $model_path" -ForegroundColor Red
        continue
    }
    
    Write-Host ("=" * 80) -ForegroundColor Yellow
    Write-Host "Testing Layer $layer_num ($model_file)" -ForegroundColor White
    Write-Host ("=" * 80) -ForegroundColor Yellow
    Write-Host ""
    
    # Change to test directory
    Push-Location $TEST_DIR
    
    try {
        # Run the test
        if ($CpuOnly) {
            # For CPU, we would need to modify the app or use a different approach
            Write-Host "[INFO] CPU-only mode not yet implemented for gqa_test_run" -ForegroundColor Yellow
            Write-Host "[INFO] Running with default (GPU) mode" -ForegroundColor Yellow
        }
        
        $start_time = Get-Date
        & $TEST_EXE $model_path $Duration
        $end_time = Get-Date
        $total_time = ($end_time - $start_time).TotalSeconds
        
        $exit_code = $LASTEXITCODE
        
        if ($exit_code -eq 0) {
            Write-Host ""
            Write-Host "[OK] Layer $layer_num test completed successfully" -ForegroundColor Green
            $results += @{
                Layer = $layer_num
                Status = "PASS"
                Time = $total_time
            }
        } else {
            Write-Host ""
            Write-Host "[FAIL] Layer $layer_num test failed with exit code: $exit_code" -ForegroundColor Red
            $results += @{
                Layer = $layer_num
                Status = "FAIL"
                Time = $total_time
            }
        }
    }
    catch {
        Write-Host "[ERROR] Exception during test: $_" -ForegroundColor Red
        $results += @{
            Layer = $layer_num
            Status = "ERROR"
            Time = 0
        }
    }
    finally {
        Pop-Location
    }
    
    Write-Host ""
}

# Summary
Write-Host ""
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "TEST SUMMARY" -ForegroundColor Green
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host ""

$passed = ($results | Where-Object { $_.Status -eq "PASS" }).Count
$failed = ($results | Where-Object { $_.Status -eq "FAIL" }).Count
$errors = ($results | Where-Object { $_.Status -eq "ERROR" }).Count

Write-Host "Results:" -ForegroundColor Cyan
foreach ($result in $results) {
    $status_color = switch ($result.Status) {
        "PASS" { "Green" }
        "FAIL" { "Red" }
        "ERROR" { "Yellow" }
    }
    Write-Host "  Layer $($result.Layer): " -NoNewline
    Write-Host "$($result.Status) " -ForegroundColor $status_color -NoNewline
    Write-Host "($([math]::Round($result.Time, 2))s)"
}

Write-Host ""
Write-Host "Total: $($results.Count) layers tested" -ForegroundColor Cyan
Write-Host "  Passed: $passed" -ForegroundColor Green
Write-Host "  Failed: $failed" -ForegroundColor Red
Write-Host "  Errors: $errors" -ForegroundColor Yellow
Write-Host ""

if ($failed -eq 0 -and $errors -eq 0) {
    Write-Host "[SUCCESS] All tests passed!" -ForegroundColor Green
    exit 0
} else {
    Write-Host "[FAILURE] Some tests failed or encountered errors" -ForegroundColor Red
    exit 1
}

