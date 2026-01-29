#!/usr/bin/env pwsh
# hipDNNEP Build Script
# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

param(
    [switch]$Clean = $false,
    [switch]$TestsOnly = $false,
    [switch]$ShowHelp = $false
)

function Show-Help {
    Write-Host @"

hipDNNEP Build Script
=====================

Usage: .\run_build.ps1 [options]

Options:
  -Clean       Clean build directory before building
  -TestsOnly   Build only the test executable
  -ShowHelp    Show this help message

Examples:
  .\run_build.ps1              # Build everything
  .\run_build.ps1 -Clean       # Clean build
  .\run_build.ps1 -TestsOnly   # Build only tests

"@
    exit 0
}

if ($ShowHelp) {
    Show-Help
}

$ROOT_DIR = $PSScriptRoot
$BUILD_DIR = "C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo"

Write-Host ""
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "hipDNNEP Build Script" -ForegroundColor Green
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host ""

# Setup environment
$ROCM_CORE_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_core\lib\llvm\bin"
$WINDOWS_SDK_BIN = "C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64"
$env:PATH = "$ROCM_CORE_BIN;$WINDOWS_SDK_BIN;$env:PATH"
$env:HIP_PATH = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel"

Write-Host "Build Configuration:" -ForegroundColor Yellow
Write-Host "  Source directory: $ROOT_DIR" -ForegroundColor White
Write-Host "  Build directory: $BUILD_DIR" -ForegroundColor White
Write-Host "  Build type: RelWithDebInfo" -ForegroundColor White
Write-Host ""

# Clean if requested
if ($Clean) {
    Write-Host "Cleaning build directory..." -ForegroundColor Yellow
    if (Test-Path $BUILD_DIR) {
        Remove-Item -Recurse -Force $BUILD_DIR -ErrorAction SilentlyContinue
        Write-Host "  [OK] Build directory cleaned" -ForegroundColor Green
    } else {
        Write-Host "  [INFO] Build directory does not exist" -ForegroundColor White
    }
    Write-Host ""
}

# Configure (if not building tests only or if clean)
if (-not $TestsOnly -or $Clean -or -not (Test-Path $BUILD_DIR)) {
    Write-Host "Configuring CMake..." -ForegroundColor Yellow
    
    Push-Location $ROOT_DIR
    try {
        $config_args = @(
            "--preset", "Windows-RelWithDebInfo",
            "-DONNXRUNTIME_LIB_DIR=C:/Users/linqiang/2026-src/onnxruntime/build/Windows/Release",
            "-DCMAKE_HIP_ARCHITECTURES=gfx1152"
        )
        
        & cmake @config_args 2>&1 | Out-Host
        
        if ($LASTEXITCODE -ne 0) {
            Write-Host ""
            Write-Host "[ERROR] CMake configuration failed" -ForegroundColor Red
            exit 1
        }
        
        Write-Host "  [OK] Configuration complete" -ForegroundColor Green
        Write-Host ""
    } finally {
        Pop-Location
    }
}

# Build
Write-Host "Building..." -ForegroundColor Yellow

Push-Location $ROOT_DIR
try {
    if ($TestsOnly) {
        Write-Host "  Building tests only..." -ForegroundColor White
        $target = "hipdnn_ep_tests"
    } else {
        Write-Host "  Building all targets..." -ForegroundColor White
        $target = "all"
    }
    
    $build_args = @(
        "--build", "--preset", "Windows-RelWithDebInfo",
        "--target", $target
    )
    
    $start_time = Get-Date
    & cmake @build_args 2>&1 | Out-Host
    $end_time = Get-Date
    
    $exit_code = $LASTEXITCODE
    $duration = ($end_time - $start_time).TotalSeconds
    
    Write-Host ""
    
    if ($exit_code -eq 0) {
        Write-Host ("=" * 80) -ForegroundColor Green
        Write-Host "BUILD SUCCESSFUL" -ForegroundColor Green
        Write-Host ("=" * 80) -ForegroundColor Green
        Write-Host ""
        Write-Host "Build time: $([math]::Round($duration, 2)) seconds" -ForegroundColor White
        Write-Host ""
        
        Write-Host "Build artifacts:" -ForegroundColor Yellow
        
        # Check for main DLL
        $dll_path = Join-Path $BUILD_DIR "hipdnn_ep.dll"
        if (Test-Path $dll_path) {
            $dll_size = (Get-Item $dll_path).Length / 1KB
            Write-Host "  [OK] hipdnn_ep.dll ($([math]::Round($dll_size, 2)) KB)" -ForegroundColor Green
        }
        
        # Check for test executable
        $test_exe = Join-Path $BUILD_DIR "test\hipdnn_ep_tests.exe"
        if (Test-Path $test_exe) {
            $test_size = (Get-Item $test_exe).Length / 1KB
            Write-Host "  [OK] hipdnn_ep_tests.exe ($([math]::Round($test_size, 2)) KB)" -ForegroundColor Green
        }
        
        Write-Host ""
        Write-Host "Next steps:" -ForegroundColor Yellow
        Write-Host "  - Run quick demo: .\run_demo.ps1" -ForegroundColor White
        Write-Host "  - Run all tests: .\run_tests.ps1" -ForegroundColor White
        Write-Host "  - See BUILD_SUMMARY.md for details" -ForegroundColor White
        Write-Host ""
        
    } else {
        Write-Host ("=" * 80) -ForegroundColor Red
        Write-Host "BUILD FAILED" -ForegroundColor Red
        Write-Host ("=" * 80) -ForegroundColor Red
        Write-Host ""
        Write-Host "Please check the error messages above." -ForegroundColor Yellow
        Write-Host ""
        exit 1
    }
    
} finally {
    Pop-Location
}

