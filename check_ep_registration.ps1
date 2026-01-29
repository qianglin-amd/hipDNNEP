#!/usr/bin/env pwsh
# hipDNNEP Registration Checker
# Verifies that hipDNN Execution Provider is properly registered

Write-Host ""
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "hipDNNEP Registration Checker" -ForegroundColor Green
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host ""

$TEST_DIR = "C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo\test"
$TEST_EXE = Join-Path $TEST_DIR "hipdnn_ep_tests.exe"

# Setup environment
$ROCM_SDK_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin"
$ROCM_CORE_BIN = "C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_core\lib\llvm\bin"
$env:PATH = "$ROCM_SDK_BIN;$ROCM_CORE_BIN;$env:PATH"
$env:HIP_VISIBLE_DEVICES = "0"

if (-not (Test-Path $TEST_EXE)) {
    Write-Host "[ERROR] Test executable not found. Please build first." -ForegroundColor Red
    Write-Host "  Run: .\run_build.ps1" -ForegroundColor Yellow
    exit 1
}

Write-Host "Method 1: Using C++ Test Binary" -ForegroundColor Yellow
Write-Host ("-" * 80) -ForegroundColor Gray

Push-Location $TEST_DIR
try {
    Write-Host "Running EP registration test..." -ForegroundColor White
    
    & $TEST_EXE --gtest_filter="HipDNNEpLoadTest.RegisterEpLibrary" --gtest_brief=1 2>&1 | 
        ForEach-Object {
            if ($_ -match "OK.*RegisterEpLibrary") {
                Write-Host "  [SUCCESS] hipDNN EP is registered!" -ForegroundColor Green
            } elseif ($_ -match "FAILED.*RegisterEpLibrary") {
                Write-Host "  [FAILED] hipDNN EP registration failed" -ForegroundColor Red
            }
            $_
        } | Select-Object -Last 5
    
    Write-Host ""
    Write-Host "Getting EP devices..." -ForegroundColor White
    
    & $TEST_EXE --gtest_filter="HipDNNEpLoadTest.GetEpDevices" --gtest_brief=1 2>&1 |
        ForEach-Object {
            if ($_ -match "Found (\d+) EP devices") {
                Write-Host "  [INFO] Found $($matches[1]) EP devices" -ForegroundColor Cyan
            } elseif ($_ -match "Found EP device: (.+)") {
                Write-Host "    - $($matches[1])" -ForegroundColor White
            }
            $_
        } | Select-Object -Last 8
    
} finally {
    Pop-Location
}

Write-Host ""
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "Summary" -ForegroundColor Green
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host ""
Write-Host "Status Check:" -ForegroundColor Yellow
Write-Host "  If you see '[SUCCESS]' above, hipDNN EP is properly registered" -ForegroundColor White
Write-Host ""
Write-Host "Expected Devices:" -ForegroundColor Yellow
Write-Host "  1. CPUExecutionProvider (always available)" -ForegroundColor White
Write-Host "  2. HipDNN (your AMD GPU)" -ForegroundColor White
Write-Host ""
Write-Host "Additional Verification Methods:" -ForegroundColor Yellow
Write-Host "  - Python: python check_ep_python.py" -ForegroundColor Cyan
Write-Host "  - Full test: .\run_tests.ps1 -TestFilter '*Load*'" -ForegroundColor Cyan
Write-Host ""

