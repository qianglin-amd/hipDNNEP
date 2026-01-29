#!/usr/bin/env pwsh
# Copyright (c) 2026, hipDNN EP Authors. All rights reserved.
# Licensed under the MIT License.

<#
.SYNOPSIS
    Monitor AMD GPU metrics during benchmark execution

.DESCRIPTION
    This script monitors GPU usage, memory, temperature, and power
    while the benchmark is running.

.PARAMETER Duration
    Duration in seconds to monitor (default: 30)

.PARAMETER Interval
    Sampling interval in seconds (default: 1)
#>

param(
    [int]$Duration = 30,
    [double]$Interval = 1.0
)

$ErrorActionPreference = "Continue"

Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "AMD GPU Monitoring" -ForegroundColor Yellow
Write-Host ("=" * 80) -ForegroundColor Cyan

# Find rocm-smi
$ROCM_SMI = $null
$possible_paths = @(
    "C:\Program Files\AMD\ROCm\6.4\bin\rocm-smi.exe",
    "$env:HIP_PATH\bin\rocm-smi.exe",
    "rocm-smi.exe"
)

foreach ($path in $possible_paths) {
    if (Test-Path $path) {
        $ROCM_SMI = $path
        break
    }
}

if (-not $ROCM_SMI) {
    try {
        $ROCM_SMI = (Get-Command rocm-smi -ErrorAction Stop).Source
    } catch {
        Write-Host "Warning: rocm-smi not found. GPU monitoring limited." -ForegroundColor Yellow
    }
}

if ($ROCM_SMI) {
    Write-Host "Using rocm-smi: $ROCM_SMI" -ForegroundColor Green
} else {
    Write-Host "rocm-smi not available - using basic monitoring only" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Monitoring for $Duration seconds (interval: $Interval s)" -ForegroundColor Cyan
Write-Host ("=" * 80) -ForegroundColor Gray
Write-Host ""

# Data collection arrays
$timestamps = @()
$gpu_usage = @()
$mem_usage = @()
$temperatures = @()
$power_usage = @()

# Header
Write-Host ("{0,-8} {1,-12} {2,-12} {3,-12} {4,-12}" -f "Time", "GPU Usage", "Memory", "Temp", "Power") -ForegroundColor Yellow
Write-Host ("{0,-8} {1,-12} {2,-12} {3,-12} {4,-12}" -f "(s)", "(%)", "(MB)", "(°C)", "(W)") -ForegroundColor Gray
Write-Host ("-" * 80) -ForegroundColor Gray

$start_time = Get-Date
$iteration = 0

while ($true) {
    $current_time = Get-Date
    $elapsed = ($current_time - $start_time).TotalSeconds
    
    if ($elapsed -ge $Duration) {
        break
    }
    
    $gpu_util = "N/A"
    $mem_used = "N/A"
    $temp = "N/A"
    $power = "N/A"
    
    if ($ROCM_SMI) {
        try {
            # Get GPU metrics
            $output = & $ROCM_SMI --showuse --showmeminfo vram --showtemp --showpower 2>$null
            
            if ($output) {
                # Parse GPU usage
                $use_match = $output | Select-String "GPU use.*?(\d+)\s*%"
                if ($use_match) {
                    $gpu_util = $use_match.Matches[0].Groups[1].Value
                }
                
                # Parse memory usage
                $mem_match = $output | Select-String "VRAM Total Used Memory.*?:\s*(\d+)"
                if ($mem_match) {
                    $mem_mb = [int]$mem_match.Matches[0].Groups[1].Value / 1024 / 1024
                    $mem_used = [math]::Round($mem_mb, 1)
                }
                
                # Parse temperature
                $temp_match = $output | Select-String "Temperature.*?:\s*(\d+\.?\d*)"
                if ($temp_match) {
                    $temp = $temp_match.Matches[0].Groups[1].Value
                }
                
                # Parse power
                $power_match = $output | Select-String "Average Graphics Package Power.*?:\s*(\d+\.?\d*)"
                if ($power_match) {
                    $power = $power_match.Matches[0].Groups[1].Value
                }
            }
        } catch {
            # Silently continue if rocm-smi fails
        }
    }
    
    # Store data
    $timestamps += $elapsed
    if ($gpu_util -ne "N/A") { $gpu_usage += [double]$gpu_util }
    if ($mem_used -ne "N/A") { $mem_usage += [double]$mem_used }
    if ($temp -ne "N/A") { $temperatures += [double]$temp }
    if ($power -ne "N/A") { $power_usage += [double]$power }
    
    # Print current values
    Write-Host ("{0,-8:F1} {1,-12} {2,-12} {3,-12} {4,-12}" -f $elapsed, $gpu_util, $mem_used, $temp, $power)
    
    $iteration++
    
    # Sleep
    Start-Sleep -Seconds $Interval
}

Write-Host ""
Write-Host ("=" * 80) -ForegroundColor Cyan
Write-Host "Monitoring Summary" -ForegroundColor Yellow
Write-Host ("=" * 80) -ForegroundColor Cyan

# Calculate statistics
if ($gpu_usage.Count -gt 0) {
    $avg_gpu = ($gpu_usage | Measure-Object -Average).Average
    $max_gpu = ($gpu_usage | Measure-Object -Maximum).Maximum
    Write-Host "GPU Usage:"
    Write-Host ("  Average: {0:F1}%" -f $avg_gpu) -ForegroundColor White
    Write-Host ("  Maximum: {0:F1}%" -f $max_gpu) -ForegroundColor White
}

if ($mem_usage.Count -gt 0) {
    $avg_mem = ($mem_usage | Measure-Object -Average).Average
    $max_mem = ($mem_usage | Measure-Object -Maximum).Maximum
    Write-Host "Memory Usage:"
    Write-Host ("  Average: {0:F1} MB" -f $avg_mem) -ForegroundColor White
    Write-Host ("  Maximum: {0:F1} MB" -f $max_mem) -ForegroundColor White
}

if ($temperatures.Count -gt 0) {
    $avg_temp = ($temperatures | Measure-Object -Average).Average
    $max_temp = ($temperatures | Measure-Object -Maximum).Maximum
    Write-Host "Temperature:"
    Write-Host ("  Average: {0:F1}°C" -f $avg_temp) -ForegroundColor White
    Write-Host ("  Maximum: {0:F1}°C" -f $max_temp) -ForegroundColor White
}

if ($power_usage.Count -gt 0) {
    $avg_power = ($power_usage | Measure-Object -Average).Average
    $max_power = ($power_usage | Measure-Object -Maximum).Maximum
    Write-Host "Power Usage:"
    Write-Host ("  Average: {0:F1} W" -f $avg_power) -ForegroundColor White
    Write-Host ("  Maximum: {0:F1} W" -f $max_power) -ForegroundColor White
}

Write-Host ("=" * 80) -ForegroundColor Cyan







