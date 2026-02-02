# Run fused attention benchmark for 30 seconds

$duration = 30  # seconds
$exe = ".\test\llm\test_fused_attention.exe"

Write-Host "================================================================================================"
Write-Host "Fused Attention Benchmark - 30 Second Test"
Write-Host "================================================================================================"
Write-Host ""

cd C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo

$startTime = Get-Date
$iterations = 0
$totalTime = 0
$minTime = [double]::MaxValue
$maxTime = 0

Write-Host "Running fused attention kernel for $duration seconds..."
Write-Host ""

while (((Get-Date) - $startTime).TotalSeconds -lt $duration) {
    $iterStart = Get-Date
    
    # Run the test (suppress output)
    & $exe | Out-Null
    
    $iterEnd = Get-Date
    $iterTime = ($iterEnd - $iterStart).TotalMilliseconds
    
    $iterations++
    $totalTime += $iterTime
    $minTime = [Math]::Min($minTime, $iterTime)
    $maxTime = [Math]::Max($maxTime, $iterTime)
    
    # Show progress every 10 iterations
    if ($iterations % 10 -eq 0) {
        $elapsed = ((Get-Date) - $startTime).TotalSeconds
        Write-Host "Progress: $iterations iterations, $([Math]::Round($elapsed, 1))s elapsed..."
    }
}

$endTime = Get-Date
$actualDuration = ($endTime - $startTime).TotalSeconds
$avgTime = $totalTime / $iterations

Write-Host ""
Write-Host "================================================================================================"
Write-Host "Benchmark Results"
Write-Host "================================================================================================"
Write-Host ""
Write-Host "Test Duration:       $([Math]::Round($actualDuration, 2)) seconds"
Write-Host "Total Iterations:    $iterations"
Write-Host ""
Write-Host "Latency Statistics:"
Write-Host "  Average:           $([Math]::Round($avgTime, 2)) ms"
Write-Host "  Minimum:           $([Math]::Round($minTime, 2)) ms"
Write-Host "  Maximum:           $([Math]::Round($maxTime, 2)) ms"
Write-Host ""
Write-Host "Throughput:          $([Math]::Round($iterations / $actualDuration, 2)) inferences/sec"
Write-Host ""
Write-Host "================================================================================================"

