# GQA Benchmark Debugging Guide

## Setup Complete ✓

The benchmark has been modified for easy debugging with the following changes:
1. Debug output added at key execution points
2. Warmup reduced to 1 iteration
3. Launch configuration created in `.vscode/launch.json`
4. Duration set to 0.1 seconds (~1-2 iterations)

## Suggested Breakpoints

The code now has strategic debug points marked. Set breakpoints at these locations:

### Breakpoint Locations:

1. **Line 238** - Before benchmark initialization
   - Location: `GQABenchmark benchmark(model_path);`
   - Purpose: Step into the constructor to see initialization

2. **Line 244** - After initialization, before warmup
   - Location: After `benchmark` object is created
   - Purpose: Inspect the initialized benchmark object

3. **Line 250** - Before main benchmark run
   - Location: Before `benchmark.RunBenchmark(duration)`
   - Purpose: Step into the benchmark execution

4. **Line 253** - After benchmark, before results
   - Location: After benchmark completes
   - Purpose: Inspect the results object

5. **Line 91** - Inside RunSingleInference()
   - Location: `auto memory_info = Ort::MemoryInfo::CreateCpu(...)`
   - Purpose: Step through the inference execution

## How to Debug

### Method 1: Using Cursor/VS Code Debugger (Recommended)

1. **Open the file**: `test/llm/benchmark_gqa.cc`

2. **Set breakpoints**:
   - Click in the left gutter next to line numbers to set breakpoints
   - Suggested lines: 238, 244, 250, 253, 91

3. **Start debugging**:
   - Press `F5` or click "Run and Debug" in the sidebar
   - Select "Debug GQA Benchmark (1 iteration)"

4. **Debug controls**:
   - `F5` - Continue to next breakpoint
   - `F10` - Step over (execute current line)
   - `F11` - Step into (enter function)
   - `Shift+F11` - Step out (exit function)
   - `Ctrl+Shift+F5` - Restart
   - `Shift+F5` - Stop

5. **Inspect variables**:
   - Hover over variables to see values
   - Use the "Variables" panel on the left
   - Use the "Watch" panel to monitor specific expressions

### Method 2: Command Line with WinDbg/CDB

If you prefer command-line debugging:

```powershell
cd C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo\test
cdb -c "g" gqa_benchmark.exe llm/gqa_medium.onnx 0.1
```

## Debug Output

The modified code now prints debug messages at each step:

```
[DEBUG] Creating GQABenchmark object...
[DEBUG] Benchmark initialized, starting warmup...
[DEBUG] Warmup complete, starting benchmark run...
[DEBUG] RunSingleInference: Creating memory info...
[DEBUG] RunSingleInference: Creating input tensor...
[DEBUG] RunSingleInference: Running inference session...
[DEBUG] RunSingleInference: Inference complete.
[DEBUG] Benchmark complete, printing results...
```

## Key Variables to Watch

When debugging, pay attention to these variables:

### In main():
- `model_path` - Path to the ONNX model
- `duration` - Benchmark duration (should be 0.1 for debugging)
- `results` - Benchmark results structure

### In GQABenchmark constructor:
- `env_` - ORT environment
- `session_` - ORT inference session
- `input_shape_` - Shape of input tensor
- `input_size_` - Total number of elements

### In RunSingleInference():
- `input_tensor` - Input tensor value
- `output_tensors` - Output from inference
- `memory_info` - Memory allocation info

## Execution Flow

1. **main()** - Entry point
2. **GQABenchmark()** constructor:
   - Initialize ORT API
   - Create environment
   - Register HipDNN EP
   - Create session
   - Prepare input data
3. **RunWarmup()** - 1 warmup iteration
4. **RunBenchmark()** - Main benchmark loop
   - Calls **RunSingleInference()** repeatedly
   - Measures timing
5. **PrintResults()** - Display results

## Common Issues to Watch For

1. **EP Registration Failure**: Check line 39 in constructor
2. **Model Loading Failure**: Check line 51 in constructor
3. **Inference Failure**: Check line 97 in RunSingleInference()
4. **Memory Issues**: Watch input_data_ allocation in constructor

## Quick Test Run

To quickly test without debugging:

```powershell
cd C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo\test
.\llm\gqa_benchmark.exe llm/gqa_medium.onnx 0.1
```

Expected output should show debug messages and complete successfully.

