# How to Add a New GPU Operation to hipDNN EP

This guide explains the complete process of adding GPU support for a new ONNX operation in the hipDNN Execution Provider.

## Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [Step-by-Step Guide](#step-by-step-guide)
3. [Writing HIP Kernels](#writing-hip-kernels)
4. [Testing and Validation](#testing-and-validation)
5. [Examples](#examples)

---

## Architecture Overview

### Component Hierarchy

```
┌─────────────────────────────────────────────────────────────┐
│                    ONNX Runtime                              │
│  (Calls GetCapability to see which ops EP can handle)       │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                 src/core/ep.cc                               │
│  • IsSupportedXXX() - Check if op is supported              │
│  • GetCapabilityImpl() - Claim supported nodes              │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│               src/core/kernel.cc                             │
│  • Routes ops to appropriate graph (BlasGraph/              │
│    ElementwiseGraph/HipDNNGraph)                            │
│  • BuildAndCompile() - Build the computational graph        │
│  • Execute() - Run the operation                            │
└────────────────────┬────────────────────────────────────────┘
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
   ┌─────────┐ ┌──────────┐ ┌──────────────┐
   │ BLAS    │ │Elementwise││   HipDNN     │
   │ Graph   │ │  Graph   │ │   Graph      │
   └─────────┘ └──────────┘ └──────────────┘
        │            │              │
        │            │              │
        ▼            ▼              ▼
   hipBLAS-LT   HIP Kernels    hipDNN API
```

### Execution Flow

1. **Node Claiming**: EP tells ORT which operations it can handle
2. **Graph Building**: EP builds a computational graph for claimed nodes
3. **Execution**: EP runs the operation on GPU when ORT calls Execute()

---

## Step-by-Step Guide

### 1. Add Support Detection (`src/core/ep.cc`)

First, create a function to check if your operation is supported:

```cpp
// Check if a YourOp node is supported by this EP
static bool IsSupportedYourOp(Ort::ConstNode node) {
  try {
    std::vector<Ort::ConstValueInfo> inputs = node.GetInputs();
    std::vector<Ort::ConstValueInfo> outputs = node.GetOutputs();

    // Check input/output counts
    if (inputs.size() != 2 || outputs.size() != 1) {
      return false;
    }

    // Check data types - we support float and float16
    ONNXTensorElementDataType dtype = GetTensorElementType(inputs[0]);
    if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
        dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      return false;
    }

    // Verify all types match
    if (GetTensorElementType(inputs[1]) != dtype ||
        GetTensorElementType(outputs[0]) != dtype) {
      return false;
    }

    // Check for static shapes (required for most GPU ops)
    auto input_shape = GetTensorShape(inputs[0]);
    auto output_shape = GetTensorShape(outputs[0]);
    if (!input_shape.has_value() || !output_shape.has_value()) {
      return false;
    }

    // Add any op-specific checks here
    // For example, check attributes, shape constraints, etc.

    return true;
  } catch (...) {
    return false;
  }
}
```

### 2. Register the Operation (`src/core/ep.cc`)

Add your operation to the `IsSupportedOp` function:

```cpp
static bool IsSupportedOp(Ort::ConstNode node, bool matmul_supported) {
  std::string op_type = node.GetOperatorType();

  // ... existing ops ...

  // Add your new operation
  if (op_type == "YourOp") {
    return IsSupportedYourOp(node);
  }

  return false;
}
```

### 3. Choose the Right Graph Implementation

Depending on your operation type, route it to the appropriate handler in `src/core/kernel.cc`:

#### Option A: Add to ElementwiseGraph (Simple ops)

For element-wise operations like Add, Mul, Transpose:

```cpp
// In src/core/kernel.cc
if (nodes.size() == 1) {
  std::string op_type = nodes[0].GetOperatorType();
  if (op_type == "Reshape" || op_type == "Transpose" || 
      op_type == "YourOp") {  // Add your op here
    elementwise_graph_ = std::make_unique<ElementwiseGraph>(ort_api_);
    // ...
  }
}
```

#### Option B: Add to BlasGraph (Matrix operations)

For BLAS operations, use hipBLAS-LT directly in `src/blas_graph/blas_graph.cc`.

#### Option C: Create New Graph Type (Complex ops)

For complex operations, create a new graph handler similar to ElementwiseGraph.

---

## Writing HIP Kernels

### 4. Create the HIP Kernel (`src/elementwise_graph/elementwise_kernels.hip`)

HIP kernels are written in C++ with GPU-specific extensions:

```cpp
// Example: Element-wise Add kernel
template<typename T>
__global__ void add_kernel(
    const T* input_a,
    const T* input_b,
    T* output,
    int64_t num_elements) {
  
  // Calculate global thread index
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  
  // Bounds check
  if (idx >= num_elements) return;

  // Perform the operation
  output[idx] = input_a[idx] + input_b[idx];
}
```

#### Key HIP Kernel Concepts:

**Thread Indexing:**
- `threadIdx.x`: Thread index within a block (0-255 typically)
- `blockIdx.x`: Block index within the grid (0-N)
- `blockDim.x`: Number of threads per block (usually 256)
- **Global index**: `blockIdx.x * blockDim.x + threadIdx.x`

**Memory Spaces:**
- `__global__`: Kernel function (called from CPU, runs on GPU)
- `__device__`: GPU-only function
- `__shared__`: Shared memory within a block (fast, limited size)

**Example with Shared Memory:**

```cpp
// Parallel reduction example (useful for Sum, Max, etc.)
template<typename T>
__global__ void reduce_sum_kernel(
    const T* input,
    T* output,
    int64_t num_elements) {
  
  __shared__ float shared_data[256];
  
  int tid = threadIdx.x;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  
  // Load data into shared memory
  shared_data[tid] = (idx < num_elements) ? input[idx] : 0.0f;
  __syncthreads();
  
  // Parallel reduction in shared memory
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shared_data[tid] += shared_data[tid + stride];
    }
    __syncthreads();
  }
  
  // Write result
  if (tid == 0) {
    output[blockIdx.x] = shared_data[0];
  }
}
```

### 5. Create Kernel Launcher (`src/elementwise_graph/elementwise_kernels.hip`)

Add a C-style launcher function for calling from C++ code:

```cpp
extern "C" {

void launch_add_f32(
    const float* input_a,
    const float* input_b,
    float* output,
    int64_t num_elements,
    hipStream_t stream) {
  
  // Calculate grid dimensions
  int threads = 256;  // Threads per block
  int blocks = (num_elements + threads - 1) / threads;
  
  // Launch kernel
  add_kernel<float><<<blocks, threads, 0, stream>>>(
      input_a, input_b, output, num_elements);
}

} // extern "C"
```

**Grid/Block Sizing Guidelines:**
- **Threads per block**: Usually 256 or 512 (must be multiple of 32)
- **Blocks**: Enough to cover all data: `(total_elements + threads - 1) / threads`
- **Stream**: Use `nullptr` for default stream or pass custom stream

### 6. Implement the Operation (`src/elementwise_graph/elementwise_graph.cc`)

#### Add to OpType enum:

```cpp
enum class OpType {
  Unknown,
  Reshape,
  Transpose,
  YourOp  // Add your op
};
```

#### Parse in Build():

```cpp
OrtStatus* Build(...) {
  // ...
  if (op_type_str == "YourOp") {
    op_type_ = OpType::YourOp;
    // Extract attributes if needed
    your_op_param_ = GetIntAttrOrDefault(node, "param_name", default_value);
  }
  // ...
}
```

#### Implement Execute:

```cpp
OrtStatus* ExecuteYourOp(Ort::KernelContext& context) {
  // Get inputs
  Ort::ConstValue input_a = context.GetInput(0);
  Ort::ConstValue input_b = context.GetInput(1);
  const void* data_a = input_a.GetTensorRawData();
  const void* data_b = input_b.GetTensorRawData();

  // Allocate output
  Ort::UnownedValue output = context.GetOutput(0, output_shape_);
  void* output_data = output.GetTensorMutableRawData();

  // Calculate size
  size_t num_elements = 1;
  for (auto d : output_shape_) num_elements *= d;

  // Call GPU kernel
  if (!is_float16_) {
    launch_add_f32(
        static_cast<const float*>(data_a),
        static_cast<const float*>(data_b),
        static_cast<float*>(output_data),
        num_elements,
        nullptr);  // Use default stream

    // Check for errors
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                   "YourOp kernel failed: " << hipGetErrorString(err));
    }

    // Wait for completion (optional, for debugging)
    err = hipDeviceSynchronize();
    if (err != hipSuccess) {
      RETURN_ERROR(ort_api_, ORT_EP_FAIL,
                   "hipDeviceSynchronize failed: " << hipGetErrorString(err));
    }

    return nullptr;
  }

  // CPU fallback for unsupported types
  return ExecuteYourOpCPU(data_a, data_b, output_data, num_elements);
}
```

### 7. Add Forward Declarations

In `src/elementwise_graph/elementwise_graph.cc`, declare your launcher:

```cpp
extern "C" {
void launch_add_f32(
    const float* input_a,
    const float* input_b,
    float* output,
    int64_t num_elements,
    hipStream_t stream);
}
```

---

## Testing and Validation

### 8. Build the Project

Make sure GPU architecture is set correctly:

```bash
.\run_build.ps1
```

Verify in `run_build.ps1` that `-DCMAKE_HIP_ARCHITECTURES=gfx1152` is set.

### 9. Test Your Operation

Create a simple ONNX model with your operation:

```python
import onnx
import numpy as np
from onnx import helper, TensorProto

# Create a simple model with your op
input_a = helper.make_tensor_value_info('input_a', TensorProto.FLOAT, [2, 3, 4])
input_b = helper.make_tensor_value_info('input_b', TensorProto.FLOAT, [2, 3, 4])
output = helper.make_tensor_value_info('output', TensorProto.FLOAT, [2, 3, 4])

node = helper.make_node(
    'YourOp',
    inputs=['input_a', 'input_b'],
    outputs=['output'],
    # Add attributes if needed
)

graph = helper.make_graph([node], 'test_yourop', [input_a, input_b], [output])
model = helper.make_model(graph)
onnx.save(model, 'test_yourop.onnx')
```

### 10. Run Accuracy Test

Use the accuracy test framework to verify GPU vs CPU outputs match:

```cpp
// In test/llm/accuracy_gqa.cc or create similar test
// Compare GPU output vs CPU output using L2 norm
```

### 11. Check for Common Issues

**Kernel Launch Errors:**
- Check `hipGetLastError()` immediately after kernel launch
- Use `hipDeviceSynchronize()` to wait for kernel completion
- Common errors:
  - "invalid device function" → wrong GPU architecture
  - "launch out of resources" → too much shared memory requested
  - "invalid configuration" → invalid block/grid dimensions

**Memory Issues:**
- Verify all pointers are device pointers (on GPU)
- Use `hipMemcpy(..., hipMemcpyDeviceToDevice)` for GPU-to-GPU
- Don't dereference device pointers on CPU

**Performance Issues:**
- Profile with rocprof or hipprof
- Check for CPU-GPU memory transfers (should be minimal)
- Ensure thread block size is optimal (usually 256)

---

## Examples

### Example 1: Simple Element-wise Operation (Add)

**Complete implementation of Add operation:**

```cpp
// 1. Support check (ep.cc)
static bool IsSupportedAdd(Ort::ConstNode node) {
  std::vector<Ort::ConstValueInfo> inputs = node.GetInputs();
  std::vector<Ort::ConstValueInfo> outputs = node.GetOutputs();
  
  if (inputs.size() != 2 || outputs.size() != 1) return false;
  
  ONNXTensorElementDataType dtype = GetTensorElementType(inputs[0]);
  return (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) &&
         (GetTensorElementType(inputs[1]) == dtype) &&
         (GetTensorElementType(outputs[0]) == dtype);
}

// 2. HIP kernel (elementwise_kernels.hip)
template<typename T>
__global__ void add_kernel(const T* a, const T* b, T* out, int64_t n) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = a[idx] + b[idx];
  }
}

extern "C" {
void launch_add_f32(const float* a, const float* b, float* out, 
                    int64_t n, hipStream_t stream) {
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  add_kernel<float><<<blocks, threads, 0, stream>>>(a, b, out, n);
}
}

// 3. Execute implementation (elementwise_graph.cc)
OrtStatus* ExecuteAdd(Ort::KernelContext& context) {
  Ort::ConstValue input_a = context.GetInput(0);
  Ort::ConstValue input_b = context.GetInput(1);
  Ort::UnownedValue output = context.GetOutput(0, output_shape_);
  
  size_t n = 1;
  for (auto d : output_shape_) n *= d;
  
  launch_add_f32(
      input_a.GetTensorData<float>(),
      input_b.GetTensorData<float>(),
      output.GetTensorMutableData<float>(),
      n, nullptr);
  
  return nullptr;
}
```

### Example 2: Operation with Attributes (Pad)

```cpp
// Parse attributes in Build()
if (op_type_str == "Pad") {
  op_type_ = OpType::Pad;
  pad_mode_ = GetStringAttrOrDefault(node, "mode", "constant");
  pad_value_ = GetFloatAttrOrDefault(node, "value", 0.0f);
}

// Use in kernel
__global__ void pad_kernel(const float* input, float* output,
                          int64_t* input_dims, int64_t* output_dims,
                          int64_t* pads, float pad_value, int64_t n) {
  int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  
  // Calculate output coordinates
  // Check if within padded region
  // If padding: output[idx] = pad_value
  // If data: output[idx] = input[corresponding_input_idx]
}
```

### Example 3: Reduction Operation (Sum along axis)

```cpp
// Parallel reduction with shared memory
template<typename T>
__global__ void reduce_sum_axis_kernel(
    const T* input, T* output,
    int64_t outer_size, int64_t reduce_size, int64_t inner_size) {
  
  __shared__ float sdata[256];
  
  int outer_idx = blockIdx.y;
  int inner_idx = blockIdx.x;
  int tid = threadIdx.x;
  
  float sum = 0.0f;
  for (int i = tid; i < reduce_size; i += blockDim.x) {
    int64_t idx = outer_idx * reduce_size * inner_size + 
                  i * inner_size + inner_idx;
    sum += input[idx];
  }
  
  sdata[tid] = sum;
  __syncthreads();
  
  // Reduction in shared memory
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }
  
  if (tid == 0) {
    output[outer_idx * inner_size + inner_idx] = sdata[0];
  }
}
```

---

## Best Practices

### Performance Optimization

1. **Coalesce Memory Access**: Access consecutive memory addresses in consecutive threads
   ```cpp
   // Good: Coalesced
   output[idx] = input[idx];
   
   // Bad: Strided (slow)
   output[idx] = input[idx * stride];
   ```

2. **Use Shared Memory**: For data reuse within a block
   ```cpp
   __shared__ float tile[16][16];
   tile[threadIdx.y][threadIdx.x] = input[idx];
   __syncthreads();
   ```

3. **Minimize Divergence**: Avoid branches where different threads take different paths
   ```cpp
   // Good: No divergence
   float value = input[idx];
   output[idx] = value * value;
   
   // Bad: Divergent branches
   if (idx % 2 == 0) {
     // Half threads take this path
   } else {
     // Other half take this path
   }
   ```

4. **Occupancy**: Aim for high GPU utilization
   - Use 256 threads per block (good balance)
   - Minimize register usage
   - Limit shared memory usage

### Debugging Tips

1. **Print from Kernel** (for debugging only):
   ```cpp
   if (idx == 0) {
     printf("Debug: value = %f\n", some_value);
   }
   ```

2. **Check Errors**:
   ```cpp
   hipError_t err = hipGetLastError();
   if (err != hipSuccess) {
     printf("Error: %s\n", hipGetErrorString(err));
   }
   ```

3. **Use rocgdb**: HIP debugger for stepping through kernels

4. **Profile**: Use rocprof to identify bottlenecks

---

## Checklist

When adding a new GPU operation:

- [ ] Add `IsSupportedYourOp()` function in `src/core/ep.cc`
- [ ] Register operation in `IsSupportedOp()` in `src/core/ep.cc`
- [ ] Route operation in `src/core/kernel.cc`
- [ ] Write HIP kernel in `src/elementwise_graph/elementwise_kernels.hip`
- [ ] Add kernel launcher (extern "C")
- [ ] Add OpType enum value
- [ ] Implement `Build()` to parse attributes
- [ ] Implement `Execute()` to call kernel
- [ ] Add forward declaration of launcher
- [ ] Build with correct GPU architecture flag
- [ ] Test with simple ONNX model
- [ ] Verify accuracy with GPU vs CPU comparison
- [ ] Check performance (should be faster than CPU)
- [ ] Handle float16 if needed
- [ ] Add CPU fallback for unsupported cases
- [ ] Document the operation

---

## Summary

Adding a new GPU operation involves:

1. **Detection**: Tell ONNX Runtime which ops you support (`IsSupportedXXX`)
2. **Routing**: Direct the op to the right graph handler (`kernel.cc`)
3. **Implementation**: Write the HIP kernel and launcher
4. **Integration**: Connect kernel to ElementwiseGraph or create new graph
5. **Testing**: Verify correctness and performance

The key is understanding the data flow:
```
ONNX Model → EP Claims Node → Build Graph → Execute Kernel on GPU
```

For reference, see the implementations of `Softmax`, `Mul`, `Transpose`, `Tile`, and `Concat` in the codebase!

