# hipDNN EP Build Flow and Architecture Analysis

## Overview

The hipDNN Execution Provider (EP) is built as a **shared library** (`hipdnn_ep.dll` on Windows) that can be dynamically loaded by ONNXRuntime at runtime. This document provides a comprehensive analysis of the build system, source code organization, and execution workflow.

---

## 1. Build Flow: How `hipdnn_ep.dll` is Generated

### Entry Point: Root CMakeLists.txt

**File:** `C:\Users\linqiang\2026-src\hipDNNEP\CMakeLists.txt` (line 110)

```cmake
# Main library (sources added via subdirectories)
add_library(hipdnn_ep SHARED)
```

This single line creates the **shared library target** that will become `hipdnn_ep.dll`.

### Build Configuration Steps

#### Step 1: Project Setup (Lines 4-10)
```cmake
cmake_minimum_required(VERSION 3.20)
project(hipdnn_ep LANGUAGES C CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
```

- **Languages:** C, C++, and HIP (for GPU code)
- **Standard:** C++17 required
- **PIC:** Position Independent Code enabled for shared library

#### Step 2: Dependency Discovery (Lines 63-100)

```cmake
# 1. TheRock (HIP SDK)
set(THEROCK_DIST "$ENV{THEROCK_DIST}")
list(APPEND CMAKE_PREFIX_PATH "${THEROCK_DIST}/lib/cmake")
find_package(hip REQUIRED CONFIG)

# 2. hipDNN (optional on Windows)
find_package(hipdnn_frontend CONFIG)
find_package(hipdnn_backend CONFIG)
if(hipdnn_frontend_FOUND AND hipdnn_backend_FOUND)
  set(HIPDNN_FOUND TRUE)
endif()

# 3. hipBLAS-LT (optional)
find_package(hipblaslt CONFIG)

# 4. ONNXRuntime (headers only)
set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT}/include/onnxruntime/core/session")
```

**Dependency Status on Your System:**
| Dependency | Status | Impact |
|------------|--------|--------|
| HIP | ✅ Required (found) | GPU runtime |
| hipDNN | ❌ Not available (Windows) | Conv2D disabled |
| hipBLAS-LT | ✅ Optional (found) | MatMul/Gemm enabled |
| ONNXRuntime | ✅ Required (found) | EP framework |

#### Step 3: Source Compilation (Lines 142-145)

```cmake
# Include subdirectories for modular source/config management
add_subdirectory(include)
add_subdirectory(src)
add_subdirectory(tools)
```

This triggers a **cascade of CMake includes** that add source files to the `hipdnn_ep` target.

#### Step 4: Linking Dependencies (Lines 120-139)

```cmake
target_link_libraries(hipdnn_ep
  PRIVATE
    hip::host                    # Always linked
)

# Conditional linking based on what was found:
if(HIPDNN_FOUND)
  target_link_libraries(hipdnn_ep PRIVATE hipdnn_frontend hipdnn_backend)
  target_compile_definitions(hipdnn_ep PRIVATE HIPDNN_EP_HAS_HIPDNN=1)
else()
  target_compile_definitions(hipdnn_ep PRIVATE HIPDNN_EP_HAS_HIPDNN=0)
endif()

if(hipblaslt_FOUND)
  target_link_libraries(hipdnn_ep PRIVATE roc::hipblaslt)
  target_compile_definitions(hipdnn_ep PRIVATE HIPDNN_EP_HAS_HIPBLASLT=1)
else()
  target_compile_definitions(hipdnn_ep PRIVATE HIPDNN_EP_HAS_HIPBLASLT=0)
endif()
```

**Your Build Configuration:**
```
HIPDNN_EP_HAS_HIPDNN=0       # Disabled (not available)
HIPDNN_EP_HAS_HIPBLASLT=1    # Enabled (available)
```

#### Step 5: Symbol Export (Lines 147-156)

```cmake
target_compile_definitions(hipdnn_ep PRIVATE HIPDNN_EP_EXPORTS)
```

This macro enables DLL export on Windows via `__declspec(dllexport)` in `hipdnn_ep_exports.cc`.

### Source File Cascade

When `add_subdirectory(src)` is called, it triggers this sequence:

```
src/CMakeLists.txt (line 6-19)
  ├─> add_subdirectory(utils)
  │   └─> src/utils/CMakeLists.txt
  │       └─> target_sources(hipdnn_ep PRIVATE ep_utils.cc)
  │
  ├─> add_subdirectory(core)
  │   └─> src/core/CMakeLists.txt
  │       └─> target_sources(hipdnn_ep PRIVATE
  │             ep.cc, ep_allocator.cc, ep_data_transfer.cc,
  │             ep_factory.cc, hipdnn_ep_exports.cc,
  │             kernel.cc, node_compute_info.cc)
  │
  ├─> if(HIPDNN_FOUND) add_subdirectory(hipdnn_graph)  ← SKIPPED on Windows
  │
  └─> if(hipblaslt_FOUND) add_subdirectory(blas_graph)
      └─> src/blas_graph/CMakeLists.txt
          └─> target_sources(hipdnn_ep PRIVATE blas_graph.cc)
```

**Result:** All these `.cc` files are compiled and linked into `hipdnn_ep.dll`.

---

## 2. Source Code Organization

### Directory Structure

```
C:\Users\linqiang\2026-src\hipDNNEP\
│
├─ CMakeLists.txt                 # Root build configuration
├─ README.md                      # Project documentation
│
├─ include\hipdnn_ep\             # Public headers
│  ├─ core\                       # Core EP interfaces
│  │  ├─ ort_api.h                # ORT API wrappers
│  │  ├─ ep.h                     # HipDNNEp class
│  │  ├─ ep_factory.h             # Factory pattern
│  │  ├─ kernel.h                 # Kernel abstraction
│  │  ├─ ep_allocator.h           # Memory management
│  │  └─ ...
│  ├─ blas_graph\                 # hipBLAS-LT graph
│  │  └─ blas_graph.h
│  ├─ hipdnn_graph\               # hipDNN graph (unused on Windows)
│  │  └─ hipdnn_graph.h
│  └─ utils\                      # Utilities
│     └─ ep_utils.h
│
├─ src\                           # Implementation files
│  ├─ core\                       # Core EP implementation
│  │  ├─ CMakeLists.txt
│  │  ├─ hipdnn_ep_exports.cc     # DLL export entry points
│  │  ├─ ep.cc                    # HipDNNEp implementation
│  │  ├─ ep_factory.cc            # Factory implementation
│  │  ├─ kernel.cc                # Kernel build/execute logic
│  │  ├─ ep_allocator.cc          # GPU memory allocator
│  │  ├─ ep_data_transfer.cc      # CPU↔GPU transfers
│  │  └─ node_compute_info.cc     # Kernel metadata
│  ├─ blas_graph\                 # hipBLAS-LT graph impl
│  │  ├─ CMakeLists.txt
│  │  └─ blas_graph.cc            # MatMul/Gemm with hipBLAS-LT
│  ├─ hipdnn_graph\               # hipDNN graph impl (unused on Windows)
│  │  └─ hipdnn_graph.cc
│  └─ utils\                      # Utility implementations
│     └─ ep_utils.cc
│
├─ test\                          # Test suite
│  ├─ CMakeLists.txt
│  ├─ core\                       # EP load/registration tests
│  │  └─ test_ep_load.cc
│  ├─ hipblaslt\                  # MatMul/Gemm tests
│  │  ├─ test_matmul.cc
│  │  └─ gen_matmul_model.py
│  └─ hipdnn\                     # Conv2D tests (fail on Windows)
│     ├─ test_conv.cc
│     └─ gen_conv_model.py
│
└─ tools\                         # Additional tools
```

### Key Source Files

#### 1. **Entry Point: `hipdnn_ep_exports.cc`** (DLL Main Entry)

**Location:** `src/core/hipdnn_ep_exports.cc`

**Purpose:** Exports the **two required functions** that ONNXRuntime calls when loading the EP DLL:

```cpp
extern "C" {

// Main entry point - called by ONNXRuntime to create EP factory
HIPDNN_EP_API OrtStatus* CreateEpFactories(
    const char* registration_name,      // "HipDNN"
    const OrtApiBase* ort_api_base,     // ORT API handle
    const OrtLogger* default_logger,     // Logger
    OrtEpFactory** factories,            // Output: array of factories
    size_t max_factories,                // Input: array size
    size_t* num_factories) {             // Output: number created
  
  // Create factory
  auto factory = std::make_unique<HipDNNEpFactory>(...);
  factories[0] = factory.release();
  *num_factories = 1;
  return nullptr;
}

// Cleanup - called when unloading EP
HIPDNN_EP_API OrtStatus* ReleaseEpFactory(OrtEpFactory* factory) {
  delete static_cast<HipDNNEpFactory*>(factory);
  return nullptr;
}

}  // extern "C"
```

**Symbol Export (Windows):**
```cpp
#ifdef _WIN32
#define HIPDNN_EP_API __declspec(dllexport)  // Makes visible to ONNXRuntime
#endif
```

#### 2. **Factory: `ep_factory.cc`** (EP Factory Pattern)

**Location:** `src/core/ep_factory.cc`

**Purpose:** Implements the **factory pattern** for creating `HipDNNEp` instances.

**Key Responsibilities:**
- Create `HipDNNEp` instances (one per ONNXRuntime session)
- Parse EP configuration options
- Manage device enumeration (list available GPUs)

#### 3. **EP Instance: `ep.cc`** (Main EP Logic)

**Location:** `src/core/ep.cc`

**Purpose:** Implements the **core execution provider** logic.

**Key Methods:**

```cpp
class HipDNNEp : public OrtEp {
  // Called by ONNXRuntime to check which ops we can handle
  OrtStatus* GetCapabilityImpl(
      const OrtGraph* graph,
      OrtEpGraphSupportInfo* graph_support_info);
  
  // Called to compile subgraphs we claimed
  OrtStatus* CompileImpl(
      const OrtGraph** graphs,
      const OrtNode** fused_nodes,
      size_t count,
      OrtNodeComputeInfo** node_compute_infos,
      OrtNode** ep_context_nodes);
  
  // Create GPU memory allocator
  OrtStatus* CreateAllocatorImpl(...);
  
  // Create HIP stream for async execution
  OrtStatus* CreateSyncStreamForDeviceImpl(...);
};
```

**Initialization (Constructor):**
```cpp
HipDNNEp::HipDNNEp(...) {
  // Create hipDNN handle (if available)
  #if HIPDNN_EP_HAS_HIPDNN
  hipdnnCreate(&hipdnn_handle_);
  #endif
  
  // Create hipBLAS-LT handle (if available)
  #if HIPDNN_EP_HAS_HIPBLASLT
  hipblasLtCreate(&hipblaslt_handle_);
  #endif
}
```

#### 4. **Kernel: `kernel.cc`** (Op Compilation & Execution)

**Location:** `src/core/kernel.cc`

**Purpose:** Compiles and executes **fused subgraphs** on GPU.

**Build & Compile Flow:**
```cpp
OrtStatus* Kernel::BuildAndCompile(Ort::ConstGraph graph) {
  // Try hipBLAS-LT first (if available)
  if (config_.useHipBlasLT()) {
    blas_graph_ = std::make_unique<BlasGraph>(...);
    OrtStatus* status = blas_graph_->Build(graph);
    if (status == nullptr) {
      return nullptr;  // Success - BlasGraph can handle it
    }
    // BlasGraph can't handle this graph, fall back to hipDNN
    blas_graph_.reset();
  }

  // Fall back to hipDNN (if available)
  if (config_.useHipDNN()) {
    hipdnn_graph_ = std::make_unique<HipDNNGraph>(...);
    hipdnn_graph_->Build(graph);
    hipdnn_graph_->Compile();
    return nullptr;
  }

  // No backend available
  return ORT_STATUS_ERROR("Unable to build and compile graph");
}
```

**Execution:**
```cpp
OrtStatus* Kernel::Execute(OrtKernelContext* kernel_ctx) {
  if (blas_graph_) {
    return blas_graph_->Execute(kernel_ctx);  // Use hipBLAS-LT
  }
  if (hipdnn_graph_) {
    return hipdnn_graph_->Execute(kernel_ctx);  // Use hipDNN
  }
  return ORT_STATUS_ERROR("No compiled graph");
}
```

#### 5. **BLAS Graph: `blas_graph.cc`** (MatMul/Gemm Acceleration)

**Location:** `src/blas_graph/blas_graph.cc`

**Purpose:** Implements **MatMul and Gemm** operations using **hipBLAS-LT**.

**Supported Operations:**
- `MatMul` - Matrix multiplication
- `Gemm` - General matrix multiply (with alpha/beta scaling)

**Execution Flow:**
```cpp
class BlasGraph {
  OrtStatus* Build(graph) {
    // Check if graph contains only MatMul/Gemm
    // Extract tensor shapes and attributes
    // Return error if unsupported ops present
  }
  
  OrtStatus* Execute(kernel_ctx) {
    // Get input tensors from ORT
    // Call hipblasLtMatmul(...)
    // Write results to output tensors
  }
};
```

#### 6. **hipDNN Graph: `hipdnn_graph.cc`** (Conv2D Acceleration)

**Location:** `src/hipdnn_graph/hipdnn_graph.cc`

**Status:** **NOT COMPILED on Windows** (because `HIPDNN_FOUND=FALSE`)

**Purpose:** Would implement **Conv2D** operations using **hipDNN** (when available).

---

## 3. Execution Workflow

### Phase 1: DLL Loading (Runtime)

```
ONNXRuntime Application
    |
    | RegisterExecutionProviderLibrary("HipDNN", "hipdnn_ep.dll")
    v
Load hipdnn_ep.dll
    |
    | Find exported symbol: CreateEpFactories
    v
Call CreateEpFactories()
    |
    | Creates HipDNNEpFactory instance
    v
Return factory pointer to ONNXRuntime
```

### Phase 2: Session Creation

```
User creates ONNXRuntime session
    |
    | ONNXRuntime calls factory->CreateEp()
    v
HipDNNEp instance created
    |
    ├─> Initialize HIP runtime
    ├─> Create hipDNN handle (if available)
    ├─> Create hipBLAS-LT handle (if available)
    └─> Create GPU memory allocator
```

### Phase 3: Model Graph Analysis

```
ONNXRuntime loads ONNX model
    |
    | For each node in graph:
    |   Call ep->GetCapability(node)
    v
HipDNNEp::GetCapabilityImpl()
    |
    | Check node type:
    |   ├─> MatMul/Gemm? → Claim if hipBLAS-LT available
    |   ├─> Conv2D? → Claim if hipDNN available
    |   └─> Other? → Reject (CPU will handle)
    v
Return list of nodes we can handle
```

**Your System (Windows):**
- ✅ **MatMul/Gemm** → Claimed by hipDNN EP (hipBLAS-LT available)
- ❌ **Conv2D** → Falls back to CPU (hipDNN not available)

### Phase 4: Subgraph Compilation

```
ONNXRuntime partitions graph into subgraphs
    |
    | For each subgraph claimed by HipDNN EP:
    |   Call ep->Compile(subgraph)
    v
HipDNNEp::CompileImpl()
    |
    | Creates Kernel instance
    v
Kernel::BuildAndCompile(subgraph)
    |
    ├─> Try BlasGraph::Build() first (for MatMul/Gemm)
    │   └─> Success? → Use hipBLAS-LT
    │
    └─> Fall back to HipDNNGraph::Build() (for Conv2D)
        └─> Success? → Use hipDNN
```

### Phase 5: Inference Execution

```
User runs session.run(inputs)
    |
    | ONNXRuntime executes graph
    v
For each node:
    ├─> CPU node? → Execute on CPU
    │
    └─> HipDNN EP node? → kernel->Execute(context)
        │
        ├─> MatMul/Gemm? → blas_graph_->Execute()
        │   │
        │   ├─> Copy inputs to GPU (if needed)
        │   ├─> hipblasLtMatmul(...)  ← GPU ACCELERATED
        │   └─> Copy outputs to CPU (if needed)
        │
        └─> Conv2D? → hipdnn_graph_->Execute()
            │
            ├─> Execute hipDNN compiled graph
            └─> ← GPU ACCELERATED (not on Windows)
```

---

## 4. Build Output

### Artifacts Generated

When you run `cmake --build build --config RelWithDebInfo`, the following files are created:

```
C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo\
│
├─ src\
│  └─ hipdnn_ep.dll          ← THE MAIN DLL (EP library)
│  └─ hipdnn_ep.lib          ← Import library (for linking)
│  └─ hipdnn_ep.pdb          ← Debug symbols
│
├─ test\
│  └─ hipdnn_ep_tests.exe    ← Test executable
│
└─ tools\
   └─ (various utility tools)
```

### DLL Dependencies

The `hipdnn_ep.dll` depends on:

```
hipdnn_ep.dll
  ├─> onnxruntime.dll       (ONNXRuntime runtime)
  ├─> amdhip64.dll          (HIP runtime)
  ├─> hipblaslt.dll         (hipBLAS-LT library)
  └─> msvcrt.dll            (C runtime)
```

**Note:** `hipdnn.dll` is **NOT** a dependency on Windows (not available).

---

## 5. Conditional Compilation Strategy

### Feature Macros

The project uses **preprocessor macros** to enable/disable features:

```cpp
// Set by CMake based on find_package() results:
#define HIPDNN_EP_HAS_HIPDNN 0      // Disabled on Windows
#define HIPDNN_EP_HAS_HIPBLASLT 1   // Enabled on Windows
```

### Code Guards

**Example 1: Optional Handle (ep.h)**
```cpp
class HipDNNEp {
#if HIPDNN_EP_HAS_HIPDNN
  hipdnnHandle_t hipdnn_handle_{nullptr};
#endif

#if HIPDNN_EP_HAS_HIPBLASLT
  hipblaslt_handle_t hipblaslt_handle_{nullptr};
#endif
};
```

**Example 2: Optional Graph (kernel.h)**
```cpp
struct Kernel {
#if HIPDNN_EP_HAS_HIPDNN
  std::unique_ptr<HipDNNGraph> hipdnn_graph_;
#endif

#if HIPDNN_EP_HAS_HIPBLASLT
  std::unique_ptr<BlasGraph> blas_graph_;
#endif
};
```

**Example 3: Runtime Check (kernel.cc)**
```cpp
OrtStatus* Kernel::BuildAndCompile(Ort::ConstGraph graph) {
  // This code path is only active when HIPDNN_EP_HAS_HIPBLASLT=1
  if (config_.useHipBlasLT()) {
    blas_graph_ = std::make_unique<BlasGraph>(...);
    // ...
  }
  
  // This code path is only active when HIPDNN_EP_HAS_HIPDNN=1
  if (config_.useHipDNN()) {
    hipdnn_graph_ = std::make_unique<HipDNNGraph>(...);
    // ...
  }
}
```

This allows the **same source code** to work on:
- **Linux** (hipDNN + hipBLAS-LT available)
- **Windows** (only hipBLAS-LT available)

---

## 6. Key Design Patterns

### 1. Factory Pattern
```
HipDNNEpFactory (one per process)
  └─> Creates HipDNNEp instances (one per session)
```

### 2. Strategy Pattern
```
Kernel
  ├─> BlasGraph strategy (for MatMul/Gemm)
  └─> HipDNNGraph strategy (for Conv2D)
```

### 3. Plugin Architecture
```
ONNXRuntime (host)
  └─> Dynamically loads hipdnn_ep.dll (plugin)
      └─> Via well-defined C API (CreateEpFactories)
```

### 4. Builder Pattern
```
KernelConfig config;
config.setHipDNNHandle(hipdnn_handle)
      .setHipBlasLtHandle(hipblaslt_handle)
      .setUseTorchMlir(false);
Kernel kernel(ort_api, logger, std::move(config));
```

---

## 7. Build Commands Reference

### Full Build
```powershell
# Configure
cmake -S C:\Users\linqiang\2026-src\hipDNNEP `
      -B C:\Users\linqiang\2026-src\build `
      -G Ninja `
      -DCMAKE_BUILD_TYPE=RelWithDebInfo `
      -DCMAKE_HIP_ARCHITECTURES=gfx1152

# Build
cmake --build C:\Users\linqiang\2026-src\build --config RelWithDebInfo

# Test
cd C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo\test
.\hipdnn_ep_tests.exe
```

### Rebuild Single Target
```powershell
# Rebuild just the main EP DLL
cmake --build C:\Users\linqiang\2026-src\build `
      --config RelWithDebInfo `
      --target hipdnn_ep

# Rebuild just the tests
cmake --build C:\Users\linqiang\2026-src\build `
      --config RelWithDebInfo `
      --target hipdnn_ep_tests
```

---

## 8. Summary

### What Gets Built
| Artifact | Purpose | Status on Windows |
|----------|---------|-------------------|
| `hipdnn_ep.dll` | Main EP library | ✅ Built successfully |
| `hipdnn_ep_tests.exe` | Test suite | ✅ Built successfully |

### Feature Availability
| Feature | Implementation | Status on Windows |
|---------|----------------|-------------------|
| MatMul/Gemm | `blas_graph.cc` | ✅ Active (hipBLAS-LT) |
| Conv2D | `hipdnn_graph.cc` | ❌ Disabled (no hipDNN) |
| EP Loading | `hipdnn_ep_exports.cc` | ✅ Working |
| GPU Memory | `ep_allocator.cc` | ✅ Working |
| Data Transfer | `ep_data_transfer.cc` | ✅ Working |

### Entry Point Flow
```
CreateEpFactories() [hipdnn_ep_exports.cc]
    ↓
HipDNNEpFactory::CreateEp() [ep_factory.cc]
    ↓
HipDNNEp::CompileImpl() [ep.cc]
    ↓
Kernel::BuildAndCompile() [kernel.cc]
    ↓
BlasGraph::Build() [blas_graph.cc]  ← Active on Windows
    ↓
BlasGraph::Execute() [blas_graph.cc]  ← GPU acceleration!
```

---

**Bottom Line:**

- **Build Entry Point:** `CMakeLists.txt` (line 110: `add_library(hipdnn_ep SHARED)`)
- **DLL Entry Point:** `src/core/hipdnn_ep_exports.cc` (`CreateEpFactories()` function)
- **Main Logic:** `src/core/ep.cc` (`HipDNNEp` class)
- **Kernel Execution:** `src/core/kernel.cc` (`Kernel::Execute()` method)
- **GPU Acceleration:** `src/blas_graph/blas_graph.cc` (MatMul/Gemm via hipBLAS-LT)

Your `hipdnn_ep.dll` is a **fully functional execution provider** that accelerates MatMul/Gemm operations on AMD GPUs! 🚀

---

**Created:** January 29, 2026  
**For:** Understanding hipDNN EP build system and architecture







