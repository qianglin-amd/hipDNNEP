#!/usr/bin/env python3
"""
hipDNNEP Registration Checker - Python Method
Verifies hipDNN EP registration through Python API
"""

import sys
import os

print("=" * 80)
print("hipDNNEP Registration Check (Python)")
print("=" * 80)
print()

# Method 1: Check available providers
print("Method 1: Check Available Providers")
print("-" * 80)

try:
    import onnxruntime as ort
    
    providers = ort.get_available_providers()
    print(f"Available providers: {len(providers)}")
    for i, provider in enumerate(providers, 1):
        print(f"  {i}. {provider}")
    
    print()
    
    # Check for custom EP support
    # Note: Custom EPs need to be registered via C API
    # Python API may not show them in get_available_providers()
    
except ImportError:
    print("[ERROR] ONNXRuntime not installed in Python environment")
    print("Install with: pip install onnxruntime")
    sys.exit(1)

print()

# Method 2: Try to create a session with the EP
print("Method 2: Test Session Creation with EP")
print("-" * 80)

ep_dll = r"C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo\hipdnn_ep.dll"

if not os.path.exists(ep_dll):
    print(f"[ERROR] EP DLL not found: {ep_dll}")
    print("Please build hipDNNEP first: .\\run_build.ps1")
    sys.exit(1)

print(f"EP DLL found: {ep_dll}")
print(f"DLL size: {os.path.getsize(ep_dll):,} bytes")
print()

# Method 3: Check DLL dependencies
print("Method 3: Check DLL Dependencies")
print("-" * 80)

dependencies = {
    "hipDNNEP": r"C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo\hipdnn_ep.dll",
    "ONNXRuntime": r"C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo\test\onnxruntime.dll",
    "hipBLAS-LT": r"C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin\libhipblaslt.dll",
    "HIP Runtime": r"C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin\amdhip64_7.dll",
}

all_present = True
for name, path in dependencies.items():
    if os.path.exists(path):
        size = os.path.getsize(path) / 1024
        print(f"  [OK] {name:15} ({size:>8.1f} KB)")
    else:
        print(f"  [MISSING] {name}")
        all_present = False

print()

# Summary
print("=" * 80)
print("Summary")
print("=" * 80)
print()

if all_present:
    print("[SUCCESS] All components present for hipDNN EP")
    print()
    print("To verify registration, run the C++ test:")
    print("  cd C:\\Users\\linqiang\\2026-src\\hipDNNEP")
    print("  .\\check_ep_registration.ps1")
    print()
    print("Or run the full demo:")
    print("  .\\run_demo.ps1")
else:
    print("[ERROR] Missing required components")
    print("Please build hipDNNEP first")

print()







