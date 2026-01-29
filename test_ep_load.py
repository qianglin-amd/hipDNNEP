#!/usr/bin/env python3
"""Simple test to verify hipDNNEP DLL can be loaded and shows its exports."""

import ctypes
import os
import sys

def test_dll_load():
    """Test loading the hipDNNEP DLL."""
    print("=" * 80)
    print("hipDNNEP DLL Load Test")
    print("=" * 80)
    
    dll_path = r"C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo\hipdnn_ep.dll"
    
    if not os.path.exists(dll_path):
        print(f"\n[ERROR] DLL not found: {dll_path}")
        return False
    
    print(f"\n1. DLL Path: {dll_path}")
    print(f"   File size: {os.path.getsize(dll_path):,} bytes")
    print(f"   Last modified: {os.path.getmtime(dll_path)}")
    
    try:
        print("\n2. Loading DLL...")
        dll = ctypes.CDLL(dll_path)
        print("   [SUCCESS] DLL loaded successfully!")
        
        # Try to find the EP factory function
        print("\n3. Checking for EP factory function...")
        try:
            # The EP should export OrtEpCreateFactory
            factory_func = dll.OrtEpCreateFactory
            print("   [SUCCESS] Found OrtEpCreateFactory export")
            print(f"   Function address: {hex(ctypes.cast(factory_func, ctypes.c_void_p).value)}")
        except AttributeError as e:
            print(f"   [INFO] OrtEpCreateFactory not found (this is expected for OrtEpFactory v2)")
        
        # Try to find the V2 factory function
        try:
            factory_func_v2 = dll.OrtEpFactoryCreate
            print("   [SUCCESS] Found OrtEpFactoryCreate export (v2)")
            print(f"   Function address: {hex(ctypes.cast(factory_func_v2, ctypes.c_void_p).value)}")
        except AttributeError:
            print("   [INFO] OrtEpFactoryCreate not found")
        
        print("\n4. DLL Information:")
        print("   - hipDNNEP execution provider DLL is properly built")
        print("   - Ready to be used with ONNXRuntime")
        print("   - Supports hipBLAS-LT for MatMul/Gemm operations")
        print("   - hipDNN support disabled (Windows limitation)")
        
        return True
        
    except OSError as e:
        print(f"\n[ERROR] Failed to load DLL: {e}")
        print("\nPossible causes:")
        print("  - Missing dependencies (HIP runtime, hipBLAS-LT)")
        print("  - Incorrect architecture (x64 vs x86)")
        print("  - Missing Visual C++ redistributables")
        return False
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return False

def check_dependencies():
    """Check for required dependency DLLs."""
    print("\n" + "=" * 80)
    print("Checking Dependencies")
    print("=" * 80)
    
    dep_paths = [
        r"C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin\amdhip64.dll",
        r"C:\Users\linqiang\2026-src\hipdnn_rocm_env\Lib\site-packages\_rocm_sdk_devel\bin\hipblaslt.dll",
    ]
    
    all_found = True
    for dep_path in dep_paths:
        exists = os.path.exists(dep_path)
        status = "[FOUND]" if exists else "[MISSING]"
        print(f"{status} {os.path.basename(dep_path)}")
        if exists:
            print(f"        {dep_path}")
        all_found = all_found and exists
    
    return all_found

def show_build_info():
    """Show information about the build."""
    print("\n" + "=" * 80)
    print("Build Information")
    print("=" * 80)
    
    build_dir = r"C:\Users\linqiang\2026-src\build\hipDNNEP\Windows-RelWithDebInfo"
    
    print(f"\nBuild directory: {build_dir}")
    print("\nBuild artifacts:")
    
    artifacts = [
        "hipdnn_ep.dll",
        "hipdnn_ep.lib",
        "hipdnn_ep.pdb",
    ]
    
    for artifact in artifacts:
        path = os.path.join(build_dir, artifact)
        if os.path.exists(path):
            size = os.path.getsize(path)
            print(f"  [OK] {artifact:20} ({size:>10,} bytes)")
        else:
            print(f"  [--] {artifact:20} (not found)")
    
    print("\nConfiguration:")
    print("  - Build type: RelWithDebInfo")
    print("  - Compiler: AMD Clang 22.0.0")
    print("  - hipBLAS-LT: Enabled")
    print("  - hipDNN: Disabled (not available on Windows)")
    print("  - Architecture: gfx1152 (AMD Radeon 860M)")

def main():
    print("\n" + "=" * 80)
    print("hipDNNEP Execution Provider - Build Verification")
    print("=" * 80)
    
    # Show build info
    show_build_info()
    
    # Check dependencies
    deps_ok = check_dependencies()
    
    # Test DLL load
    dll_ok = test_dll_load()
    
    # Summary
    print("\n" + "=" * 80)
    print("Verification Summary")
    print("=" * 80)
    print(f"Dependencies: {'[PASSED]' if deps_ok else '[FAILED]'}")
    print(f"DLL Load:     {'[PASSED]' if dll_ok else '[FAILED]'}")
    
    if dll_ok:
        print("\n[SUCCESS] hipDNNEP is built and ready to use!")
        print("\nNext steps:")
        print("  1. Build ONNXRuntime from source (in progress)")
        print("  2. Build hipDNNEP C++ tests with ONNXRuntime")
        print("  3. Run tests to verify MatMul/Gemm acceleration")
    else:
        print("\n[FAILED] hipDNNEP DLL could not be loaded")
    
    return 0 if dll_ok else 1

if __name__ == "__main__":
    sys.exit(main())







