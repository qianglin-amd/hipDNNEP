#!/usr/bin/env python3
"""Test hipDNNEP execution provider with detailed logging."""

import numpy as np
import onnxruntime as ort
import sys
import os

def test_matmul():
    """Test MatMul operation with hipDNNEP."""
    print("=" * 80)
    print("Testing MatMul with hipDNNEP")
    print("=" * 80)
    
    model_path = "test_models/matmul_test.onnx"
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found: {model_path}")
        return False
    
    print(f"\n1. Loading model: {model_path}")
    
    # Get available providers
    print(f"\n2. Available providers: {ort.get_available_providers()}")
    
    # Create session options with detailed logging
    print("\n3. Creating session with hipDNNEP...")
    sess_options = ort.SessionOptions()
    sess_options.log_severity_level = 0  # Verbose
    sess_options.log_verbosity_level = 4  # Maximum verbosity
    
    # Try to load with hipDNNEP
    ep_lib_path = "C:/Users/linqiang/2026-src/build/hipDNNEP/Windows-RelWithDebInfo/hipdnn_ep.dll"
    if not os.path.exists(ep_lib_path):
        print(f"ERROR: hipDNNEP library not found: {ep_lib_path}")
        return False
    
    print(f"   EP library: {ep_lib_path}")
    
    try:
        # Register the execution provider
        print("\n4. Registering hipDNNEP...")
        ep_options = {
            "device_id": "0"
        }
        
        session = ort.InferenceSession(
            model_path,
            sess_options,
            providers=[
                ("hipDNNEP", ep_options),
                "CPUExecutionProvider"
            ],
            provider_options=[
                {"ep_lib_path": ep_lib_path},
                {}
            ]
        )
        
        print("\n5. Session created successfully!")
        print(f"   Providers: {session.get_providers()}")
        
        # Get model info
        print("\n6. Model information:")
        print(f"   Inputs:")
        for inp in session.get_inputs():
            print(f"      - {inp.name}: {inp.shape} ({inp.type})")
        print(f"   Outputs:")
        for out in session.get_outputs():
            print(f"      - {out.name}: {out.shape} ({out.type})")
        
        # Prepare test data (64x128 @ 128x32 = 64x32)
        print("\n7. Preparing test data...")
        A = np.random.randn(64, 128).astype(np.float32)
        B = np.random.randn(128, 32).astype(np.float32)
        
        print(f"   A shape: {A.shape}, dtype: {A.dtype}")
        print(f"   B shape: {B.shape}, dtype: {B.dtype}")
        
        # Run inference
        print("\n8. Running inference...")
        outputs = session.run(None, {"A": A, "B": B})
        
        print(f"\n9. Inference completed successfully!")
        print(f"   Output shape: {outputs[0].shape}")
        print(f"   Output dtype: {outputs[0].dtype}")
        print(f"   Output range: [{outputs[0].min():.4f}, {outputs[0].max():.4f}]")
        
        # Verify result
        print("\n10. Verifying result...")
        expected = np.matmul(A, B)
        diff = np.abs(outputs[0] - expected)
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)
        
        print(f"    Max difference: {max_diff:.6f}")
        print(f"    Mean difference: {mean_diff:.6f}")
        
        if max_diff < 1e-3:
            print("    [PASS] Result matches CPU reference!")
            return True
        else:
            print("    [FAIL] Result does NOT match CPU reference!")
            return False
        
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_gemm():
    """Test Gemm operation with hipDNNEP."""
    print("\n" + "=" * 80)
    print("Testing Gemm with hipDNNEP")
    print("=" * 80)
    
    model_path = "test_models/gemm_test.onnx"
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found: {model_path}")
        return False
    
    print(f"\n1. Loading model: {model_path}")
    
    ep_lib_path = "C:/Users/linqiang/2026-src/build/hipDNNEP/Windows-RelWithDebInfo/hipdnn_ep.dll"
    
    try:
        # Create session options
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 0
        
        session = ort.InferenceSession(
            model_path,
            sess_options,
            providers=[
                ("hipDNNEP", {"device_id": "0"}),
                "CPUExecutionProvider"
            ],
            provider_options=[
                {"ep_lib_path": ep_lib_path},
                {}
            ]
        )
        
        print(f"   Providers: {session.get_providers()}")
        
        # Prepare test data
        A = np.random.randn(64, 128).astype(np.float32)
        B = np.random.randn(128, 32).astype(np.float32)
        
        print(f"\n2. Running Gemm inference...")
        outputs = session.run(None, {"A": A, "B": B})
        
        print(f"   [PASS] Output shape: {outputs[0].shape}")
        return True
        
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")
        return False

def main():
    print("\n" + "=" * 80)
    print("hipDNNEP Execution Provider Test Suite")
    print("=" * 80)
    
    # Test MatMul
    success_matmul = test_matmul()
    
    # Test Gemm
    success_gemm = test_gemm()
    
    # Summary
    print("\n" + "=" * 80)
    print("Test Summary")
    print("=" * 80)
    print(f"MatMul test: {'[PASSED]' if success_matmul else '[FAILED]'}")
    print(f"Gemm test:   {'[PASSED]' if success_gemm else '[FAILED]'}")
    
    return 0 if (success_matmul and success_gemm) else 1

if __name__ == "__main__":
    sys.exit(main())

