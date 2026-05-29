"""
Check ROCm GPU availability and PyTorch integration.
"""
import torch
import sys

def check_rocm():
    print("=== ROCm / CUDA Device Check ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"Device count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"\nGPU {i}: {props.name}")
            print(f"  Memory: {props.total_memory / 1024**3:.1f} GB")
            print(f"  Compute Capability: {props.major}.{props.minor}")
        
        # Simple tensor test
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = torch.mm(x, y)
        print(f"\nTensor test: {z.shape} ✅ GPU compute works")
    else:
        print("No CUDA/ROCm device found")
        sys.exit(1)

if __name__ == "__main__":
    check_rocm()
