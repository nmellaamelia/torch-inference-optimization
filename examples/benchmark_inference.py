"""
Benchmark PyTorch inference with different optimization techniques.
Supports both CUDA (NVIDIA) and ROCm (AMD) backends.
"""
import torch
import time
import warnings

def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        print(f"Using GPU: {name}")
        # Check if ROCm
        if hasattr(torch, '_rocm_version'):
            print(f"ROCm version: {torch._rocm_version}")
        return device
    else:
        warnings.warn("No GPU detected, falling back to CPU")
        return torch.device("cpu")

def benchmark(model, inputs, label="Model", iterations=100):
    """Run inference benchmark"""
    # Warmup
    for _ in range(10):
        _ = model(inputs)
    
    if device.type == "cuda":
        torch.cuda.synchronize()
    
    start = time.perf_counter()
    for _ in range(iterations):
        _ = model(inputs)
    
    if device.type == "cuda":
        torch.cuda.synchronize()
    
    elapsed = time.perf_counter() - start
    avg_ms = (elapsed / iterations) * 1000
    
    print(f"{label:30s}: {avg_ms:8.2f} ms/iter")
    return avg_ms

if __name__ == "__main__":
    print("=" * 60)
    print("PyTorch Inference Benchmark Suite")
    print("=" * 60)
    
    device = get_device()
    batch_size = 32
    input_size = 224
    
    model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=True)
    model = model.to(device)
    model.eval()
    
    dummy_input = torch.randn(batch_size, 3, input_size, input_size).to(device)
    
    # Eager mode baseline
    t1 = benchmark(model, dummy_input, "Eager mode (baseline)", iterations=50)
    
    # Torch compile
    try:
        compiled = torch.compile(model)
        t2 = benchmark(compiled, dummy_input, "torch.compile()", iterations=50)
        speedup = t1 / t2
        print(f"\nSpeedup from torch.compile(): {speedup:.2f}x")
    except Exception as e:
        print(f"\ntorch.compile() not available: {e}")
    
    print("\n✅ Benchmark complete")
