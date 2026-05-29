# Torch Inference Optimization

Optimizing PyTorch model inference for production deployment. Focused on techniques that work across NVIDIA and AMD GPUs (ROCm).

## Techniques Covered

- **`torch.compile()`** — Graph compilation for faster execution
- **Quantization** — INT8/FP16/FP8 inference optimization
- **ROCm Support** — Running PyTorch models on AMD GPUs
- **CUDA Graphs** — Reducing kernel launch overhead
- **TensorRT / ONNX** — Alternative backends for production

## Quick Start

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.0
python examples/benchmark_inference.py
```

## Examples

| Example | Description |
|---------|-------------|
| `benchmark_inference.py` | Compare eager vs compiled vs quantized |
| `rocm_basic.py` | Verify ROCm device detection and inference |
| `onnx_export.py` | Export PyTorch models to ONNX for serving |
