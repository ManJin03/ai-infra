import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available() :
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)

    x = torch.randn(4096, 4096, device = "cuda")
    y = torch.randn(4096, 4096, device = "cuda")

    z = x @ y

    print("Matrix multiplication:", z.shape)
    print("GPU test passed!")
