import torch
from torchvision.models import resnet18, ResNet18_Weights
from benchmark import benchmark

model = resnet18(weights = ResNet18_Weights.DEFAULT)
model.eval().cuda()

x = torch.randn(32, 3, 224, 224, device = "cuda")

compiled_model = torch.compile(model)

benchmark(model, x, name = "Original")
benchmark(compiled_model, x, name = "Compiled")
