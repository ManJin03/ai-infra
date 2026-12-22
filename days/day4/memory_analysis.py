import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


def hook(module, input, output) :
    print(module.__class__.__name__)
    print(output.shape)
    print(output.numel() * output.element_size() / 1024 ** 2)
    print(torch.cuda.memory_allocated() / 1024 ** 2)
    print(torch.cuda.max_memory_allocated() / 1024 ** 2)


if __name__ == '__main__' :
    model = resnet18(weights = ResNet18_Weights.DEFAULT)
    model.eval().cuda()

    for name, module in model.named_modules() :
        if isinstance(module, nn.ReLU) :
            module.register_forward_hook(hook)
    for module in model.modules() :
        if isinstance(module, nn.ReLU) :
            module.inplace = False
    batch_size = 32
    inputs = torch.randn(batch_size, 3, 224, 224).cuda()

    with torch.inference_mode() :
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        model(inputs)
        torch.cuda.synchronize()
