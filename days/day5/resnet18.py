import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
import copy
from fusion import *
from benchmark import *


@torch.no_grad()
def fuse_resnet18(model) :
    fused_model = copy.deepcopy(model)
    fused_model.eval()
    # 1. 融合开头的 Conv + BN
    fused_model.conv1 = fuse_conv_bn(fused_model.conv1, fused_model.bn1)
    fused_model.bn1 = nn.Identity()
    # 2. 遍历 layer1 ~ layer4
    for layer in [fused_model.layer1, fused_model.layer2, fused_model.layer3, fused_model.layer4] :
        for block in layer :
            # 3. 融合每个 BasicBlock 内部的两组 Conv + BN
            block.conv1 = fuse_conv_bn(block.conv1, block.bn1)
            block.bn1 = nn.Identity()
            block.conv2 = fuse_conv_bn(block.conv2, block.bn2)
            block.bn2 = nn.Identity()
            # 4. 如果存在 downsample，也进行融合
            if block.downsample is not None :
                block.downsample[0] = fuse_conv_bn(block.downsample[0], block.downsample[1])
                block.downsample[1] = nn.Identity()
    return fused_model


def make_hook(name) :
    def hook(module, inputs, output) :
        allocated = torch.cuda.memory_allocated() / 1024 ** 2
        peak = torch.cuda.max_memory_allocated() / 1024 ** 2
        print(f"{name:15} {allocated:.2f} MiB  {peak:.2f} MiB")

    return hook


if __name__ == '__main__' :
    model = resnet18(weights = ResNet18_Weights.DEFAULT)
    model.eval().cuda()

    fused_model = fuse_resnet18(model)

    for name, module in fused_model.named_modules() :
        if len(list(module.children())) == 0 :
            module.register_forward_hook(make_hook(name))

    x = torch.randn(32, 3, 224, 224, device = "cuda")

    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode() :
        fused_model(x)
