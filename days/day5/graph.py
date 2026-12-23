import torch, copy
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from fusion import fuse_conv_bn
from benchmark import *
from profiler import *


def find_conv_bn(gm) :
    count = 0
    # 自动寻找所有可以融合的 Conv + BN
    for node in list(gm.graph.nodes) :
        if len(node.users) == 1 :
            next_node = next(iter(node.users))
            if node.op != "call_module" or next_node.op != "call_module" :
                continue
            module = gm.get_submodule(node.target)
            nmodule = gm.get_submodule(next_node.target)
            if isinstance(module, nn.Conv2d) and isinstance(nmodule, nn.BatchNorm2d) :
                gm.set_submodule(node.target, fuse_conv_bn(module, nmodule))
                next_node.replace_all_uses_with(node)
                gm.graph.erase_node(next_node)
                count += 1

    print("Fused count:", count)
    gm.graph.lint()
    gm.delete_all_unused_submodules()
    gm.recompile()


if __name__ == "__main__" :
    model = resnet18(weights = ResNet18_Weights.DEFAULT).eval().cuda()

    gm = torch.fx.symbolic_trace(copy.deepcopy(model))

    find_conv_bn(gm)

    x = torch.randn(32, 3, 224, 224, device = "cuda")

    model = model.to(memory_format = torch.contiguous_format)
    x = x.to(memory_format = torch.contiguous_format)

    benchmark(model, x, name = "FP32 NCHW")

    model = model.to(memory_format = torch.channels_last)
    x = x.to(memory_format = torch.channels_last)

    benchmark(model, x, name = "FP32 NHWC")
