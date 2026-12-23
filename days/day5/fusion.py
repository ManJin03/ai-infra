import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


@torch.no_grad()
def fuse_conv_bn(conv, bn) :
    # 1. 获取卷积权重和偏置
    conv_weights = conv.weight
    conv_bias = conv.bias
    # 2. 获取 BatchNorm 参数
    bn_weights = bn.weight
    bn_bias = bn.bias
    bn_running_mean = bn.running_mean
    bn_running_var = bn.running_var
    bn_eps = bn.eps
    # 3. 计算缩放系数
    scale = bn_weights * torch.rsqrt(bn_running_var + bn_eps)
    # 4. 计算融合后的权重
    fuse_weights = conv_weights * scale.reshape(-1, 1, 1, 1)
    # 5. 计算融合后的偏置
    if conv_bias is None :
        conv_bias = torch.zeros_like(bn_running_mean)
    fuse_bias = scale * (conv_bias - bn_running_mean) + bn_bias
    # 6. 创建并返回新的 Conv2d
    ans = nn.Conv2d(
        in_channels = conv.in_channels,
        out_channels = conv.out_channels,
        kernel_size = conv.kernel_size,
        stride = conv.stride,
        padding = conv.padding,
        dilation = conv.dilation,
        groups = conv.groups,
        bias = True,
        padding_mode = conv.padding_mode,
        device = conv.weight.device,
        dtype = conv.weight.dtype
    )
    ans.weight.copy_(fuse_weights)
    ans.bias.copy_(fuse_bias)
    return ans


if __name__ == "__main__" :
    model = resnet18(weights = ResNet18_Weights.DEFAULT)
    model.eval().cuda()

    conv = model.conv1
    bn = model.bn1

    print(conv)
    print(bn)

    print(conv.weight.shape)
    print(conv.bias)

    print(bn.weight.shape)
    print(bn.bias.shape)
    print(bn.running_mean.shape)
    print(bn.running_var.shape)
    print(bn.eps)

    fused_conv = fuse_conv_bn(conv, bn)

    x = torch.randn(32, 3, 224, 224, device = "cuda")

    with torch.inference_mode() :
        y1 = bn(conv(x))
        y2 = fused_conv(x)

        diff = (y1 - y2).abs()

        print("Max error:", diff.max().item())
        print("Mean error:", diff.mean().item())
        print("Output shape:", y2.shape)
