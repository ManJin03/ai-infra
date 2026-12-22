import torch
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
from benchmark import *
import torch.nn.functional as F

weights = ResNet18_Weights.DEFAULT
model = resnet18(weights = weights)
model.eval().to("cuda")

image = Image.open("cat.jpg").convert("RGB")
preprocess = weights.transforms()
inputs = preprocess(image)
inputs = inputs.unsqueeze(0).to("cuda")


def t1(model, inputs) :
    with torch.inference_mode() :
        output_fp32 = model(inputs)
        with torch.autocast("cuda", dtype = torch.float16) :
            output_fp16 = model(inputs)
        model.half()
        inputs = inputs.half()
        output_half = model(inputs)
    output_fp16 = output_fp16.float()
    output_half = output_half.float()
    out = output_fp32 - output_half
    print(abs(out).max())
    print(abs(out).mean())
    print(F.cosine_similarity(output_fp32, output_half, dim = 1))

    def p(output) :
        soft = torch.softmax(output, dim = 1)
        v, i = torch.topk(soft, 5)
        for j in range(5) :
            print(i[0][j].item(), v[0][j].item())

    p(output_fp32)
    p(output_fp16)
    p(output_half)


def t2(model, inputs) :
    benchmark(model, inputs)
    benchmark(model, inputs, use_amp = True)
    model.half()
    inputs = inputs.half()
    benchmark(model, inputs)


if __name__ == "__main__" :
    inputs = inputs.repeat(32, 1, 1, 1)
    t1(model, inputs)
