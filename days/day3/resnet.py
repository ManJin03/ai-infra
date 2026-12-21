import torch
from torchvision.models import resnet18, ResNet18_Weights

weights = ResNet18_Weights.DEFAULT

model = resnet18(weights = weights)
model.eval().to("cuda")

from PIL import Image

image = Image.open("cat.jpg").convert("RGB")

preprocess = weights.transforms()

x = preprocess(image)
x = x.unsqueeze(0).to("cuda")
with torch.inference_mode() :
    output = model(x)

softmax = torch.softmax(output, dim = 1)
result = torch.topk(softmax, 3)
for i in range(3) :
    obj = result.indices[0][i]
    print(f"{weights.meta["categories"][obj]} for top {i + 1}")
