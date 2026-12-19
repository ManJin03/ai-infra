import torch
import torch.nn as nn

x = torch.tensor([[1.], [2.], [3.], [4.], [5.]])

target = 2 * x + 3

model = nn.Linear(1, 1)
criterion = nn.MSELoss()

lr = 0.01


def optimize(model, lr) :
    with torch.no_grad() :
        for param in model.parameters() :
            param -= lr * param.grad


for i in range(2000) :
    model.zero_grad()
    prediction = model(x)
    loss = criterion(prediction, target)
    loss.backward()
    optimize(model, lr)

print(model.weight)
print(model.bias)
model.eval()

with torch.inference_mode() :
    test = torch.tensor([[10.], [100.], [-5.]])
    result = model(test)

    print(result)
