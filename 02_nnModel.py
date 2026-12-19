import torch
import torch.nn as nn

layer = nn.Linear(10, 32)
x = torch.randn(5, 10)
y = layer(x)
print(y.shape)

loss = y.sum()

loss.backward()

print(layer.weight.grad)
print(layer.bias.grad)

optimizer = torch.optim.SGD(layer.parameters(), lr = 0.01)

optimizer.step()

x = torch.tensor(
    [-3., -2., 0., 1., 5.],
    requires_grad = True
)

y = torch.relu(x)

loss = y.sum()
loss.backward()

print(x.grad)
