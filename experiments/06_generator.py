import torch

x = torch.linspace(-2, 2, 1000).reshape(-1, 1)
y = x ** 2


def batches(x, y, batch_size) :
    for i in range(0, len(x), batch_size) :
        yield x[i :i + batch_size], y[i :i + batch_size]


for batch_x, batch_y in batches(x, y, 32) :
    print(batch_x.shape, batch_y.shape)
