import torch


class MyDataset(torch.utils.data.Dataset) :
    def __init__(self, x, y) :
        self.x = x
        self.y = y

    def __len__(self) :
        return len(self.x)

    def __getitem__(self, index) :
        return self.x[index], self.y[index]


x = torch.linspace(-2, 2, 1000).reshape(-1, 1)
y = x ** 2
dataset = MyDataset(x, y)

loader = torch.utils.data.DataLoader(
    dataset,
    batch_size = 32,
    shuffle = True
)

i = 0
for x, y in loader :
    print(i, x, y)
    if i == 0 :
        for j in range(5) :
            print(x[j])
    i += 1
