import torch
import torch.nn as nn
from torch.utils.data import Dataset, TensorDataset

torch.manual_seed(42)


class MLP(nn.Module) :
    def __init__(self, count) :
        super().__init__()
        self.fc1 = nn.Linear(1, count)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(count, 1)

    def forward(self, x) :
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


count = 64
limit = 5
x = torch.linspace(-limit, limit, 1000).reshape(-1, 1).to('cuda')
target = x ** 2
x_norm = x / limit
target_norm = target / (limit ** 2)
dataset = TensorDataset(x_norm, target_norm)
loader = torch.utils.data.DataLoader(dataset, batch_size = 32, shuffle = False)
model = MLP(count).to('cuda')
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr = 0.01)
print(optimizer.param_groups[0]["lr"])
for epoch in range(100) :
    for batch_x, batch_y in loader :
        optimizer.zero_grad()
        prediction = model(batch_x)
        loss = criterion(prediction, batch_y)
        loss.backward()
        optimizer.step()

import matplotlib.pyplot as plt

test_x = torch.linspace(-limit * 2, limit * 2, 1000).reshape(-1, 1).to('cuda')

with torch.no_grad() :
    prediction = model(test_x / limit) * (limit ** 2)
    mask = test_x.abs() <= limit

    loss_in = criterion(prediction[mask], test_x[mask] ** 2)
    loss_out = criterion(prediction[~mask], test_x[~mask] ** 2)
    print(loss_in, loss_out)

plt.plot(test_x.cpu().numpy(), test_x.pow(2).cpu().numpy(), label = "Real")
plt.plot(test_x.cpu().numpy(), prediction.cpu().numpy(), label = "Prediction")

plt.axvline(-limit, linestyle = "--")
plt.axvline(limit, linestyle = "--")

plt.legend()
plt.grid()
plt.savefig(f"{"."}/mup.png", dpi = 150, bbox_inches = "tight")
plt.show()
plt.close()
