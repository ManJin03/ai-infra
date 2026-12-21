import torch
import torch.nn as nn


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
