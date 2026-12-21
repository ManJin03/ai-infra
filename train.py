import torch
import torch.nn as nn
import logging

from model import MLP
from utils import Timer


def train(model, loader, criterion, optimizer, epochs) :
    logging.info(f"batch_size={loader.batch_size},lr={optimizer.param_groups[0]['lr']},epochs={epochs}")
    with Timer("training") :
        for epoch in range(epochs) :
            total_loss = 0
            for batch_x, batch_y in loader :
                optimizer.zero_grad()
                prediction = model(batch_x)
                loss = criterion(prediction, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss * batch_x.size(0)
            if (epoch + 1) % 10 == 0 :
                logging.info(f"Epoch {epoch + 1}/{epochs} | Loss {(total_loss / len(loader.dataset)):.6f}")


if __name__ == "__main__" :
    from torch.utils.data import TensorDataset

    torch.manual_seed(42)
    epochs = 100
    count = 64
    limit = 5
    x = torch.linspace(-limit, limit, 1000).reshape(-1, 1).to('cuda')
    target = x ** 2
    x_norm = x / limit
    target_norm = target / (limit ** 2)
    dataset = TensorDataset(x_norm, target_norm)
    loader = torch.utils.data.DataLoader(dataset, batch_size = 32, shuffle = True)
    model = MLP(count).to('cuda')
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr = 0.01)
    train(model, loader, criterion, optimizer, epochs)

    import matplotlib.pyplot as plt

    test_x = torch.linspace(-limit * 2, limit * 2, 1000).reshape(-1, 1).to('cuda')

    with torch.no_grad() :
        prediction = model(test_x / limit) * (limit ** 2)
        mask = test_x.abs() <= limit

        loss_in = criterion(prediction[mask], test_x[mask] ** 2)
        loss_out = criterion(prediction[~mask], test_x[~mask] ** 2)
        print(loss_in)
        print(loss_out)

    plt.plot(test_x.cpu().numpy(), test_x.pow(2).cpu().numpy(), label = "Real")
    plt.plot(test_x.cpu().numpy(), prediction.cpu().numpy(), label = "Prediction")

    plt.axvline(-limit, linestyle = "--")
    plt.axvline(limit, linestyle = "--")

    plt.legend()
    plt.grid()
    plt.savefig(f"{"."}/mup.png", dpi = 150, bbox_inches = "tight")
    plt.show()
    plt.close()
