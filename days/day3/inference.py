import torch
from model import MLP

if __name__ == '__main__' :
    checkpoint = torch.load(f"mlp.pth")
    limit = checkpoint["limit"]
    model = MLP(checkpoint["hidden_size"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to("cuda")

    test = torch.tensor([
        [-4], [-2], [0], [2], [4], [6]
    ], dtype = torch.float).to("cuda")
    test_norm = test / limit
    with torch.inference_mode() :
        prediction = model(test_norm) * (limit ** 2)
        print(prediction)
