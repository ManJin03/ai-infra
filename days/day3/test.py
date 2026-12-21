import torch
from model import MLP

if __name__ == '__main__' :
    test = False
    if test :
        checkpoint = torch.load(f"mlp.pth")
        limit = checkpoint["limit"]
        model = MLP(checkpoint["hidden_size"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to("cuda")

        test = torch.tensor([
            [-4], [-2], [0], [2], [4], [6]
        ], dtype = torch.float).to("cuda")
        test = test / limit
    else :
        model = torch.nn.Sequential(
            torch.nn.Linear(4, 16),
            torch.nn.ReLU(),
            torch.nn.Dropout(p = 0.5),
            torch.nn.Linear(16, 1)
        )

        test = torch.ones(1, 4)


    def p(output) :
        print(output)
        print(model.training)
        print(torch.is_grad_enabled())
        print(torch.is_inference_mode_enabled())
        print(output.requires_grad)
        print(output.grad_fn)
        print(output.is_inference())


    def t1() :
        model.train()
        output = model(test)
        p(output)


    t1()
    print("done")


    def t2() :
        model.eval()
        output = model(test)
        p(output)


    t2()
    print("done")


    def t3() :
        model.eval()
        with torch.no_grad() :
            output = model(test)
            p(output)


    t3()
    print("done")


    def t4() :
        model.eval()
        with torch.inference_mode() :
            output = model(test)
            p(output)


    t4()
    print("done")
