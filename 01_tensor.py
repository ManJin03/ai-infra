import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
A = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
], device = device)

B = torch.zeros(2, 3)

C = torch.randn(2, 3)

print(A)
print(B)
print(C)

print("shape:", A.shape)
print("dtype:", A.dtype)
print("ndim:", A.ndim)
print("device:", A.device)

x = torch.tensor(
    [[1, 2],
     [4, 5]]
)

y = torch.tensor(
    [[1, 2],
     [3, 4], ]
)

print(x @ y)

x = torch.randn(2, 3, 4)
print(x.data_ptr())
y = x.reshape(24)
print(y.data_ptr())

x = torch.randn(2, 3, 4, device = "cpu")
print(x.device)
x = x.to("cuda")
print(x.device)
x = x.to("cpu")
print(x.device)

a = torch.arange(12).reshape(3, 4)
#print(a)
print(a.data_ptr())
print(a.shape)
print(a.stride())
b = a.T
#print(b)
print(b.data_ptr())
print(b.shape)
print(b.stride())
c = b.reshape(2, 3, 2)
print(c)
print(c.data_ptr())
print(c.shape)
print(c.stride())
d = c.view(3, 4)
print(d.data_ptr())
print(d.shape)
print(d.stride())
e = a.transpose(1, 0)
#print(e.data_ptr())
print(e.shape)
print(e.stride())
f = c.permute(1, 2, 0)
print(f)
print(f.data_ptr())
print(f.shape)
print(f.stride())
g = c.transpose(2, 1)
print(g)
print(g.data_ptr())
print(g.shape)
print(g.stride())

x = torch.arange(12).reshape(3, 2, 2)
print(x)
print(x.data_ptr())
print(x.shape)
print(x.stride())
print(x[0])
print(x[:, 1, :])
print(x[0, 0, 0])

a = torch.randn(2, 3)
b = torch.randn(3)
c = a + b
print(a)
print(b)
print(c)

x = torch.tensor(2.0, requires_grad = True)
a = x ** 2
b = 2 * x
y = a * b

print("x:", x)
print("a:", a)
print("b:", b)
print("y:", y)

print("a.grad_fn:", a.grad_fn)
print("b.grad_fn:", b.grad_fn)
print("y.grad_fn:", y.grad_fn)

print("y.grad_fn.next_functions:")
print(y.grad_fn.next_functions)

print(x.grad)
y.backward()
print(x.grad)
