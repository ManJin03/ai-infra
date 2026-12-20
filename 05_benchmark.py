import torch, time

sizes = [10, 64, 128, 256, 512, 1024, 2048, 4096]


def benchmark_cpu(size, repeat: int) :
    x = torch.randn(size, size)
    y = torch.randn(size, size)
    for _ in range(5) :
        x @ y
    cputime = [0.0] * repeat
    for i in range(repeat) :
        start = time.perf_counter()
        z = x @ y
        end = time.perf_counter()
        cputime[i] = end - start
    print("cpu:", size, sum(cputime) / len(cputime))


def benchmark_gpu(size, repeat) :
    x = torch.randn(size, size).to("cuda")
    y = torch.randn(size, size).to("cuda")
    for _ in range(5) :
        x @ y
    cputime = [0.0] * repeat
    for i in range(repeat) :
        torch.cuda.synchronize()
        start = time.perf_counter()
        z = x @ y
        torch.cuda.synchronize()
        end = time.perf_counter()
        cputime[i] = end - start
    print("gpu:", size, sum(cputime) / len(cputime))


def benchmark_gpu_transfer(size, repeat) :
    x = torch.randn(size, size)
    y = torch.randn(size, size)

    def run() :
        gx = x.to("cuda")
        gy = y.to("cuda")
        return (gx @ gy).cpu()

    for _ in range(5) :
        run()
    cputime = [0.0] * repeat
    for i in range(repeat) :
        start = time.perf_counter()
        z = run()
        end = time.perf_counter()
        cputime[i] = end - start
    print("gpu+transfer:", size, sum(cputime) / len(cputime))


def bench_gpu(size, repeat) :
    x = torch.randn(size, size).to("cuda")
    y = torch.randn(size, size).to("cuda")
    for _ in range(5) :
        x @ y

    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat) :
        x = x @ y
    torch.cuda.synchronize()
    end = time.perf_counter()
    print("gpu:", size, end - start)


def bench_gpu_1(size, repeat) :
    x = torch.randn(size, size).to("cuda")
    y = torch.randn(size, size).to("cuda")
    for _ in range(5) :
        x @ y
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat) :
        x = x @ y
        torch.cuda.synchronize()
    end = time.perf_counter()
    print("gpu:", size, end - start)


for size in sizes :
    bench_gpu(size, repeat = 500)
    bench_gpu_1(size, repeat = 500)
#benchmark_cpu(size, repeat = int(4096 * 30 / size))
# benchmark_gpu(size, repeat = int(4096 * 30 / size))
#benchmark_gpu_transfer(size, repeat = int(4096 * 30 / size))
