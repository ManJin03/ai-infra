import torch, random, statistics
from torchvision.models import resnet18, ResNet18_Weights


@torch.inference_mode()
def benchmark(model, inputs, use_amp = False, warmup = 20, iterations = 100) :
    with torch.autocast(
            device_type = "cuda",
            dtype = torch.float16,
            enabled = use_amp
    ) :
        # Warmup
        for _ in range(warmup) :
            model(inputs)
        # Benchmark
        start_time = torch.cuda.Event(enable_timing = True)
        end_time = torch.cuda.Event(enable_timing = True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start_time.record()
        for _ in range(iterations) :
            model(inputs)
        end_time.record()
        end_time.synchronize()
        elapsed_time_ms = start_time.elapsed_time(end_time)

        batch_size = inputs.size(0)
        avg_time = elapsed_time_ms / iterations
        print(f"Batch size: {batch_size}")
        print(f"Memory allocated: {torch.cuda.memory_allocated() / 1024 ** 2:.2f} MB")
        print(f"Max memory allocated: {torch.cuda.max_memory_allocated() / 1024 ** 2:.2f} MB")
        print(f"Memory reserved: {torch.cuda.memory_reserved() / 1024 ** 2:.2f} MB")
        print(f"Average inference time: {avg_time:.2f} ms")
        print(f"Throughput: {batch_size / (avg_time / 1000):.2f} images/s")
        return batch_size / (avg_time / 1000)


if __name__ == "__main__" :
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights = weights)
    model.eval().to("cuda")

    batch_sizes = [1, 8, 20, 32]
    data = {i : [] for i in batch_sizes}
    #for _ in range(5) :
    #random.shuffle(batch_sizes)
    for batch_size in batch_sizes :
        inputs = torch.randn(
            batch_size, 3, 224, 224,
            device = "cuda"
        )
        throughput = benchmark(model, inputs)
        benchmark(model, inputs, use_amp = True)
        data[batch_size].append(throughput)
