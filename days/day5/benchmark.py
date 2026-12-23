import torch, random, statistics


@torch.inference_mode()
def benchmark(model, inputs, use_amp = False, warmup = 20,
              iterations = 100, name = "model") :
    with torch.autocast(
            device_type = "cuda",
            dtype = torch.float16,
            enabled = use_amp
    ) :
        # Warmup
        for _ in range(warmup) :
            model(inputs)
        batch_size = inputs.size(0)
        avg_times = []
        for _ in range(5) :
            # Benchmark
            baseline = torch.cuda.memory_allocated()
            start_time = torch.cuda.Event(enable_timing = True)
            end_time = torch.cuda.Event(enable_timing = True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start_time.record()
            for _ in range(iterations) :
                model(inputs)
            end_time.record()
            end_time.synchronize()
            peak = torch.cuda.max_memory_allocated()
            extra = (peak - baseline) / 1024 ** 2
            elapsed_time = start_time.elapsed_time(end_time)
            avg_times.append(elapsed_time / iterations)

        midtime = statistics.median(avg_times)

        print(f"Model name: {name}")
        print(f"Batch size: {batch_size}")
        print(f"Max memory allocated: {torch.cuda.max_memory_allocated() / 1024 ** 2:.2f} MB")
        print(f"extra memory: {extra:.2f} MB")
        print(f"Min inference time: {min(avg_times):.2f} ms")
        print(f"Max inference time: {max(avg_times):.2f} ms")
        print(f"Average inference time: {statistics.mean(avg_times):.2f} ms")
        print(f"Median inference time: {midtime:.2f} ms")
        print(f"Std inference time: {statistics.stdev(avg_times):.2f} ms")
        print(f"Throughput: {batch_size / (midtime / 1000):.2f} images/s")


def comp(old_model, new_model, input) :
    with torch.inference_mode() :
        y1 = old_model(input)
        y2 = new_model(input)

        diff = (y1 - y2).abs()

        print("Max error:", diff.max().item())
        print("Mean error:", diff.mean().item())
        print("Output shape:", y2.shape)


if __name__ == "__main__" :
    from torchvision.models import resnet18, ResNet18_Weights

    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights = weights)
    model.eval().to("cuda")
    inputs = torch.randn(32, 3, 224, 224).to("cuda")
    benchmark(model, inputs, name = "FP32")
    benchmark(model, inputs, use_amp = True, name = "AMP")
    model.half()
    inputs = inputs.half()
    benchmark(model, inputs, name = "FP16")
