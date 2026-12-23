import torch
from torch.profiler import profile, ProfilerActivity


@torch.inference_mode()
def profile_model(model, x) :
    for _ in range(20) :
        model(x)

    torch.cuda.synchronize()

    with profile(
            activities = [
                ProfilerActivity.CPU,
                ProfilerActivity.CUDA
            ],
            record_shapes = True,
    ) as prof :
        for _ in range(10) :
            model(x)

        torch.cuda.synchronize()

    print(prof.key_averages().table(
        sort_by = "self_cuda_time_total",
        row_limit = 20
    ))


if __name__ == "__main__" :
    pass
