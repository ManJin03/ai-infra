import torch
from torch.profiler import profile, ProfilerActivity
from torchvision.models import resnet18, ResNet18_Weights

model = resnet18(weights = ResNet18_Weights.DEFAULT)
model.eval().cuda()

inputs = torch.randn(20, 3, 224, 224, device = "cuda")

with torch.inference_mode() :
    # 预热
    for _ in range(20) :
        model(inputs)

    torch.cuda.synchronize()

    # 性能分析
    with profile(
            activities = [
                ProfilerActivity.CPU,
                ProfilerActivity.CUDA,
            ],
            record_shapes = True,
            profile_memory = True,
    ) as prof :
        for _ in range(10) :
            model(inputs)

        torch.cuda.synchronize()

print(
    prof.key_averages(
        group_by_input_shape = True
    ).table(
        sort_by = "self_cuda_time_total",
        row_limit = 20,
        max_name_column_width = 30
    )
)
