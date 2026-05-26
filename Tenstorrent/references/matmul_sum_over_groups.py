# Reference problem: matmul_sum_over_groups
# Category: matmul_reduction_fused
# Shapes:
#   [64, 128], [128, 64], [64], 8
#   [256, 512], [512, 256], [256], 16
#   [2048, 1024], [1024, 2048], [2048], 64

import torch
# @eval-presets(atol=0.1, rtol=0.1)
def reference(a, b, group_ids, num_groups: int):
    out = torch.matmul(a, b)
    result = torch.zeros((num_groups, out.shape[-1]), dtype=out.dtype)
    idx = group_ids.to(torch.int64).unsqueeze(-1).expand_as(out)
    return result.scatter_add_(0, idx, out)

def get_inputs():
    yield (-1.0 + 2.0 * torch.rand((64, 128), dtype=torch.bfloat16)), (-1.0 + 2.0 * torch.rand((128, 64), dtype=torch.bfloat16)), torch.randint(0, 8, (64,), dtype=torch.uint32), 8
    yield (-1.0 + 2.0 * torch.rand((256, 512), dtype=torch.bfloat16)), (-1.0 + 2.0 * torch.rand((512, 256), dtype=torch.bfloat16)), torch.randint(0, 16, (256,), dtype=torch.uint32), 16
    yield (-1.0 + 2.0 * torch.rand((2048, 1024), dtype=torch.bfloat16)), (-1.0 + 2.0 * torch.rand((1024, 2048), dtype=torch.bfloat16)), torch.randint(0, 64, (2048,), dtype=torch.uint32), 64
