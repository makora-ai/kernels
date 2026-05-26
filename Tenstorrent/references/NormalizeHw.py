# Reference problem: NormalizeHw
# Category: eltwise_reduction
# Shapes:
#   [1, 256, 64, 64]
#   [256, 1, 64, 64]
#   [1, 1024, 128, 128]
#   [2048, 1, 128, 128]

import ttnn
def reference(a: ttnn.Tensor) -> ttnn.Tensor:
    x = ttnn.normalize_hw(a)
    return x

import torch
def get_inputs():
    yield (torch.rand((1, 256, 64, 64), dtype=torch.bfloat16))
    yield (torch.rand((256, 1, 64, 64), dtype=torch.bfloat16))
    yield (torch.rand((1, 1024, 128, 128), dtype=torch.bfloat16))
    yield (torch.rand((2048, 1, 128, 128), dtype=torch.bfloat16))
