# Reference problem: atan_mean_tall
# Category: eltwise_reduction
# Shapes:
#   [1, 1, 2048, 64]
#   [1, 1, 1024, 64]
#   [1, 1, 2048, 32]
#   [1, 1, 1024, 32]

import ttnn
def reference(a: ttnn.Tensor) -> ttnn.Tensor:
    x = ttnn.atan(a)
    return ttnn.mean(x)

import torch
def get_inputs():
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 2048, 64), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 1024, 64), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 2048, 32), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 1024, 32), dtype=torch.bfloat16))
