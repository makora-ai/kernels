# Reference problem: atan_mean_square
# Category: eltwise_reduction
# Shapes:
#   [1, 1, 2048, 2048]
#   [1, 1, 1024, 1024]
#   [1, 1, 512, 512]
#   [1, 1, 256, 256]

import ttnn
def reference(a: ttnn.Tensor) -> ttnn.Tensor:
    x = ttnn.atan(a)
    return ttnn.mean(x)

import torch
def get_inputs():
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 2048, 2048), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 1024, 1024), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 512, 512), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 256, 256), dtype=torch.bfloat16))
