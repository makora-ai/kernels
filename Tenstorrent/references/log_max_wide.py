# Reference problem: log_max_wide
# Category: eltwise_reduction
# Shapes:
#   [1, 1, 64, 2048]
#   [1, 1, 64, 1024]
#   [1, 1, 32, 2048]
#   [1, 1, 32, 1024]

import ttnn
def reference(a: ttnn.Tensor) -> ttnn.Tensor:
    x = ttnn.log(a)
    return ttnn.max(x)

import torch
def get_inputs():
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 64, 2048), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 64, 1024), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 32, 2048), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 32, 1024), dtype=torch.bfloat16))
