# Reference problem: reglu
# Category: unary
# Shapes:
#   [1, 1, 32, 64]
#   [1, 1, 128, 512]
#   [3, 2, 1024, 4096]

import ttnn
def reference(a: ttnn.Tensor, dim: int = -1) -> ttnn.Tensor:
    return ttnn.reglu(a, dim)

import torch
def get_inputs():
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 32, 64), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 128, 512), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((3, 2, 1024, 4096), dtype=torch.bfloat16))
