# Reference problem: glu
# Category: unary
# Shapes:
#   [32, 32, 32, 64]
#   [3, 2, 32, 4096]

import ttnn
def reference(a: ttnn.Tensor) -> ttnn.Tensor:
    return ttnn.glu(a)

import torch
def get_inputs():
    yield (-1.0 + (1.0 - -1.0) * torch.rand((32, 32, 32, 64), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((3, 2, 32, 4096), dtype=torch.bfloat16))
