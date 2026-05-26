# Reference problem: swiglu
# Category: unary
# Shapes:
#   [1, 1, 32, 64]
#   [1, 1, 128, 512]
#   [1, 1, 1024, 4096]

import ttnn
def reference(a: ttnn.Tensor) -> ttnn.Tensor:
    return ttnn.swiglu(a)

import torch
def get_inputs():
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 32, 64), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 128, 512), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 1024, 4096), dtype=torch.bfloat16))
