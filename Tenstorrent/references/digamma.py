# Reference problem: digamma
# Category: unary
# Shapes:
#   [32, 128]
#   [5, 2240, 32]
#   [3, 2, 32, 5600]

import ttnn
def reference(a: ttnn.Tensor) -> ttnn.Tensor:
    return ttnn.digamma(a)

import torch
def get_inputs():
    yield (1.0 + (20.0 - 1.0) * torch.rand((32, 128), dtype=torch.bfloat16))
    yield (1.0 + (20.0 - 1.0) * torch.rand((5, 2240, 32), dtype=torch.bfloat16))
    yield (1.0 + (20.0 - 1.0) * torch.rand((3, 2, 32, 5600), dtype=torch.bfloat16))
