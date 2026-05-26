# Reference problem: triu
# Category: unary
# Shapes:
#   [32, 32]
#   [32, 64]
#   [4, 384, 4096]
#   [4, 1, 384, 4096]

import torch
import ttnn
def reference(a: ttnn.Tensor, diag: int = 0) -> ttnn.Tensor:
    return ttnn.triu(a, diagonal=diag)

import torch
def get_inputs():
    yield (-1.0 + (1.0 - -1.0) * torch.rand((32, 32), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((32, 64), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((4, 384, 4096), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((4, 1, 384, 4096), dtype=torch.bfloat16))
