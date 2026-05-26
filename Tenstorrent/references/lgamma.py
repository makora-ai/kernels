# Reference problem: lgamma
# Category: unary
# Shapes:
#   [32, 32]
#   [32, 128]
#   [5, 2240, 32]

import torch
def reference(a: torch.Tensor) -> torch.Tensor:
    return torch.lgamma(a)

import torch
def get_inputs():
    yield (1.0 + (20.0 - 1.0) * torch.rand((32, 32), dtype=torch.bfloat16))
    yield (1.0 + (20.0 - 1.0) * torch.rand((32, 128), dtype=torch.bfloat16))
    yield (1.0 + (20.0 - 1.0) * torch.rand((5, 2240, 32), dtype=torch.bfloat16))

# --- aux_code ---
import ttnn
def reference(a: ttnn.Tensor) -> ttnn.Tensor:
    return ttnn.lgamma(a)
