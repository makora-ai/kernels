# Reference problem: polygamma
# Category: unary
# Shapes:
#   [32, 32]
#   [32, 128]
#   [5, 2240, 32]
#   [3, 2, 32, 5600]

import torch    
def reference(a: torch.Tensor, n=3) -> torch.Tensor:
    return torch.polygamma(a, n)

import torch
def get_inputs():
    yield (1.0 + (10.0 - 1.0) * torch.rand((32, 32), dtype=torch.bfloat16))
    yield (1.0 + (10.0 - 1.0) * torch.rand((32, 128), dtype=torch.bfloat16))
    yield (1.0 + (10.0 - 1.0) * torch.rand((5, 2240, 32), dtype=torch.bfloat16))
    yield (1.0 + (10.0 - 1.0) * torch.rand((3, 2, 32, 5600), dtype=torch.bfloat16))

# --- aux_code ---
import ttnn
def reference(a: ttnn.Tensor, n=3) -> ttnn.Tensor:
    return ttnn.polygamma(a, n)
