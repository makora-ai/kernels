# Reference problem: multigammaln
# Category: unary
# Shapes:
#   [32, 32]
#   [32, 128]
#   [5, 2240, 32]

import torch
def reference(a: torch.Tensor) -> torch.Tensor:
    result = torch.lgamma(a)    
    result += torch.lgamma(a - 0.5)
    result += torch.lgamma(a - 1.0)
    result += torch.lgamma(a - 1.5)
    result += 3.434189657547
    return result

import torch
def get_inputs():
    yield (2.5 + (20.0 - 2.5) * torch.rand((32, 32), dtype=torch.bfloat16))
    yield (2.5 + (20.0 - 2.5) * torch.rand((32, 128), dtype=torch.bfloat16))
    yield (2.5 + (20.0 - 2.5) * torch.rand((5, 2240, 32), dtype=torch.bfloat16))

# --- aux_code ---
import ttnn
def reference(a: ttnn.Tensor) -> ttnn.Tensor:
    return ttnn.multigammaln(a)
