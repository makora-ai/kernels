# Reference problem: nextafter
# Category: binary
# Shapes:
#   [32, 32], [32, 32]
#   [4, 384], [4, 384]
#   [4, 384, 4096], [4, 384, 4096]
#   [4, 1, 384, 4096], [4, 1, 384, 4096]

import ttnn

def reference(a,b):
    return ttnn.nextafter(a, b)

import torch
def get_inputs():
    yield (-1.0 + (1.0 - -1.0) * torch.rand((32, 32), dtype=torch.bfloat16)), (-1.0 + (1.0 - -1.0) * torch.rand((32, 32), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((4, 384), dtype=torch.bfloat16)), (-1.0 + (1.0 - -1.0) * torch.rand((4, 384), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((4, 384, 4096), dtype=torch.bfloat16)), (-1.0 + (1.0 - -1.0) * torch.rand((4, 384, 4096), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((4, 1, 384, 4096), dtype=torch.bfloat16)), (-1.0 + (1.0 - -1.0) * torch.rand((4, 1, 384, 4096), dtype=torch.bfloat16))
