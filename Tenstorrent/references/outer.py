# Reference problem: outer
# Category: binary
# Shapes:
#   [1, 1, 32, 1], [1, 1, 1, 32]
#   [1, 1, 64, 1], [1, 1, 1, 128]
#   [32, 1, 1, 1], [1, 32, 1, 1]

import ttnn

def reference(a,b):
    return ttnn.outer(a, b)

import torch
def get_inputs():
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 32, 1), dtype=torch.bfloat16)), (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 1, 32), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 64, 1), dtype=torch.bfloat16)), (-1.0 + (1.0 - -1.0) * torch.rand((1, 1, 1, 128), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((32, 1, 1, 1), dtype=torch.bfloat16)), (-1.0 + (1.0 - -1.0) * torch.rand((1, 32, 1, 1), dtype=torch.bfloat16))
