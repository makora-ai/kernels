# Reference problem: matmul_transpose_activation
# Category: matmul_fused
# Shapes:
#   [32, 32], [32, 32]
#   [128, 128], [128, 128]
#   [4, 1024, 1024], [4, 1024, 1024]
#   [2, 1, 2048, 2048], [2, 1, 2048, 2048]

import ttnn
# @eval-presets(atol=0.1, rtol=0.1)
def reference(a, b):
    return ttnn.matmul(a, b, transpose_a=True, activation="gelu")

import torch
def get_inputs():
    yield (-1.0 + 2.0 * torch.rand((32, 32), dtype=torch.bfloat16)), (-1.0 + 2.0 * torch.rand((32, 32), dtype=torch.bfloat16))
    yield (-1.0 + 2.0 * torch.rand((128, 128), dtype=torch.bfloat16)), (-1.0 + 2.0 * torch.rand((128, 128), dtype=torch.bfloat16))
    yield (-1.0 + 2.0 * torch.rand((4, 1024, 1024), dtype=torch.bfloat16)), (-1.0 + 2.0 * torch.rand((4, 1024, 1024), dtype=torch.bfloat16))
    yield (-1.0 + 2.0 * torch.rand((2, 1, 2048, 2048), dtype=torch.bfloat16)), (-1.0 + 2.0 * torch.rand((2, 1, 2048, 2048), dtype=torch.bfloat16))
