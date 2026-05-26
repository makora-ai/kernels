# Reference problem: softmax_backward
# Category: eltwise_reduction
# Shapes:
#   [1, 1, 32, 32], [1, 1, 32, 32]
#   [2, 16, 256, 256], [2, 16, 256, 256]
#   [2, 32, 512, 512], [2, 32, 512, 512]

import ttnn
# @eval-presets(atol=0.1, rtol=0.1)
def reference(y, grad, dim: int = -1):
    # softmax backward: dx = y * (grad - sum(y * grad, dim=softmax_axis, keepdim=True))
    return ttnn.multiply(y, ttnn.subtract(grad, ttnn.sum(ttnn.multiply(y, grad), dim=dim, keepdim=True)))

import torch
def get_inputs():
    yield torch.rand((1, 1, 32, 32), dtype=torch.bfloat16), (-1.0 + 2.0 * torch.rand((1, 1, 32, 32), dtype=torch.bfloat16))
    yield torch.rand((2, 16, 256, 256), dtype=torch.bfloat16), (-1.0 + 2.0 * torch.rand((2, 16, 256, 256), dtype=torch.bfloat16))
    yield torch.rand((2, 32, 512, 512), dtype=torch.bfloat16), (-1.0 + 2.0 * torch.rand((2, 32, 512, 512), dtype=torch.bfloat16))
