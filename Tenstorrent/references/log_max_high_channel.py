# Reference problem: log_max_high_channel
# Category: eltwise_reduction
# Shapes:
#   [1, 256, 64, 64]
#   [256, 1, 64, 64]
#   [1, 128, 128, 128]
#   [128, 1, 128, 128]

import ttnn
def reference(a: ttnn.Tensor) -> ttnn.Tensor:
    x = ttnn.log(a)
    return ttnn.max(x)

import torch
def get_inputs():
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 256, 64, 64), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((256, 1, 64, 64), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((1, 128, 128, 128), dtype=torch.bfloat16))
    yield (-1.0 + (1.0 - -1.0) * torch.rand((128, 1, 128, 128), dtype=torch.bfloat16))
