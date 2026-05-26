# Reference problem: matmul_transpose_a
# Category: matmul_fused
# Shapes:
#   [32, 32], [32, 32]
#   [128, 128], [128, 128]
#   [4, 1024, 1024], [4, 1024, 1024]
#   [2, 1, 2048, 2048], [2, 1, 2048, 2048]

import ttnn
# @eval-presets(atol=0.1, rtol=0.1)
def reference(a, b):
    # Compute the matmul in fp32 to give a tighter "ground truth" reference,
    # then cast back to bf16. Inputs stay bf16; only the result path changes.
    a_fp32 = ttnn.typecast(a, ttnn.float32)
    b_fp32 = ttnn.typecast(b, ttnn.float32)
    out_fp32 = ttnn.matmul(a_fp32, b_fp32, transpose_a=True)
    return ttnn.typecast(out_fp32, ttnn.bfloat16)

import torch
def get_inputs():
    yield (-1.0 + 2.0 * torch.rand((32, 32), dtype=torch.bfloat16)), (-1.0 + 2.0 * torch.rand((32, 32), dtype=torch.bfloat16))
    yield (-1.0 + 2.0 * torch.rand((128, 128), dtype=torch.bfloat16)), (-1.0 + 2.0 * torch.rand((128, 128), dtype=torch.bfloat16))
    yield (-1.0 + 2.0 * torch.rand((4, 1024, 1024), dtype=torch.bfloat16)), (-1.0 + 2.0 * torch.rand((4, 1024, 1024), dtype=torch.bfloat16))
    yield (-1.0 + 2.0 * torch.rand((2, 1, 2048, 2048), dtype=torch.bfloat16)), (-1.0 + 2.0 * torch.rand((2, 1, 2048, 2048), dtype=torch.bfloat16))
