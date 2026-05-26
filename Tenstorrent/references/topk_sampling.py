# Reference problem: topk_sampling
# Category: sampling_fused
# Shapes:
#   [1, 32000], 32, 0.8
#   [4, 32000], 32, 1.0
#   [32, 50304], 64, 0.7

import ttnn
def reference(logits, k: int, temperature: float):
    scaled = ttnn.mul(logits, 1.0 / temperature)
    values, indices = ttnn.topk(scaled, k=k, dim=-1)
    probs = ttnn.softmax(values, dim=-1)
    return indices, probs

import torch
def get_inputs():
    yield (-5.0 + 10.0 * torch.rand((1, 32000), dtype=torch.bfloat16)), 32, 0.8
    yield (-5.0 + 10.0 * torch.rand((4, 32000), dtype=torch.bfloat16)), 32, 1.0
    yield (-5.0 + 10.0 * torch.rand((32, 50304), dtype=torch.bfloat16)), 64, 0.7
