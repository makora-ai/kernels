# Reference problem: sampling_composite
# Category: sampling_fused
# Shapes:
#   [1, 32000], [1, 128]
#   [4, 32000], [4, 256]
#   [8, 50304], [8, 512]

import torch
def reference(logits, input_ids, temperature: float, top_k: int, top_p: float, repetition_penalty: float):
    logits = logits.clone().to(torch.float32)
    # repetition penalty on tokens already in input_ids (per-row)
    seen = torch.zeros_like(logits, dtype=torch.bool)
    seen.scatter_(-1, input_ids.to(torch.int64), True)
    logits = torch.where(seen & (logits > 0), logits / repetition_penalty, logits)
    logits = torch.where(seen & (logits <= 0), logits * repetition_penalty, logits)
    # temperature
    logits = logits / temperature
    # top-k: keep only the top-k entries, mask the rest to -inf
    topk_vals, _ = torch.topk(logits, k=top_k, dim=-1)
    kth = topk_vals[..., -1:].expand_as(logits)
    neg_inf = torch.full_like(logits, float("-inf"))
    logits = torch.where(logits < kth, neg_inf, logits)
    # top-p: sort, cum-softmax, drop the tail beyond p
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    cumprobs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    sorted_drop = cumprobs > top_p
    sorted_drop[..., 1:] = sorted_drop[..., :-1].clone()
    sorted_drop[..., 0] = False
    drop_mask = torch.zeros_like(logits, dtype=torch.bool)
    drop_mask.scatter_(-1, sorted_idx, sorted_drop)
    logits = torch.where(drop_mask, neg_inf, logits)
    return logits.to(torch.bfloat16)

def get_inputs():
    yield (-5.0 + 10.0 * torch.rand((1, 32000), dtype=torch.bfloat16)), torch.randint(0, 32000, (1, 128), dtype=torch.uint32), 0.8, 50, 0.95, 1.1
    yield (-5.0 + 10.0 * torch.rand((4, 32000), dtype=torch.bfloat16)), torch.randint(0, 32000, (4, 256), dtype=torch.uint32), 1.0, 64, 0.9, 1.2
    yield (-5.0 + 10.0 * torch.rand((8, 50304), dtype=torch.bfloat16)), torch.randint(0, 50304, (8, 512), dtype=torch.uint32), 0.7, 128, 0.98, 1.05
