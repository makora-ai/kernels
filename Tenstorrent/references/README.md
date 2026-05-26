# Tenstorrent Reference Problems

This directory contains 38 operator reference definitions used as problem inputs to MakoraGenerate for Tenstorrent.

Each file defines a `reference(...)` function (in `ttnn` directly, or in `torch` for ops without a direct ttnn equivalent) plus a `get_inputs()` generator that yields tensors at the shapes the op is benchmarked over.

## binary (5)

- [`atan2.py`](atan2.py)
- [`isclose.py`](isclose.py)
- [`nextafter.py`](nextafter.py)
- [`outer.py`](outer.py)
- [`remainder.py`](remainder.py)

## unary (8)

- [`digamma.py`](digamma.py)
- [`glu.py`](glu.py)
- [`lgamma.py`](lgamma.py)
- [`multigammaln.py`](multigammaln.py)
- [`polygamma.py`](polygamma.py)
- [`reglu.py`](reglu.py)
- [`swiglu.py`](swiglu.py)
- [`triu.py`](triu.py)

## matmul fused (5)

- [`matmul_fused_activation.py`](matmul_fused_activation.py)
- [`matmul_transpose_a.py`](matmul_transpose_a.py)
- [`matmul_transpose_ab.py`](matmul_transpose_ab.py)
- [`matmul_transpose_activation.py`](matmul_transpose_activation.py)
- [`matmul_transpose_b.py`](matmul_transpose_b.py)

## matmul reduction fused (2)

- [`matmul_reduction.py`](matmul_reduction.py)
- [`matmul_sum_over_groups.py`](matmul_sum_over_groups.py)

## sampling fused (2)

- [`sampling_composite.py`](sampling_composite.py)
- [`topk_sampling.py`](topk_sampling.py)

## eltwise reduction (16)

- [`atan_mean_high_channel.py`](atan_mean_high_channel.py)
- [`atan_mean_square.py`](atan_mean_square.py)
- [`atan_mean_tall.py`](atan_mean_tall.py)
- [`atan_mean_wide.py`](atan_mean_wide.py)
- [`log_max_high_channel.py`](log_max_high_channel.py)
- [`log_max_square.py`](log_max_square.py)
- [`log_max_tall.py`](log_max_tall.py)
- [`log_max_wide.py`](log_max_wide.py)
- [`NormalizeHw.py`](NormalizeHw.py)
- [`sigmoid_min_high_channel.py`](sigmoid_min_high_channel.py)
- [`sigmoid_min_square.py`](sigmoid_min_square.py)
- [`sigmoid_min_tall.py`](sigmoid_min_tall.py)
- [`sigmoid_min_wide.py`](sigmoid_min_wide.py)
- [`softmax_backward.py`](softmax_backward.py)
- [`StdHw.py`](StdHw.py)
- [`VarHw.py`](VarHw.py)
