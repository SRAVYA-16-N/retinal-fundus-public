"""Chunked CPU implementation of VMamba's selective scan: same recurrence, far fewer Python steps.

VMamba's reference `csms6s.selective_scan_torch` evaluates, per channel d and state n,

    x_t = exp(delta_t * A) * x_{t-1} + delta_t * B_t * u_t,      y_t = sum_n x_t * C_t  (+ D * u_t)

with one Python iteration per token (9,216 iterations per scan at stage 1 for a 384 x 384 input), which makes it
~88 % of a CPU forward pass. This module computes the *same* recurrence in chunks of T tokens:

1. inside every chunk, all chunks in parallel, the recurrence runs from a zero state (T sequential steps);
2. the chunk-final states are chained across chunks (L / T sequential steps), carrying x into each chunk;
3. the carried state enters chunk position t with the factor exp(sum_{k<=t} delta_k A) (exact product of the decays,
   computed as the exponential of a sum of their logarithms, which are exactly `delta * A`).

So ~T + L/T steps instead of L. Inputs, outputs, dtypes and the `oflex` contract are those of the reference. The only
difference is floating-point rounding order (step 3), checked against the reference in tests/test_app.py and against the
saved GPU predictions by scripts/verify_vmamba_cpu.py. Inference only: it is never used for training.
"""

from __future__ import annotations

import math

import torch


def selective_scan_chunked(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True, oflex=True, *args,
                           chunk: int | None = None, **kwargs):
    dtype_in = u.dtype
    Batch, K, N, L = B.shape
    KC = u.shape[1]
    Cdim = KC // K
    if delta_bias is not None:
        delta = delta + delta_bias[..., None]
    if delta_softplus:
        delta = torch.nn.functional.softplus(delta)
    u, delta, A, B, C = u.float(), delta.float(), A.float(), B.float(), C.float()
    B = B.view(Batch, K, 1, N, L).expand(Batch, K, Cdim, N, L).reshape(Batch, KC, N, L)
    C = C.view(Batch, K, 1, N, L).expand(Batch, K, Cdim, N, L).reshape(Batch, KC, N, L)

    T = chunk or max(16, int(math.sqrt(L)))
    nc = -(-L // T)
    pad = nc * T - L
    log_a = delta[:, :, None, :] * A[None, :, :, None]           # (B, KC, N, L) = log of the per-step decay
    b = (delta * u)[:, :, None, :] * B                            # (B, KC, N, L)
    if pad:
        log_a = torch.nn.functional.pad(log_a, (0, pad))           # decay 1, input 0: padded steps change nothing
        b = torch.nn.functional.pad(b, (0, pad))
    # Step-major layout (T, nc, Batch, KC, N): every per-step slice below is one contiguous block.
    log_a = log_a.view(Batch, KC, N, nc, T).permute(4, 3, 0, 1, 2).contiguous()
    b = b.view(Batch, KC, N, nc, T).permute(4, 3, 0, 1, 2).contiguous()
    a = torch.exp(log_a)

    # 1. local recurrence inside every chunk (all chunks at once) from a zero state
    xl = torch.empty_like(b)
    x = torch.zeros_like(b[0])
    for t in range(T):
        x = torch.addcmul(b[t], a[t], x)
        xl[t] = x
    # 2. carry the true state across chunks
    decay = torch.exp(torch.cumsum(log_a, dim=0))                 # prod_{k<=t} a_k within each chunk
    carry = torch.empty_like(xl[0])                               # (nc, Batch, KC, N): state entering each chunk
    s = torch.zeros_like(carry[0])
    for k in range(nc):
        carry[k] = s
        s = torch.addcmul(xl[-1, k], decay[-1, k], s)
    # 3. full state = local state + carried state decayed to each position
    xs = torch.addcmul(xl, decay, carry.unsqueeze(0))             # (T, nc, Batch, KC, N)
    xs = xs.permute(2, 3, 4, 1, 0).reshape(Batch, KC, N, nc * T)[..., :L]
    y = (xs * C).sum(dim=2)                                       # (B, KC, L)
    out = y if D is None else y + u * D.float().unsqueeze(-1)
    return out if oflex else out.to(dtype=dtype_in)
