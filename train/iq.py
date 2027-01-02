"""Pure-PyTorch decoder for the six GGML IQ quantization types used by
served routed experts (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ1_M).
Formats match ggml-quants.c; lookup grids come from gguf-py.
"""
from __future__ import annotations

import functools

import torch

BLOCK = 256
BYTES = {16: 66, 17: 74, 18: 98, 21: 110, 22: 82, 29: 56}


@functools.lru_cache(None)
def tables(typ: int, device: torch.device):
    """Return (grid f32, 128 packed sign patterns as +-1 f32) on `device`."""
    import numpy as np
    from gguf import quants as P

    cls = {
        16: P.IQ2_XXS,
        17: P.IQ2_XS,
        18: P.IQ3_XXS,
        21: P.IQ3_S,
        22: P.IQ2_S,
        29: P.IQ1_M,
    }[typ]
    cls.init_grid()
    k = np.frombuffer(P.IQ2_XXS.ksigns, np.uint8)
    signs_128 = 1.0 - 2.0 * ((k[:, None] >> np.arange(8)) & 1)
    return (
        torch.tensor(cls.grid[0, 0], device=device),
        torch.tensor(signs_128, dtype=torch.float32, device=device),
    )


@functools.lru_cache(None)
def signs(device: torch.device) -> torch.Tensor:
    """Byte -> its eight bits as +-1, lowest bit first; a set bit is minus."""
    bits = (
        torch.arange(256, device=device)[:, None]
        >> torch.arange(8, device=device)
    ) & 1
    return 1.0 - 2.0 * bits.float()


@functools.lru_cache(None)
def signed_grid(typ: int, device: torch.device) -> torch.Tensor:
    """IQ3_S: (entry * 16 + four sign bits) -> four signed values."""
    g, _ = tables(typ, device)
    return (g[:, None] * signs(device)[:16, :4]).flatten(0, 1)


def nibbles(x: torch.Tensor) -> torch.Tensor:
    return torch.stack([x & 15, x >> 4], -1).flatten(-2).float()


def u32(x: torch.Tensor) -> torch.Tensor:
    """(..., 4k) uint8 -> (..., k) int64."""
    x = x.unflatten(-1, (-1, 4)).long()
    return x[..., 0] | (x[..., 1] << 8) | (x[..., 2] << 16) | (x[..., 3] << 24)


def decode(typ: int, raw: torch.Tensor) -> torch.Tensor:
    """Decode raw uint8 (n * BYTES[typ]) -> float32 (n * 256)."""
    b = raw.view(-1, BYTES[typ])
    grid, ks = tables(typ, b.device)
    if typ == 29:  # IQ1_M
        qs, qh = b[:, :32], b[:, 32:48]
        sc = b[:, 48:].unflatten(-1, (4, 2)).int()
        sc = sc[..., 0] | (sc[..., 1] << 8)
        d = (
            ((sc >> 12) << torch.tensor([0, 4, 8, 12], device=b.device))
            .sum(1)
            .short()
            .view(torch.float16)
            .float()
        )
        s = (
            (sc[..., None] >> torch.tensor([0, 3, 6, 9], device=b.device)) & 7
        ).flatten(1)
        h = torch.stack([qh & 15, qh >> 4], -1).flatten(1)
        g = grid[qs.int() | ((h & 7).int() << 8)]
        shift = torch.where((h & 8) == 0, 0.125, -0.125)
        scale = (d[:, None] * (2 * s + 1)).repeat_interleave(2, 1)[..., None]
        return (scale * (g + shift[..., None])).flatten()

    d = b[:, :2].contiguous().view(torch.float16).float()
    if typ == 16:  # IQ2_XXS
        q = b[:, 2:].unflatten(-1, (8, 8))
        s, g = u32(q[..., 4:])[..., 0], grid[q[..., :4].int()]
        db = d * (0.5 + (s >> 28).float()) * 0.25
        sign = ks[
            (s[..., None] >> torch.tensor([0, 7, 14, 21], device=b.device)) & 127
        ]
        return (db[..., None, None] * g * sign).flatten()
    if typ == 18:  # IQ3_XXS
        s = u32(b[:, 66:])
        g = grid[b[:, 2:66].int()].unflatten(1, (8, 8))
        db = d * (0.5 + (s >> 28).float()) * 0.5
        sign = ks[
            (s[..., None] >> torch.tensor([0, 7, 14, 21], device=b.device)) & 127
        ]
        return (
            db[..., None, None] * g.flatten(2).unflatten(-1, (4, 8)) * sign
        ).flatten()
    if typ == 17:  # IQ2_XS
        q = b[:, 2:66].unflatten(-1, (32, 2)).int()
        q = q[..., 0] | (q[..., 1] << 8)
        db = d * (0.5 + nibbles(b[:, 66:])) * 0.25
        return (
            db.repeat_interleave(2, 1)[..., None] * grid[q & 511] * ks[q >> 9]
        ).flatten()
    if typ == 22:  # IQ2_S
        hi = (
            (
                b[:, 66:74, None]
                >> torch.tensor([0, 2, 4, 6], device=b.device, dtype=torch.uint8)
            )
            & 3
        ).flatten(1)
        q = b[:, 2:34].int() | (hi.int() << 8)
        db = d * (0.5 + nibbles(b[:, 74:])) * 0.25
        return (
            (db.repeat_interleave(2, 1)[..., None] * grid[q])
            .mul_(signs(b.device)[b[:, 34:66].int()])
            .flatten()
        )
    if typ != 21:  # IQ3_S
        raise ValueError(f"unsupported IQ quantization type {typ}")
    hi = (
        (b[:, 66:74, None] >> torch.arange(8, device=b.device, dtype=torch.uint8))
        & 1
    ).flatten(1)
    q = b[:, 2:66].int() | (hi.int() << 8)
    db = d * (1.0 + 2.0 * nibbles(b[:, 106:]))
    sign = torch.stack([b[:, 74:106] & 15, b[:, 74:106] >> 4], -1).flatten(1).int()
    return (
        signed_grid(typ, b.device)[(q << 4) | sign]
        .flatten(1)
        .unflatten(-1, (db.shape[1], -1))
        .mul_(db[..., None])
        .flatten()
    )
