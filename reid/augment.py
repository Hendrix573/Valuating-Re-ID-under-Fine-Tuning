"""GPU-side image views on [0,1] tensors (B,3,H,W).

Used in two places with the same code path:
  * evaluation-time attacks (style-normalising TTA, partial-body queries), and
  * training-time EOT forgetting (ours), so the defence sees the attack family.
View names: plain, flip, gray, jit<k>, upper, lower, erase, rand (one random non-plain view).
"""
import zlib

import torch
import torch.nn.functional as F

_GRAY_W = (0.299, 0.587, 0.114)
RANDOM_POOL = ("flip", "gray", "jit", "upper", "lower", "erase")


def _gray(x):
    w = x.new_tensor(_GRAY_W).view(1, 3, 1, 1)
    return (x * w).sum(1, keepdim=True).expand(-1, 3, -1, -1)


def _uniform(gen, n, lo, hi, device):
    return (torch.rand(n, generator=gen) * (hi - lo) + lo).to(device).view(n, 1, 1, 1)


def jitter(x, gen, strength=0.4):
    n = x.shape[0]
    b = _uniform(gen, n, 1 - strength, 1 + strength, x.device)
    c = _uniform(gen, n, 1 - strength, 1 + strength, x.device)
    s = _uniform(gen, n, 1 - strength, 1 + strength, x.device)
    x = x * b
    m = _gray(x).mean((2, 3), keepdim=True)
    x = (x - m) * c + m
    g = _gray(x)
    x = (x - g) * s + g
    return x.clamp(0, 1)


def crop_resize(x, top, bottom):
    h, w = x.shape[-2:]
    part = x[:, :, int(top * h):max(int(bottom * h), int(top * h) + 1)]
    return F.interpolate(part, size=(h, w), mode="bilinear", align_corners=False)


def erase(x, gen, frac=0.3):
    """Occlude a random rectangle covering `frac` of the image with grey."""
    x = x.clone()
    n, _, h, w = x.shape
    eh, ew = int(h * frac ** 0.5), int(w * frac ** 0.5)
    ys = torch.randint(0, h - eh + 1, (n,), generator=gen)
    xs = torch.randint(0, w - ew + 1, (n,), generator=gen)
    for i in range(n):
        x[i, :, ys[i]:ys[i] + eh, xs[i]:xs[i] + ew] = 0.5
    return x


def apply_view(x, name, seed=0):
    """Deterministic for a given (name, seed) so that query/gallery passes are reproducible."""
    if name == "plain":
        return x
    gen = torch.Generator().manual_seed(zlib.crc32(f"{name}|{seed}".encode()))
    if name == "rand":
        name = RANDOM_POOL[int(torch.randint(0, len(RANDOM_POOL), (1,), generator=gen))]
        if name == "jit":
            name = "jit0"
    if name == "flip":
        return x.flip(-1)
    if name == "gray":
        return _gray(x).contiguous()
    if name.startswith("jit"):
        return jitter(x, gen)
    if name == "upper":
        return crop_resize(x, 0.0, 0.5)
    if name == "lower":
        return crop_resize(x, 0.5, 1.0)
    if name == "erase":
        return erase(x, gen)
    raise ValueError(f"unknown view {name}")
