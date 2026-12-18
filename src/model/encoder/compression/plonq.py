"""PLONQ prefixes for prefix-aware codec training (model.encoder.codec_prefix_train, 2026-11-18).

Embedded quantisation of a trained mean-scale latent, without new parameters: planes D9 -> D3 -> D1
(step 9, then 3, then 1 = the codec's ordinary rounding). Inside a plane the elements go in
descending integer scale-table index, ties by position, which the receiver recomputes from z.
A prefix (plane, frac, prev) puts the first `frac` of the elements at step `plane` and the rest at
step `prev` (None: the hyperprior mean).

Port of progressive/pcodecs.plonq(index_order=True), values only (training needs no prefix bits),
ordered per row of the batch (one context view) instead of per scene as at evaluation.
"""
import math
import random

import torch

# progressive/exp21_plonq_refine.PTS: the prefixes drawn in training
PREFIX_POINTS = ((9, 1.0, None), (3, 0.06, 9), (3, 1.0, 9), (1, 0.03, 3), (1, 0.06, 3),
                 (1, 0.125, 3), (1, 0.25, 3))
FULL_PROB = 0.3  # share of training forwards that decode the full stream

# compressor.get_scale_table() as plain floats: ordering must not touch the module's buffers,
# since GaussianConditional.update_scale_table would change the state-dict shapes.
SCALE_TABLE = [math.exp(v) for v in torch.linspace(math.log(0.11), math.log(256), 64).tolist()]


def draw_prefix(rng: random.Random):
    """None (full stream) with probability FULL_PROB, else one of PREFIX_POINTS."""
    return None if rng.random() < FULL_PROB else rng.choice(PREFIX_POINTS)


def scale_indexes(scales, table=SCALE_TABLE):
    """GaussianConditional.build_indexes against a fixed table (scales already lower-bounded)."""
    idx = torch.full_like(scales, len(table) - 1, dtype=torch.long)
    for s in table[:-1]:
        idx -= (scales <= s).long()
    return idx


@torch.no_grad()
def plonq_values(gc, u, scales, plane, frac, prev):
    """Dequantised prefix of u = y - mu (rows = dim 0 ordered independently)."""
    def at(d):
        return torch.zeros_like(u) if d is None else d * torch.round(u / d)

    if frac >= 1:
        return at(plane)
    idx = scale_indexes(gc.lower_bound_scale(scales)).flatten(1)
    n = idx.shape[1]
    key = idx * n + (n - 1 - torch.arange(n, device=u.device))   # higher index first, then earlier position
    top = torch.argsort(key, dim=1, descending=True)[:, :round(frac * n)]
    mask = torch.zeros(idx.shape, dtype=u.dtype, device=u.device).scatter_(1, top, 1.0).view_as(u)
    return mask * at(plane) + (1 - mask) * at(prev)
