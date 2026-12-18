from __future__ import annotations

import math
from functools import partial
from typing import Callable, NamedTuple

import torch
from torch import Tensor, cat
from torch import nn
from torch.nn import Module
import torch.nn.functional as F

from einops import einsum, rearrange, reduce
from torch_einops_utils.device import fallback_from
from torch_einops_utils.math import l2norm
from torch_einops_utils.torch_einops_utils import default, exists

# helpers

def safe_norm(t: Tensor) -> Tensor:
    sq = reduce(t.square(), '... d -> ...', 'sum')
    is_pos = sq > 0.
    return torch.where(is_pos, torch.where(is_pos, sq, 1.).sqrt(), 0.)

@fallback_from('mps')
def pairwise_euclidean_distance(x: Tensor, y: Tensor, exact = False) -> Tensor:
    lead = torch.broadcast_shapes(x.shape[:-2], y.shape[:-2])
    x = x.expand(*lead, *x.shape[-2:])
    y = y.expand(*lead, *y.shape[-2:])

    compute_mode = 'donot_use_mm_for_euclid_dist' if exact else 'use_mm_for_euclid_dist_if_necessary'
    return torch.cdist(x, y, p = 2., compute_mode = compute_mode)

def negate(fn: Callable) -> Callable:
    def inner(*args, **kwargs):
        return -fn(*args, **kwargs)
    return inner

# hyperboloid (Lorentz) model - Klein et al. (2026) arXiv:2610.20009, Yang et al. (2024) HTC

def lift_to_hyperboloid(x_s: Tensor, curvature = 0.5) -> Tensor:
    x_0 = (reduce(x_s.square(), '... d -> ... 1', 'sum') + 1. / curvature).sqrt()
    return cat((x_0, x_s), dim = -1)

def hyperboloid_expmap_0(u: Tensor, curvature = 0.5, max_z = 35.) -> Tensor:
    assert curvature > 0.

    z_sq = curvature * reduce(u.square(), '... d -> ... 1', 'sum')
    near_zero = z_sq < 0.0625

    z = torch.where(near_zero, 1., z_sq).sqrt().clamp(max = max_z)
    series = 1. + z_sq * (1. / 6. + z_sq * (1. / 120. + z_sq / 5040.))
    sinhc = torch.where(near_zero, series, z.sinh() / z)

    return lift_to_hyperboloid(sinhc * u, curvature)

def hyperboloid_minkowski_inner(x: Tensor, y: Tensor, *, all_pairs = False) -> Tensor:
    eq = '... i d, ... j d -> ... i j' if all_pairs else '... d, ... d -> ...'
    return einsum(x[..., 1:], y[..., 1:], eq) - einsum(x[..., :1], y[..., :1], eq)

def hyperboloid_geodesic_dist(
    x: Tensor,
    y: Tensor,
    *,
    curvature = 0.5,
    all_pairs = False,
    smoothened = True,
    eps = 1e-15
) -> Tensor:
    assert curvature > 0.

    sqrt_c = math.sqrt(curvature)

    def polar(h: Tensor):
        t, s = h[..., 0], h[..., 1:]
        r = safe_norm(s)
        r_pos = r.clamp(min = eps)
        u = (t + r).clamp(min = eps).sqrt()
        s_hat = s / rearrange(r_pos, '... -> ... 1')
        return t, r, u, r_pos.sqrt(), s_hat

    x0, rx, ux, rx_s, x_hat = polar(x)
    y0, ry, uy, ry_s, y_hat = polar(y)

    if all_pairs:
        chord = pairwise_euclidean_distance(x_hat, y_hat, exact = True)
        x0, rx, ux, rx_s = (rearrange(t, '... i -> ... i 1') for t in (x0, rx, ux, rx_s))
        y0, ry, uy, ry_s = (rearrange(t, '... j -> ... 1 j') for t in (y0, ry, uy, ry_s))
    else:
        chord = safe_norm(x_hat - y_hat)

    radial = 0.5 * (rx - ry) * (1. + (rx + ry) / (x0 + y0).clamp(min = eps)) / (ux * uy)
    angular = 0.5 * sqrt_c * chord * rx_s * ry_s

    if smoothened:
        floor = torch.full_like(angular, 10. * torch.finfo(x.dtype).eps)
        angular = torch.hypot(angular, floor)

    return (2. / sqrt_c) * torch.hypot(radial, angular).asinh()

class HTCLinear(Module):
    def __init__(
        self,
        dim_in: int,
        dim_out: int | None = None,
        *,
        curvature = 0.5,
        bias = True
    ):
        super().__init__()
        assert curvature > 0.
        dim_out = default(dim_out, dim_in)

        self.curvature = curvature
        self.linear = nn.Linear(dim_in + 1, dim_out, bias = bias)

        bound = math.sqrt(3. / (dim_in + 1))
        nn.init.uniform_(self.linear.weight, -bound, bound)

        if bias:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x: Tensor) -> Tensor:
        return lift_to_hyperboloid(self.linear(x), self.curvature)

class HyperboloidHead(Module):
    def __init__(
        self,
        dim: int,
        *,
        curvature = 0.5,
        depth = 1,
        dim_out: int | None = None
    ):
        super().__init__()
        assert curvature > 0. and depth >= 0
        dim_out = default(dim_out, dim)

        self.curvature = curvature
        self.layers = nn.ModuleList([
            HTCLinear(dim if i == 0 else dim_out, dim_out, curvature = curvature)
            for i in range(depth)
        ])

    def forward(self, u: Tensor) -> Tensor:
        h = hyperboloid_expmap_0(u, curvature = self.curvature)

        for i, layer in enumerate(self.layers):
            if i > 0:
                h = lift_to_hyperboloid(F.relu(h[..., 1:]), self.curvature)

            h = layer(h)

        return h

# distance and similarity functions

def dot_similarity(x: Tensor, y: Tensor, *, all_pairs = False) -> Tensor:
    eq = '... i d, ... j d -> ... i j' if all_pairs else '... d, ... d -> ...'
    return einsum(x, y, eq)

def cosine_similarity(x: Tensor, y: Tensor, *, all_pairs = False) -> Tensor:
    return dot_similarity(l2norm(x), l2norm(y), all_pairs = all_pairs)

def cosine_distance(x: Tensor, y: Tensor, *, all_pairs = False) -> Tensor:
    return 1. - cosine_similarity(x, y, all_pairs = all_pairs)

def euclidean_distance(x: Tensor, y: Tensor, *, all_pairs = False) -> Tensor:
    if all_pairs:
        return pairwise_euclidean_distance(x, y)

    return safe_norm(x - y)

def squared_euclidean_distance(x: Tensor, y: Tensor, *, all_pairs = False) -> Tensor:
    if not all_pairs:
        return reduce((x - y).square(), '... d -> ...', 'sum')

    x_sq = reduce(x.square(), '... i d -> ... i 1', 'sum')
    y_sq = reduce(y.square(), '... j d -> ... 1 j', 'sum')
    dot = dot_similarity(x, y, all_pairs = True)
    return (x_sq + y_sq - 2. * dot).clamp(min = 0.)

def chord_distance(x: Tensor, y: Tensor, *, all_pairs = False) -> Tensor:
    return euclidean_distance(l2norm(x), l2norm(y), all_pairs = all_pairs)

def squared_chord_distance(x: Tensor, y: Tensor, *, all_pairs = False) -> Tensor:
    return (2. - 2. * cosine_similarity(x, y, all_pairs = all_pairs)).clamp(min = 0.)

# registries

DISTANCE_FNS: dict[str, Callable] = {
    'euclidean': euclidean_distance,
    'squared_euclidean': squared_euclidean_distance,
    'chord': chord_distance,
    'squared_chord': squared_chord_distance,
    'cosine': cosine_distance,
    'hyperbolic': hyperboloid_geodesic_dist,
}

SIMILARITY_FNS: dict[str, Callable] = {
    'cosine': cosine_similarity,
    'dot': dot_similarity,
    'hyperbolic_minkowski': hyperboloid_minkowski_inner,
}

HYPERBOLIC_MODES = {'hyperbolic', 'hyperbolic_minkowski'}
L2NORM_MODES = {'cosine', 'chord', 'squared_chord'}

def register_distance(name: str, fn: Callable | None = None):
    def decorator(f: Callable) -> Callable:
        DISTANCE_FNS[name] = f
        return f

    return decorator(fn) if exists(fn) else decorator

def register_similarity(name: str, fn: Callable | None = None):
    def decorator(f: Callable) -> Callable:
        SIMILARITY_FNS[name] = f
        return f

    return decorator(fn) if exists(fn) else decorator

class DistanceSpec(NamedTuple):
    distance: Callable
    similarity: Callable
    is_hyperbolic: bool
    default_l2norm: bool

def resolve_distance_and_similarity(
    *,
    distance_fn: str | Callable | None = None,
    similarity_fn: str | Callable | None = None,
    hyperbolic_curvature = 0.5
) -> DistanceSpec:
    assert not (exists(distance_fn) and exists(similarity_fn)), 'pass either distance_fn or similarity_fn, not both'

    if callable(distance_fn):
        return DistanceSpec(distance_fn, negate(distance_fn), False, False)

    if callable(similarity_fn):
        return DistanceSpec(negate(similarity_fn), similarity_fn, False, False)

    name = default(distance_fn, default(similarity_fn, 'cosine'))
    is_hyperbolic = name in HYPERBOLIC_MODES
    default_l2norm = name in L2NORM_MODES

    if is_hyperbolic:
        dist = partial(hyperboloid_geodesic_dist, curvature = hyperbolic_curvature)
        sim = hyperboloid_minkowski_inner if name == 'hyperbolic_minkowski' else negate(dist)
        return DistanceSpec(dist, sim, True, False)

    dist = DISTANCE_FNS.get(name)
    sim = SIMILARITY_FNS.get(name)

    if not exists(dist) and not exists(sim):
        valid = sorted(set(DISTANCE_FNS) | set(SIMILARITY_FNS))
        raise ValueError(f'unknown distance/similarity {name!r}; expected one of {valid} or a callable')

    return DistanceSpec(
        default(dist, negate(sim)),
        default(sim, negate(dist)),
        False,
        default_l2norm
    )
