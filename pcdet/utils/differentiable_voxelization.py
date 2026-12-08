"""Trilinear feature splatting with gradients to continuous voxel coordinates."""

import torch


def trilinear_voxelize(coords, features, spatial_shape):
    """Return unique [batch,z,y,x] indices and summed voxel features.

    Inputs are single-scene [N,3] continuous z/y/x grid coordinates and [N,C]
    floating-point features. Each feature is distributed to eight neighbors.
    Integer neighbor selection is piecewise constant; gradients to coordinates
    flow through the weights. Collisions are summed, not weight-normalized.
    Zero-weight neighbors are retained to avoid pruning position gradients.
    Coordinates and neighbors are clamped to grid bounds. The same operator
    is used in training and inference; clamping has zero outward gradient.
    """
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coords must have shape [N,3]")
    if features.ndim != 2 or features.shape[0] != coords.shape[0]:
        raise ValueError("features must have shape [N,C] matching coords")
    if not coords.is_floating_point() or not features.is_floating_point():
        raise TypeError("coords and features must be floating-point tensors")
    if coords.device != features.device or coords.dtype != features.dtype:
        raise ValueError("coords and features must share device and dtype")
    shape = tuple(int(size) for size in spatial_shape)
    if len(shape) != 3 or any(size < 1 for size in shape):
        raise ValueError("spatial_shape must contain three positive integers")
    if not torch.isfinite(coords).all() or not torch.isfinite(features).all():
        raise ValueError("coords and features must be finite")
    if coords.shape[0] == 0:
        return coords.new_empty((0, 4), dtype=torch.int32), features

    limits = coords.new_tensor(shape) - 1
    bounded = torch.minimum(coords.clamp_min(0), limits)
    lower = bounded.detach().floor().to(torch.long)
    fraction = bounded - lower.to(coords.dtype)
    corners = torch.tensor(
        [[z, y, x] for z in (0, 1) for y in (0, 1) for x in (0, 1)],
        device=coords.device,
        dtype=torch.long,
    )
    neighbors = lower[:, None, :] + corners[None, :, :]
    neighbors = torch.minimum(neighbors, lower.new_tensor(shape) - 1)
    factors = torch.where(
        corners[None, :, :].bool(),
        fraction[:, None, :],
        1 - fraction[:, None, :],
    )
    weights = factors.prod(dim=-1)
    indices = neighbors.reshape(-1, 3)
    indices = torch.cat([indices.new_zeros((len(indices), 1)), indices], dim=1)
    unique, inverse = torch.unique(indices, dim=0, return_inverse=True)
    contributions = (weights[:, :, None] * features[:, None, :]).reshape(
        coords.shape[0] * 8, features.shape[1]
    )
    values = features.new_zeros((len(unique), features.shape[1])).index_add(
        0, inverse, contributions
    )
    return unique.to(torch.int32), values
