"""Deterministic radix ordering shared by geometry and attribute arrays."""
import torch


def canonical_permutation(coords):
    """Sort nonnegative integer [N,3] coordinates by q0+B*q1+B^2*q2."""
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("Expected integer coordinates [N,3]")
    if coords.dtype not in (torch.int32, torch.int64):
        raise TypeError("Canonical ordering requires integer coordinates")
    if len(coords) == 0:
        return torch.empty(0, dtype=torch.long, device=coords.device)
    if bool((coords < 0).any()):
        raise ValueError("Voxel indices must be nonnegative")
    values = coords.long()
    base = int(values.max()) + 1
    if base**3 > torch.iinfo(torch.int64).max:
        raise ValueError("Coordinate range exceeds the int64 radix key")
    keys = values[:, 0] + base * values[:, 1] + base**2 * values[:, 2]
    return torch.argsort(keys)
