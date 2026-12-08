# Derived from VirConv / OpenPCDet; see docs/THIRD_PARTY.md.
"""Registered SE reduction/expansion and soft-training / hard-evaluation masks."""
import torch
from torch import nn
import spconv.pytorch as spconv


class SparseSEReduction(nn.Module):
    def __init__(self, in_channels=64, out_channels=8):
        super().__init__()
        self.se = nn.Sequential(
            nn.Linear(in_channels, 8),
            nn.ReLU(),
            nn.Linear(8, in_channels),
            nn.Sigmoid(),
        )
        self.conv1 = spconv.SubMConv3d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        weights = self.se(x.features.mean(0, keepdim=True))
        return self.conv1(x.replace_feature(x.features * weights))


class SparseSEExpansion(nn.Module):
    def __init__(self, in_channels=8, out_channels=64):
        super().__init__()
        self.se = nn.Sequential(
            nn.Linear(in_channels, 48),
            nn.ReLU(),
            nn.Linear(48, out_channels),
            nn.Sigmoid(),
        )
        self.conv1 = spconv.SubMConv3d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        weights = self.se(x.features.mean(0, keepdim=True))
        expanded = self.conv1(x)
        return expanded.replace_feature(expanded.features * weights)


def hard_mask_indices(logits, threshold=0.5, failsafe=128):
    scores = logits.sigmoid().reshape(-1)
    keep = torch.nonzero(scores > threshold, as_tuple=True)[0]
    if keep.numel() == 0:
        keep = torch.topk(scores, min(failsafe, scores.numel())).indices
    return keep


def mask_labels(indices, gt_boxes, voxel_size, point_range, margin=8):
    """Union of expanded axis-aligned F4 boxes, on occupied voxel support.

    Box corners are projected through the source voxelization strides and
    paddings; the paper's single-side expansion is eight F4 grid cells.
    """
    target = gt_boxes.new_zeros((len(indices), 1))
    voxel = gt_boxes.new_tensor(voxel_size)
    origin = gt_boxes.new_tensor(point_range[:3])
    grid = torch.round((gt_boxes.new_tensor(point_range[3:]) - origin) / voxel).long()
    shape = grid[[2, 1, 0]] + grid.new_tensor([1, 0, 0])
    for padding in [(1, 1, 1), (1, 1, 1), (0, 1, 1)]:
        shape = (
            torch.div(
                shape + 2 * shape.new_tensor(padding) - 3, 2, rounding_mode="floor"
            )
            + 1
        )
    signs = gt_boxes.new_tensor(
        [
            [-1, -1, -1],
            [-1, -1, 1],
            [-1, 1, -1],
            [-1, 1, 1],
            [1, -1, -1],
            [1, -1, 1],
            [1, 1, -1],
            [1, 1, 1],
        ]
    )
    for batch in range(gt_boxes.shape[0]):
        rows = indices[:, 0] == batch
        boxes = gt_boxes[batch]
        boxes = boxes[(boxes[:, 3:6] > 0).all(1)]
        for box in boxes:
            local = signs * box[3:6] / 2
            c, s = box[6].cos(), box[6].sin()
            corners = (
                torch.stack(
                    [
                        local[:, 0] * c - local[:, 1] * s,
                        local[:, 0] * s + local[:, 1] * c,
                        local[:, 2],
                    ],
                    -1,
                )
                + box[:3]
            )
            cells = (
                torch.floor((corners - origin) / voxel)
                .long()
                .clamp_min(0)
                .minimum(grid - 1)
            )
            cells = cells[:, [2, 1, 0]]
            for stride, pad in [
                (1, (0, 0, 0)),
                (2, (0, 0, 0)),
                (2, (0, 0, 0)),
                (2, (0, 1, 1)),
            ]:
                cells = torch.div(
                    cells - cells.new_tensor(pad), stride, rounding_mode="floor"
                )
            cells = cells.clamp_min(0).minimum(shape - 1)
            lo = cells.min(0).values - margin
            hi = cells.max(0).values + margin
            inside = ((indices[:, 1:] >= lo) & (indices[:, 1:] <= hi)).all(-1) & rows
            target[inside, 0] = 1
    return target


def mask_focal_loss(logits, targets, gamma=2.0, reduction="sum"):
    # Binary focal loss without a class-alpha factor.
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    )
    p = logits.sigmoid()
    pt = p * targets + (1 - p) * (1 - targets)
    values = (1 - pt).pow(gamma) * loss
    if reduction == "sum":
        return values.sum()
    if reduction == "mean":
        return values.mean()
    raise ValueError("mask loss reduction must be sum or mean")
