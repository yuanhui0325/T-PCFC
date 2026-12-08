# Derived from VirConv / OpenPCDet; see docs/THIRD_PARTY.md.
from functools import partial
import numpy as np
import torch
from torch import nn
import spconv.pytorch as spconv
from pcdet.utils.spconv_utils import replace_feature


def index2points(
    indices,
    pts_range=[0, -40, -3, 70.4, 40, 1],
    voxel_size=[0.05, 0.05, 0.05],
    stride=8,
):
    """
    convert 3D voxel indices to a set of grid points.
    """
    voxel_size = np.array(voxel_size) * stride
    min_x = pts_range[0] + voxel_size[0] / 2
    min_y = pts_range[1] + voxel_size[1] / 2
    min_z = pts_range[2] + voxel_size[2] / 2
    new_indices = indices.clone().float()
    indices_float = indices.clone().float()
    new_indices[:, 1] = indices_float[:, 3] * voxel_size[0] + min_x
    new_indices[:, 2] = indices_float[:, 2] * voxel_size[1] + min_y
    new_indices[:, 3] = indices_float[:, 1] * voxel_size[2] + min_z
    return new_indices


def index2uv(
    indices,
    batch_size,
    calib,
    stride,
    x_trans_train,
    trans_param,
    voxel_size=None,
    point_range=None,
):
    """
    convert the 3D voxel indices to image pixel indices.
    """
    new_uv = indices.new(size=(indices.shape[0], 3))
    depth = indices.new(size=(indices.shape[0], 1)).float()
    for b_i in range(batch_size):
        cur_in = indices[indices[:, 0] == b_i]
        cur_pts = index2points(
            cur_in, pts_range=point_range, voxel_size=voxel_size, stride=stride
        )
        if trans_param is not None:
            transed = x_trans_train.backward_with_param(
                {"points": cur_pts[:, 1:4], "transform_param": trans_param[b_i]}
            )
            cur_pts = transed["points"]
        else:
            cur_pts = cur_pts[:, 1:4]
        pts_rect = calib[b_i].lidar_to_rect_cuda(cur_pts[:, 0:3])
        (pts_img, pts_rect_depth) = calib[b_i].rect_to_img_cuda(pts_rect)
        pts_img = pts_img.int()
        new_uv[indices[:, 0] == b_i, 1:3] = pts_img
        depth[indices[:, 0] == b_i, 0] = pts_rect_depth[:]
    new_uv[:, 0] = indices[:, 0]
    new_uv[:, 1] = torch.clamp(new_uv[:, 1], min=0, max=1400 - 1) // stride
    new_uv[:, 2] = torch.clamp(new_uv[:, 2], min=0, max=600 - 1) // stride
    return (new_uv, depth)


def post_act_block(
    in_channels,
    out_channels,
    kernel_size,
    indice_key=None,
    stride=1,
    padding=0,
    conv_type="subm",
    norm_fn=None,
):
    if conv_type == "subm":
        conv = spconv.SubMConv3d(
            in_channels, out_channels, kernel_size, bias=False, indice_key=indice_key
        )
        relu = nn.ReLU()
    elif conv_type == "spconv":
        conv = spconv.SparseConv3d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
            indice_key=indice_key,
        )
        relu = nn.ReLU(inplace=True)
    elif conv_type == "inverseconv":
        conv = spconv.SparseInverseConv3d(
            in_channels, out_channels, kernel_size, indice_key=indice_key, bias=False
        )
        relu = nn.ReLU()
    else:
        raise NotImplementedError
    m = spconv.SparseSequential(conv, norm_fn(out_channels), relu)
    return m


def post_act_block2d(
    in_channels,
    out_channels,
    kernel_size,
    indice_key=None,
    stride=1,
    padding=0,
    conv_type="subm",
    norm_fn=None,
):
    if conv_type == "subm":
        conv = spconv.SubMConv2d(
            in_channels, out_channels, kernel_size, bias=False, indice_key=indice_key
        )
        relu = nn.ReLU()
    elif conv_type == "spconv":
        conv = spconv.SparseConv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
            indice_key=indice_key,
        )
        relu = nn.ReLU(inplace=True)
    elif conv_type == "inverseconv":
        conv = spconv.SparseInverseConv2d(
            in_channels, out_channels, kernel_size, indice_key=indice_key, bias=False
        )
        relu = nn.ReLU()
    else:
        raise NotImplementedError
    m = spconv.SparseSequential(conv, norm_fn(out_channels), relu)
    return m


def layer_voxel_discard(x, rat=0.15):
    if not 0 <= rat < 1:
        raise ValueError("discard rate must be in [0,1)")
    keep = torch.randperm(len(x.features), device=x.features.device)[
        : max(1, int(len(x.features) * (1 - rat)))
    ]
    return spconv.SparseConvTensor(
        x.features[keep], x.indices[keep], x.spatial_shape, x.batch_size
    )


class NRConvBlock(nn.Module):
    """
    convolve the voxel features in both 3D and 2D space.
    """

    def __init__(
        self,
        input_c=16,
        output_c=16,
        stride=1,
        padding=1,
        indice_key="vir1",
        conv_depth=False,
    ):
        super(NRConvBlock, self).__init__()
        self.stride = stride
        block = post_act_block
        block2d = post_act_block2d
        norm_fn = partial(nn.BatchNorm1d, eps=0.001, momentum=0.01)
        self.conv_depth = conv_depth
        if self.stride > 1:
            self.down_layer = block(
                input_c,
                output_c,
                3,
                norm_fn=norm_fn,
                stride=stride,
                padding=padding,
                indice_key="sp" + indice_key,
                conv_type="spconv",
            )
        c1 = input_c
        if self.stride > 1:
            c1 = output_c
        if self.conv_depth:
            c1 += 4
        c2 = output_c
        self.d3_conv1 = block(
            c1, c2 // 2, 3, norm_fn=norm_fn, padding=1, indice_key="subm1" + indice_key
        )
        self.d2_conv1 = block2d(
            c2 // 2,
            c2 // 2,
            3,
            norm_fn=norm_fn,
            padding=1,
            indice_key="subm3" + indice_key,
        )
        self.d3_conv2 = block(
            c2 // 2,
            c2 // 2,
            3,
            norm_fn=norm_fn,
            padding=1,
            indice_key="subm2" + indice_key,
        )
        self.d2_conv2 = block2d(
            c2 // 2,
            c2 // 2,
            3,
            norm_fn=norm_fn,
            padding=1,
            indice_key="subm4" + indice_key,
        )

    def forward(self, sp_tensor, batch_size, calib, stride, x_trans_train, trans_param):
        if self.stride > 1:
            sp_tensor = self.down_layer(sp_tensor)
        d3_feat1 = self.d3_conv1(sp_tensor)
        d3_feat2 = self.d3_conv2(d3_feat1)
        (uv_coords, depth) = index2uv(
            d3_feat2.indices,
            batch_size,
            calib,
            stride,
            x_trans_train,
            trans_param,
            self.voxel_size,
            self.point_cloud_range,
        )
        d2_sp_tensor1 = spconv.SparseConvTensor(
            features=d3_feat2.features,
            indices=uv_coords.int(),
            spatial_shape=[1600, 600],
            batch_size=batch_size,
        )
        d2_feat1 = self.d2_conv1(d2_sp_tensor1)
        d2_feat2 = self.d2_conv2(d2_feat1)
        d3_feat3 = replace_feature(
            d3_feat2, torch.cat([d3_feat2.features, d2_feat2.features], -1)
        )
        return d3_feat3
