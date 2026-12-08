# Derived from VirConv / OpenPCDet; see docs/THIRD_PARTY.md.
import numpy as np
import torch.nn as nn
from .anchor_head_template import AnchorHeadTemplate
import torch
import numpy as np


class AnchorHeadSingle(AnchorHeadTemplate):
    def __init__(
        self,
        model_cfg,
        input_channels,
        num_class,
        class_names,
        grid_size,
        point_cloud_range,
        predict_boxes_when_training=True,
        **kwargs,
    ):
        super().__init__(
            model_cfg=model_cfg,
            num_class=num_class,
            class_names=class_names,
            grid_size=grid_size,
            point_cloud_range=point_cloud_range,
            predict_boxes_when_training=predict_boxes_when_training,
        )
        self.grid_size = grid_size
        self.range = point_cloud_range
        self.voxel_size = (point_cloud_range[3] - point_cloud_range[0]) / grid_size[0]
        self.num_anchors_per_location = sum(self.num_anchors_per_location)
        self.conv_cls = nn.Conv2d(
            input_channels,
            self.num_anchors_per_location * self.num_class,
            kernel_size=1,
        )
        self.conv_box = nn.Conv2d(
            input_channels,
            self.num_anchors_per_location * self.box_coder.code_size,
            kernel_size=1,
        )
        if self.model_cfg.get("USE_DIRECTION_CLASSIFIER", None) is not None:
            self.conv_dir_cls = nn.Conv2d(
                input_channels,
                self.num_anchors_per_location * self.model_cfg.NUM_DIR_BINS,
                kernel_size=1,
            )
        else:
            self.conv_dir_cls = None
        self.init_weights()

    def init_weights(self):
        pi = 0.01
        nn.init.constant_(self.conv_cls.bias, -np.log((1 - pi) / pi))
        nn.init.normal_(self.conv_box.weight, mean=0, std=0.001)

    def get_anchor_mask(self, data_dict, shape):
        points = data_dict["points"]
        h, w = shape[-2:]
        mask = torch.zeros((h, w), dtype=torch.bool, device=points.device)
        stride = self.voxel_size * 8.0 * 10.0
        coarse = torch.floor(
            (points[:, 1:3] - points.new_tensor(self.range[:2])) / stride
        ).long()
        coarse = torch.unique(coarse, dim=0) * 10
        offsets = torch.arange(-10, 10, device=points.device)
        oy, ox = torch.meshgrid(offsets, offsets)
        xy = (
            coarse[:, None, :]
            + torch.stack([ox.reshape(-1), oy.reshape(-1)], -1)[None, :, :]
        )
        xy = xy.reshape(-1, 2)
        valid = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        xy = xy[valid]
        mask[xy[:, 1], xy[:, 0]] = True
        return mask

    def forward(self, data_dict):
        anchor_mask = self.get_anchor_mask(data_dict, data_dict["st_features_2d"].shape)
        new_anchors = []
        for anchors in self.anchors_root:
            new_anchors.append(anchors[:, anchor_mask, ...])
        self.anchors = new_anchors
        st_features_2d = data_dict["st_features_2d"]
        cls_preds = self.conv_cls(st_features_2d)
        box_preds = self.conv_box(st_features_2d)
        cls_preds = cls_preds.permute(0, 2, 3, 1).contiguous()[:, anchor_mask, :]
        box_preds = box_preds.permute(0, 2, 3, 1).contiguous()[:, anchor_mask, :]
        self.forward_ret_dict["cls_preds"] = cls_preds
        self.forward_ret_dict["box_preds"] = box_preds
        if self.conv_dir_cls is not None:
            dir_cls_preds = self.conv_dir_cls(st_features_2d)
            dir_cls_preds = dir_cls_preds.permute(0, 2, 3, 1).contiguous()[
                :, anchor_mask, :
            ]
            self.forward_ret_dict["dir_cls_preds"] = dir_cls_preds
        else:
            dir_cls_preds = None
        if self.training:
            targets_dict = self.assign_targets(gt_boxes=data_dict["gt_boxes"])
            self.forward_ret_dict.update(targets_dict)
            data_dict["gt_ious"] = targets_dict["gt_ious"]
        if not self.training or self.predict_boxes_when_training:
            (batch_cls_preds, batch_box_preds) = self.generate_predicted_boxes(
                batch_size=data_dict["batch_size"],
                cls_preds=cls_preds,
                box_preds=box_preds,
                dir_cls_preds=dir_cls_preds,
            )
            data_dict["batch_cls_preds"] = batch_cls_preds
            data_dict["batch_box_preds"] = batch_box_preds
            data_dict["cls_preds_normalized"] = False
        if self.model_cfg.get("NMS_CONFIG", None) is not None:
            self.proposal_layer(
                data_dict,
                nms_config=self.model_cfg.NMS_CONFIG[
                    "TRAIN" if self.training else "TEST"
                ],
            )
        return data_dict
