# Derived from VirConv / OpenPCDet; see docs/THIRD_PARTY.md.
from .detector3d_template import Detector3DTemplate
from ..feature_compaction.compaction import mask_labels, mask_focal_loss


class VoxelRCNN(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg, num_class, dataset)
        self.module_list = self.build_networks()

    def forward(self, batch_dict):
        for module in self.module_list:
            batch_dict = module(batch_dict)
            if module is self.backbone_3d and self.backbone_3d.phase == 2:
                return {"loss": batch_dict["attribute_mse"]}, {}, {}
        if not self.training:
            return self.post_processing(batch_dict)
        rpn, tb = self.dense_head.get_loss()
        roi, tb = self.roi_head.get_loss(tb)
        targets = mask_labels(
            batch_dict["mask_indices"],
            batch_dict["gt_boxes"],
            self.dataset.voxel_size,
            self.dataset.point_cloud_range,
            self.model_cfg.get("MASK_MARGIN", 8),
        )
        mask = mask_focal_loss(
            batch_dict["mask_logits"],
            targets,
            reduction=self.model_cfg.get("MASK_LOSS_REDUCTION", "sum"),
        )
        attr = batch_dict["attribute_mse"]
        loss = mask + self.model_cfg.get("DETECTION_WEIGHT", 10.0) * (rpn + roi)
        if self.backbone_3d.phase == 3:
            loss = loss + attr
        tb.update(mask_loss=mask.item(), attribute_mse=attr.item())
        return {"loss": loss}, tb, {}
