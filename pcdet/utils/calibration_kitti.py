# Derived from VirConv / OpenPCDet; see docs/THIRD_PARTY.md.
import numpy as np
import re
import torch


def get_calib_from_file(filepath):
    data2 = {}
    R0 = np.array(
        [
            [0.99992624, 0.00965411, -0.0072371],
            [-0.00968531, 0.99994343, -0.00433077],
            [0.00719491, 0.00440054, 0.99996366],
        ]
    )
    with open(filepath) as f:
        for line in f.readlines():
            if line[:2] == "P2":
                P2 = re.split(" ", line.strip())
                P2 = np.array(P2[-12:], np.float32)
            if line[:2] == "P3":
                P3 = re.split(" ", line.strip())
                P3 = np.array(P3[-12:], np.float32)
            if line[:14] == "Tr_velo_to_cam" or line[:11] == "Tr_velo_cam":
                vtc_mat = re.split(" ", line.strip())
                vtc_mat = np.array(vtc_mat[-12:], np.float32)
            if line[:7] == "R0_rect" or line[:6] == "R_rect":
                R0 = re.split(" ", line.strip())
                R0 = np.array(R0[-9:], np.float32)
    data2["P2"] = P2.reshape(3, 4)
    data2["P3"] = P3.reshape(3, 4)
    data2["Tr_velo2cam"] = vtc_mat.reshape(3, 4)
    data2["R0"] = R0.reshape(3, 3)
    return data2


class Calibration(object):
    def __init__(self, calib_file):
        if not isinstance(calib_file, dict):
            calib = get_calib_from_file(calib_file)
        else:
            calib = calib_file
        self.P2 = calib["P2"]
        self.R0 = calib["R0"]
        self.V2C = calib["Tr_velo2cam"]
        self.cu = self.P2[0, 2]
        self.cv = self.P2[1, 2]
        self.fu = self.P2[0, 0]
        self.fv = self.P2[1, 1]
        self.tx = self.P2[0, 3] / -self.fu
        self.ty = self.P2[1, 3] / -self.fv

    def cart_to_hom(self, pts):
        pts_hom = np.hstack((pts, np.ones((pts.shape[0], 1), dtype=np.float32)))
        return pts_hom

    def cart_to_hom_cuda(self, pts):
        pts_hom = torch.cat([pts, torch.ones((pts.shape[0], 1)).to(pts.device)], -1)
        return pts_hom

    def rect_to_lidar(self, pts_rect):
        pts_rect_hom = self.cart_to_hom(pts_rect)
        R0_ext = np.hstack((self.R0, np.zeros((3, 1), dtype=np.float32)))
        R0_ext = np.vstack((R0_ext, np.zeros((1, 4), dtype=np.float32)))
        R0_ext[3, 3] = 1
        V2C_ext = np.vstack((self.V2C, np.zeros((1, 4), dtype=np.float32)))
        V2C_ext[3, 3] = 1
        pts_lidar = np.dot(pts_rect_hom, np.linalg.inv(np.dot(R0_ext, V2C_ext).T))
        return pts_lidar[:, 0:3]

    def lidar_to_rect(self, pts_lidar):
        pts_lidar_hom = self.cart_to_hom(pts_lidar)
        pts_rect = np.dot(pts_lidar_hom, np.dot(self.V2C.T, self.R0.T))
        return pts_rect

    def lidar_to_rect_cuda(self, pts_lidar):
        pts_lidar_hom = self.cart_to_hom_cuda(pts_lidar)
        V2C = torch.from_numpy(self.V2C.T.astype(np.float32)).to(pts_lidar.device)
        R0 = torch.from_numpy(self.R0.T.astype(np.float32)).to(pts_lidar.device)
        pts_rect = torch.matmul(pts_lidar_hom, torch.matmul(V2C, R0))
        return pts_rect

    def rect_to_img(self, pts_rect):
        pts_rect_hom = self.cart_to_hom(pts_rect)
        pts_2d_hom = np.dot(pts_rect_hom, self.P2.T)
        pts_img = (pts_2d_hom[:, 0:2].T / pts_rect_hom[:, 2]).T
        pts_rect_depth = pts_2d_hom[:, 2] - self.P2.T[3, 2]
        return (pts_img, pts_rect_depth)

    def rect_to_img_cuda(self, pts_rect):
        pts_rect_hom = self.cart_to_hom_cuda(pts_rect)
        P2 = torch.from_numpy(self.P2.T).to(pts_rect.device)
        pts_2d_hom = torch.matmul(pts_rect_hom, P2)
        pts_img = (pts_2d_hom[:, 0:2].T / pts_rect_hom[:, 2]).T
        pts_rect_depth = pts_2d_hom[:, 2] - P2[3, 2]
        return (pts_img, pts_rect_depth)

    def lidar_to_img(self, pts_lidar):
        pts_rect = self.lidar_to_rect(pts_lidar)
        (pts_img, pts_depth) = self.rect_to_img(pts_rect)
        return (pts_img, pts_depth)

    def img_to_rect(self, u, v, depth_rect):
        x = (u - self.cu) * depth_rect / self.fu + self.tx
        y = (v - self.cv) * depth_rect / self.fv + self.ty
        pts_rect = np.concatenate(
            (x.reshape(-1, 1), y.reshape(-1, 1), depth_rect.reshape(-1, 1)), axis=1
        )
        return pts_rect

    def corners3d_to_img_boxes(self, corners3d):
        sample_num = corners3d.shape[0]
        corners3d_hom = np.concatenate((corners3d, np.ones((sample_num, 8, 1))), axis=2)
        img_pts = np.matmul(corners3d_hom, self.P2.T)
        (x, y) = (
            img_pts[:, :, 0] / img_pts[:, :, 2],
            img_pts[:, :, 1] / img_pts[:, :, 2],
        )
        (x1, y1) = (np.min(x, axis=1), np.min(y, axis=1))
        (x2, y2) = (np.max(x, axis=1), np.max(y, axis=1))
        boxes = np.concatenate(
            (
                x1.reshape(-1, 1),
                y1.reshape(-1, 1),
                x2.reshape(-1, 1),
                y2.reshape(-1, 1),
            ),
            axis=1,
        )
        boxes_corner = np.concatenate(
            (x.reshape(-1, 8, 1), y.reshape(-1, 8, 1)), axis=2
        )
        return (boxes, boxes_corner)
