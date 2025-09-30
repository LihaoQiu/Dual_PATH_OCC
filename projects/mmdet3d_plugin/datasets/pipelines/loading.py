# Copyright (c) OpenMMLab. All rights reserved.
import os

import mmcv
import numpy as np
import torch
from PIL import Image
from pyquaternion import Quaternion

from mmdet3d.core.points import BasePoints, get_points_type
from mmdet.datasets.pipelines import LoadAnnotations, LoadImageFromFile
from mmdet3d.core.bbox import LiDARInstance3DBoxes
from mmdet3d.datasets.builder import PIPELINES
from torchvision.transforms.functional import rotate
import math
import cv2

from mmcv.image.photometric import imnormalize
import pandas as pd
import torch.nn.functional as F
from mmcv.parallel import DataContainer as DC

def mmlabNormalize(img):
    from mmcv.image.photometric import imnormalize
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
    to_rgb = True
    img = imnormalize(np.array(img), mean, std, to_rgb)
    img = torch.tensor(img).float().permute(2, 0, 1).contiguous()
    return img


@PIPELINES.register_module()
class PrepareImageInputs(object):
    def __init__(
            self,
            data_config,
            is_train=False,
            sequential=False,
    ):
        self.is_train = is_train
        self.data_config = data_config
        self.normalize_img = mmlabNormalize
        self.sequential = sequential

    def choose_cams(self):
        """
        Returns:
            cam_names: List[CAM_Name0, CAM_Name1, ...]
        """
        if self.is_train and self.data_config['Ncams'] < len(
                self.data_config['cams']):
            cam_names = np.random.choice(
                self.data_config['cams'],
                self.data_config['Ncams'],
                replace=False)
        else:
            cam_names = self.data_config['cams']
        return cam_names

    def sample_augmentation(self, H, W, flip=None, scale=None):
        """
        Args:
            H:
            W:
            flip:
            scale:
        Returns:
            resize: resize比例float.
            resize_dims: (resize_W, resize_H)
            crop: (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip: 0 / 1
            rotate: 随机旋转角度float
        """
        fH, fW = self.data_config['input_size']
        if self.is_train:
            resize = float(fW) / float(W)
            resize += np.random.uniform(*self.data_config['resize'])    # resize的比例, 位于[fW/W − 0.06, fW/W + 0.11]之间.
            resize_dims = (int(W * resize), int(H * resize))            # resize后的size
            newW, newH = resize_dims
            crop_h = int((1 - np.random.uniform(*self.data_config['crop_h'])) *
                         newH) - fH     # s * H - H_in
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))       # max(0, s * W - fW)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = self.data_config['flip'] and np.random.choice([0, 1])
            rotate = np.random.uniform(*self.data_config['rot'])
        else:
            resize = float(fW) / float(W)
            if scale is not None:
                resize += scale
            else:
                resize += self.data_config.get('resize_test', 0.0)
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.mean(self.data_config['crop_h'])) * newH) - fH
            crop_w = int(max(0, newW - fW) / 2)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False if flip is None else flip
            rotate = 0
        return resize, resize_dims, crop, flip, rotate

    def img_transform_core(self, img, resize_dims, crop, flip, rotate):
        # adjust image
        img = img.resize(resize_dims)
        img = img.crop(crop)
        if flip:
            img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
        img = img.rotate(rotate)
        return img

    def get_rot(self, h):
        return torch.Tensor([
            [np.cos(h), np.sin(h)],
            [-np.sin(h), np.cos(h)],
        ])

    def img_transform(self, img, post_rot, post_tran, resize, resize_dims,
                      crop, flip, rotate):
        """
        Args:
            img: PIL.Image
            post_rot: torch.eye(2)
            post_tran: torch.eye(2)
            resize: float, resize的比例.
            resize_dims: Tuple(W, H), resize后的图像尺寸
            crop: (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip: bool
            rotate: float 旋转角度
        Returns:
            img: PIL.Image
            post_rot: Tensor (2, 2)
            post_tran: Tensor (2, )
        """
        # adjust image
        img_aug = self.img_transform_core(img, resize_dims, crop, flip, rotate)

        # post-homography transformation
        # 将上述变换以矩阵表示.
        post_rot *= resize
        post_tran -= torch.Tensor(crop[:2])
        if flip:
            A = torch.Tensor([[-1, 0], [0, 1]])
            b = torch.Tensor([crop[2] - crop[0], 0])
            post_rot = A.matmul(post_rot)
            post_tran = A.matmul(post_tran) + b
        A = self.get_rot(rotate / 180 * np.pi)
        b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        b = A.matmul(-b) + b
        post_rot = A.matmul(post_rot)
        post_tran = A.matmul(post_tran) + b

        return img_aug, post_rot, post_tran

    def get_sensor_transforms(self, info, cam_name):
        """
        Args:
            info:
            cam_name: 当前要读取的CAM.
        Returns:
            sensor2ego: (4, 4)
            ego2global: (4, 4)
        """
        w, x, y, z = info['cams'][cam_name]['sensor2ego_rotation']      # 四元数格式
        # sensor to ego
        sensor2ego_rot = torch.Tensor(
            Quaternion(w, x, y, z).rotation_matrix)     # (3, 3)
        sensor2ego_tran = torch.Tensor(
            info['cams'][cam_name]['sensor2ego_translation'])   # (3, )
        sensor2ego = sensor2ego_rot.new_zeros((4, 4))
        sensor2ego[3, 3] = 1
        sensor2ego[:3, :3] = sensor2ego_rot
        sensor2ego[:3, -1] = sensor2ego_tran

        # ego to global
        w, x, y, z = info['cams'][cam_name]['ego2global_rotation']      # 四元数格式
        ego2global_rot = torch.Tensor(
            Quaternion(w, x, y, z).rotation_matrix)     # (3, 3)
        ego2global_tran = torch.Tensor(
            info['cams'][cam_name]['ego2global_translation'])   # (3, )
        ego2global = ego2global_rot.new_zeros((4, 4))
        ego2global[3, 3] = 1
        ego2global[:3, :3] = ego2global_rot
        ego2global[:3, -1] = ego2global_tran
        return sensor2ego, ego2global

    def get_inputs(self, results, flip=None, scale=None):
        """
        Args:
            results:
            flip:
            scale:

        Returns:
            imgs:  (N_views, 3, H, W)        # N_views = 6 * (N_history + 1)
            sensor2egos: (N_views, 4, 4)
            ego2globals: (N_views, 4, 4)
            intrins:     (N_views, 3, 3)
            post_rots:   (N_views, 3, 3)
            post_trans:  (N_views, 3)
        """
        imgs = []
        imgs_aug = []
        sensor2egos = []
        ego2globals = []
        intrins = []
        post_rots = []
        post_trans = []
        cam_names = self.choose_cams()
        results['cam_names'] = cam_names
        canvas = []
        crops = []
        resizes = []
        resize_dims = []
        flips = []
        rotates = []
        front_cam_filename = []
        
        front_cam_filename = results['curr']['cams'][cam_names[1]]['data_path']
        for cam_name in cam_names:
            cam_data = results['curr']['cams'][cam_name]
            filename = cam_data['data_path']
            img = Image.open(filename)

            # 初始化图像增广的旋转和平移矩阵
            post_rot = torch.eye(2)
            post_tran = torch.zeros(2)
            # 当前相机内参
            intrin = torch.Tensor(cam_data['cam_intrinsic'])

            # 获取当前相机的sensor2ego(4x4), ego2global(4x4)矩阵.
            sensor2ego, ego2global = \
                self.get_sensor_transforms(results['curr'], cam_name)

            # image view augmentation (resize, crop, horizontal flip, rotate)
            img_augs = self.sample_augmentation(
                H=img.height, W=img.width, flip=flip, scale=scale)
            resize, resize_dim, crop, flip, rotate = img_augs

            # img: PIL.Image;  post_rot: Tensor (2, 2);  post_tran: Tensor (2, )
            img_aug, post_rot2, post_tran2 = \
                self.img_transform(img, post_rot,
                                   post_tran,
                                   resize=resize,
                                   resize_dims=resize_dim,
                                   crop=crop,
                                   flip=flip,
                                   rotate=rotate)

            # for convenience, make augmentation matrices 3x3
            # 以3x3矩阵表示图像的增广
            post_tran = torch.zeros(3)
            post_rot = torch.eye(3)
            post_tran[:2] = post_tran2
            post_rot[:2, :2] = post_rot2

            canvas.append(np.array(img_aug))    # 保存未归一化的图像，应该是为了做可视化.
            imgs_aug.append(self.normalize_img(img_aug))

            crops.append(np.array(crop))
            resizes.append(np.array(resize))
            resize_dims.append(np.array(resize_dim))
            rotates.append(np.array(rotate))
            flips.append(np.array(flip))
            
            # 增加原图
            imgs.append(self.normalize_img(img))

            if self.sequential:
                assert 'adjacent' in results
                for adj_info in results['adjacent']:
                    filename_adj = adj_info['cams'][cam_name]['data_path']
                    img_adjacent = Image.open(filename_adj)
                    # 对选择的邻近帧图像也进行增广, 增广参数与当前帧图像相同.
                    img_adjacent = self.img_transform_core(
                        img_adjacent,
                        resize_dims=resize_dims,
                        crop=crop,
                        flip=flip,
                        rotate=rotate)
                    imgs_aug.append(self.normalize_img(img_adjacent))
                    # TODO 加上sequential部分原图
                    

            intrins.append(intrin)      # 相机内参 (3, 3)
            sensor2egos.append(sensor2ego)      # camera2ego变换 (4, 4)
            ego2globals.append(ego2global)      # ego2global变换 (4, 4)
            post_rots.append(post_rot)          # 图像增广旋转 (3, 3)
            post_trans.append(post_tran)        # 图像增广平移 (3, ）

        if self.sequential:
            for adj_info in results['adjacent']:
                # adjacent与current使用相同的图像增广, 相机内参也相同.
                post_trans.extend(post_trans[:len(cam_names)])
                post_rots.extend(post_rots[:len(cam_names)])
                intrins.extend(intrins[:len(cam_names)])

                for cam_name in cam_names:
                    # 获得adjacent帧对应的camera2ego变换 (4, 4)和ego2global变换 (4, 4).
                    sensor2ego, ego2global = \
                        self.get_sensor_transforms(adj_info, cam_name)
                    sensor2egos.append(sensor2ego)
                    ego2globals.append(ego2global)

        imgs_aug = torch.stack(imgs_aug)    # (N_views, 3, H, W)        # N_views = 6 * (N_history + 1)
        imgs = torch.stack(imgs)

        sensor2egos = torch.stack(sensor2egos)      # (N_views, 4, 4)
        ego2globals = torch.stack(ego2globals)      # (N_views, 4, 4)
        intrins = torch.stack(intrins)              # (N_views, 3, 3)
        post_rots = torch.stack(post_rots)          # (N_views, 3, 3)
        post_trans = torch.stack(post_trans)        # (N_views, 3)
        crops = [torch.tensor(c, dtype=torch.float32) for c in crops]
        crops = torch.stack(crops)
        resizes = [torch.tensor(c, dtype=torch.float32) for c in resizes]
        resizes = torch.stack(resizes)
        resize_dims = [torch.tensor(c, dtype=torch.float32) for c in resize_dims]
        resize_dims = torch.stack(resize_dims)
        rotates = [torch.tensor(c, dtype=torch.float32) for c in rotates]
        rotates = torch.stack(rotates)
        flips = [torch.tensor(c, dtype=torch.float32) for c in flips]
        flips = torch.stack(flips)
        results['canvas'] = canvas      # List[(H, W, 3), (H, W, 3), ...]     len = 6

        return imgs_aug, sensor2egos, ego2globals, intrins, post_rots, post_trans, imgs, crops, resizes, resize_dims, rotates, flips, front_cam_filename

    def __call__(self, results):
        imgs_aug, sensor2egos, ego2globals, intrins, post_rots, post_trans, imgs, crops, resizes, resize_dims, rotates, flips, filename = self.get_inputs(results)
        results['img_inputs'] = (imgs_aug, sensor2egos, ego2globals, intrins, post_rots, post_trans, imgs)
        results['crop_mask'] = (crops, resizes, resize_dims, rotates, flips)
        results['filename'] = DC(dict(
                cam_names=results['cam_names'],
                img_paths=filename
            ), cpu_only=True)
        return results


@PIPELINES.register_module()
class LoadAnnotationsBEVDepth(object):
    def __init__(self, bda_aug_conf, classes, is_train=True):
        self.bda_aug_conf = bda_aug_conf
        self.is_train = is_train
        self.classes = classes

    def sample_bda_augmentation(self):
        """Generate bda augmentation values based on bda_config."""
        if self.is_train:
            rotate_bda = np.random.uniform(*self.bda_aug_conf['rot_lim'])
            scale_bda = np.random.uniform(*self.bda_aug_conf['scale_lim'])
            flip_dx = np.random.uniform() < self.bda_aug_conf['flip_dx_ratio']
            flip_dy = np.random.uniform() < self.bda_aug_conf['flip_dy_ratio']
        else:
            rotate_bda = 0
            scale_bda = 1.0
            flip_dx = False
            flip_dy = False
        return rotate_bda, scale_bda, flip_dx, flip_dy

    def bev_transform(self, gt_boxes, rotate_angle, scale_ratio, flip_dx,
                      flip_dy):
        """
        Args:
            gt_boxes: (N, 9)
            rotate_angle:
            scale_ratio:
            flip_dx: bool
            flip_dy: bool

        Returns:
            gt_boxes: (N, 9)
            rot_mat: (3, 3）
        """
        rotate_angle = torch.tensor(rotate_angle / 180 * np.pi)
        rot_sin = torch.sin(rotate_angle)
        rot_cos = torch.cos(rotate_angle)
        rot_mat = torch.Tensor([[rot_cos, -rot_sin, 0], [rot_sin, rot_cos, 0],
                                [0, 0, 1]])
        scale_mat = torch.Tensor([[scale_ratio, 0, 0], [0, scale_ratio, 0],
                                  [0, 0, scale_ratio]])
        flip_mat = torch.Tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        if flip_dx:     # 沿着y轴翻转
            flip_mat = flip_mat @ torch.Tensor([[-1, 0, 0], [0, 1, 0],
                                                [0, 0, 1]])
        if flip_dy:     # 沿着x轴翻转
            flip_mat = flip_mat @ torch.Tensor([[1, 0, 0], [0, -1, 0],
                                                [0, 0, 1]])
        rot_mat = flip_mat @ (scale_mat @ rot_mat)    # 变换矩阵(3, 3)
        if gt_boxes.shape[0] > 0:
            gt_boxes[:, :3] = (
                rot_mat @ gt_boxes[:, :3].unsqueeze(-1)).squeeze(-1)     # 变换后的3D框中心坐标
            gt_boxes[:, 3:6] *= scale_ratio    # 变换后的3D框尺寸
            gt_boxes[:, 6] += rotate_angle     # 旋转后的3D框的方位角
            # 翻转也会进一步改变方位角
            if flip_dx:
                gt_boxes[:, 6] = 2 * torch.asin(torch.tensor(1.0)) - gt_boxes[:, 6]
            if flip_dy:
                gt_boxes[:, 6] = -gt_boxes[:, 6]
            gt_boxes[:, 7:] = (
                rot_mat[:2, :2] @ gt_boxes[:, 7:].unsqueeze(-1)).squeeze(-1)
        return gt_boxes, rot_mat

    def __call__(self, results):
        gt_boxes, gt_labels = results['ann_infos']      # (N_gt, 9),  (N_gt, )
        gt_boxes, gt_labels = torch.Tensor(gt_boxes), torch.tensor(gt_labels)
        rotate_bda, scale_bda, flip_dx, flip_dy = self.sample_bda_augmentation()

        bda_mat = torch.zeros(4, 4)
        bda_mat[3, 3] = 1
        # gt_boxes: (N, 9)  BEV增广变换后的3D框
        # bda_rot: (3, 3)   BEV增广矩阵, 包括旋转、缩放和翻转.
        gt_boxes, bda_rot = self.bev_transform(gt_boxes, rotate_bda, scale_bda,
                                               flip_dx, flip_dy)
        bda_mat[:3, :3] = bda_rot

        if len(gt_boxes) == 0:
            gt_boxes = torch.zeros(0, 9)
        results['gt_bboxes_3d'] = \
            LiDARInstance3DBoxes(gt_boxes, box_dim=gt_boxes.shape[-1],
                                 origin=(0.5, 0.5, 0.5))
        results['gt_labels_3d'] = gt_labels

        imgs, sensor2egos, ego2globals, intrins = results['img_inputs'][:4]
        post_rots, post_trans, imgs_ori = results['img_inputs'][4:]
        results['img_inputs'] = (imgs, sensor2egos, ego2globals, intrins, post_rots,
                                 post_trans, bda_rot, imgs_ori)

        results['flip_dx'] = flip_dx
        results['flip_dy'] = flip_dy
        results['rotate_bda'] = rotate_bda
        results['scale_bda'] = scale_bda

        # if 'voxel_semantics' in results:
        #     if flip_dx:
        #         results['voxel_semantics'] = results['voxel_semantics'][::-1, ...].copy()
        #         results['mask_lidar'] = results['mask_lidar'][::-1, ...].copy()
        #         results['mask_camera'] = results['mask_camera'][::-1, ...].copy()
        #     if flip_dy:
        #         results['voxel_semantics'] = results['voxel_semantics'][:, ::-1, ...].copy()
        #         results['mask_lidar'] = results['mask_lidar'][:, ::-1, ...].copy()
        #         results['mask_camera'] = results['mask_camera'][:, ::-1, ...].copy()

        return results


@PIPELINES.register_module()
class PointToMultiViewDepth(object):
    def __init__(self, grid_config, downsample=1):
        self.downsample = downsample
        self.grid_config = grid_config

    def points2depthmap(self, points, height, width):
        """
        Args:
            points: (N_points, 3):  3: (u, v, d)
            height: int
            width: int

        Returns:
            depth_map：(H, W)
        """
        height, width = height // self.downsample, width // self.downsample
        depth_map = torch.zeros((height, width), dtype=torch.float32)
        coor = torch.round(points[:, :2] / self.downsample)     # (N_points, 2)  2: (u, v)
        depth = points[:, 2]    # (N_points, )哦
        kept1 = (coor[:, 0] >= 0) & (coor[:, 0] < width) & (
            coor[:, 1] >= 0) & (coor[:, 1] < height) & (
                depth < self.grid_config['depth'][1]) & (
                    depth >= self.grid_config['depth'][0])
        # 获取有效投影点.
        coor, depth = coor[kept1], depth[kept1]    # (N, 2), (N, )
        ranks = coor[:, 0] + coor[:, 1] * width
        sort = (ranks + depth / 100.).argsort()
        coor, depth, ranks = coor[sort], depth[sort], ranks[sort]
        kept2 = torch.ones(coor.shape[0], device=coor.device, dtype=torch.bool)
        kept2[1:] = (ranks[1:] != ranks[:-1])
        coor, depth = coor[kept2], depth[kept2]
        coor = coor.to(torch.long)
        depth_map[coor[:, 1], coor[:, 0]] = depth
        return depth_map

    def __call__(self, results):
        points_lidar = results['points']
        imgs, sensor2egos, ego2globals, intrins = results['img_inputs'][:4]
        post_rots, post_trans, bda, imgs_ori = results['img_inputs'][4:]
        depth_map_list = []
        for cid in range(len(results['cam_names'])):
            cam_name = results['cam_names'][cid]    # CAM_TYPE
            # 猜测liadr和cam不是严格同步的，因此lidar_ego和cam_ego可能会不一致.
            # 因此lidar-->cam的路径不采用:   lidar --> ego --> cam
            # 而是： lidar --> lidar_ego --> global --> cam_ego --> cam
            lidar2lidarego = np.eye(4, dtype=np.float32)
            lidar2lidarego[:3, :3] = Quaternion(
                results['curr']['lidar2ego_rotation']).rotation_matrix
            lidar2lidarego[:3, 3] = results['curr']['lidar2ego_translation']
            lidar2lidarego = torch.from_numpy(lidar2lidarego)

            lidarego2global = np.eye(4, dtype=np.float32)
            lidarego2global[:3, :3] = Quaternion(
                results['curr']['ego2global_rotation']).rotation_matrix
            lidarego2global[:3, 3] = results['curr']['ego2global_translation']
            lidarego2global = torch.from_numpy(lidarego2global)

            cam2camego = np.eye(4, dtype=np.float32)
            cam2camego[:3, :3] = Quaternion(
                results['curr']['cams'][cam_name]
                ['sensor2ego_rotation']).rotation_matrix
            cam2camego[:3, 3] = results['curr']['cams'][cam_name][
                'sensor2ego_translation']
            cam2camego = torch.from_numpy(cam2camego)

            camego2global = np.eye(4, dtype=np.float32)
            camego2global[:3, :3] = Quaternion(
                results['curr']['cams'][cam_name]
                ['ego2global_rotation']).rotation_matrix
            camego2global[:3, 3] = results['curr']['cams'][cam_name][
                'ego2global_translation']
            camego2global = torch.from_numpy(camego2global)

            cam2img = np.eye(4, dtype=np.float32)
            cam2img = torch.from_numpy(cam2img)
            cam2img[:3, :3] = intrins[cid]

            # lidar --> lidar_ego --> global --> cam_ego --> cam
            lidar2cam = torch.inverse(camego2global.matmul(cam2camego)).matmul(
                lidarego2global.matmul(lidar2lidarego))
            lidar2img = cam2img.matmul(lidar2cam)
            points_img = points_lidar.tensor[:, :3].matmul(
                lidar2img[:3, :3].T) + lidar2img[:3, 3].unsqueeze(0)     # (N_points, 3)  3: (ud, vd, d)
            points_img = torch.cat(
                [points_img[:, :2] / points_img[:, 2:3], points_img[:, 2:3]],
                1)      # (N_points, 3):  3: (u, v, d)

            # 再考虑图像增广
            points_img = points_img.matmul(
                post_rots[cid].T) + post_trans[cid:cid + 1, :]      # (N_points, 3):  3: (u, v, d)
            depth_map = self.points2depthmap(points_img,
                                             imgs.shape[2],     # H
                                             imgs.shape[3]      # W
                                             )
            depth_map_list.append(depth_map)
        depth_map = torch.stack(depth_map_list)
        results['gt_depth'] = depth_map
        return results


@PIPELINES.register_module()
class LoadOccGTFromFile(object):
    def __call__(self, results):
        occ_gt_path = results['occ_gt_path']
        occ_gt_path = os.path.join(occ_gt_path, "labels.npz")

        occ_labels = np.load(occ_gt_path)
        semantics = occ_labels['semantics']
        mask_lidar = occ_labels['mask_lidar']
        mask_camera = occ_labels['mask_camera']

        semantics = torch.from_numpy(semantics)
        mask_lidar = torch.from_numpy(mask_lidar)
        mask_camera = torch.from_numpy(mask_camera)

        if results.get('flip_dx', False):
            semantics = torch.flip(semantics, [0])
            mask_lidar = torch.flip(mask_lidar, [0])
            mask_camera = torch.flip(mask_camera, [0])

        if results.get('flip_dy', False):
            semantics = torch.flip(semantics, [1])
            mask_lidar = torch.flip(mask_lidar, [1])
            mask_camera = torch.flip(mask_camera, [1])

        results['voxel_semantics'] = semantics
        results['mask_lidar'] = mask_lidar
        results['mask_camera'] = mask_camera

        return results


@PIPELINES.register_module()
class LoadAnnotations(object):

    def __call__(self, results):
        gt_boxes, gt_labels = results['ann_infos']
        gt_boxes, gt_labels = torch.Tensor(gt_boxes), torch.tensor(gt_labels)
        if len(gt_boxes) == 0:
            gt_boxes = torch.zeros(0, 9)
        results['gt_bboxes_3d'] = \
            LiDARInstance3DBoxes(gt_boxes, box_dim=gt_boxes.shape[-1],
                                 origin=(0.5, 0.5, 0.5))
        results['gt_labels_3d'] = gt_labels
        return results


@PIPELINES.register_module()
class BEVAug(object):

    def __init__(self, bda_aug_conf, classes, is_train=True):
        self.bda_aug_conf = bda_aug_conf
        self.is_train = is_train
        self.classes = classes

    def sample_bda_augmentation(self):
        """Generate bda augmentation values based on bda_config."""
        if self.is_train:
            rotate_bda = np.random.uniform(*self.bda_aug_conf['rot_lim'])
            scale_bda = np.random.uniform(*self.bda_aug_conf['scale_lim'])
            flip_dx = np.random.uniform() < self.bda_aug_conf['flip_dx_ratio']
            flip_dy = np.random.uniform() < self.bda_aug_conf['flip_dy_ratio']
            translation_std = self.bda_aug_conf.get('tran_lim', [0.0, 0.0, 0.0])
            tran_bda = np.random.normal(scale=translation_std, size=3).T
        else:
            rotate_bda = 0
            scale_bda = 1.0
            flip_dx = False
            flip_dy = False
            tran_bda = np.zeros((1, 3), dtype=np.float32)
        return rotate_bda, scale_bda, flip_dx, flip_dy, tran_bda

    def bev_transform(self, gt_boxes, rotate_angle, scale_ratio, flip_dx,
                      flip_dy, tran_bda):
        rotate_angle = torch.tensor(rotate_angle / 180 * np.pi)
        rot_sin = torch.sin(rotate_angle)
        rot_cos = torch.cos(rotate_angle)
        rot_mat = torch.Tensor([[rot_cos, -rot_sin, 0], [rot_sin, rot_cos, 0],
                                [0, 0, 1]])
        scale_mat = torch.Tensor([[scale_ratio, 0, 0], [0, scale_ratio, 0],
                                  [0, 0, scale_ratio]])
        flip_mat = torch.Tensor([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        if flip_dx:
            flip_mat = flip_mat @ torch.Tensor([[-1, 0, 0], [0, 1, 0],
                                                [0, 0, 1]])
        if flip_dy:
            flip_mat = flip_mat @ torch.Tensor([[1, 0, 0], [0, -1, 0],
                                                [0, 0, 1]])
        rot_mat = flip_mat @ (scale_mat @ rot_mat)
        if gt_boxes.shape[0] > 0:
            gt_boxes[:, :3] = (
                rot_mat @ gt_boxes[:, :3].unsqueeze(-1)).squeeze(-1)
            gt_boxes[:, 3:6] *= scale_ratio
            gt_boxes[:, 6] += rotate_angle
            if flip_dx:
                gt_boxes[:,
                         6] = 2 * torch.asin(torch.tensor(1.0)) - gt_boxes[:,
                                                                           6]
            if flip_dy:
                gt_boxes[:, 6] = -gt_boxes[:, 6]
            gt_boxes[:, 7:] = (
                rot_mat[:2, :2] @ gt_boxes[:, 7:].unsqueeze(-1)).squeeze(-1)
            gt_boxes[:, :3] = gt_boxes[:, :3] + tran_bda
        return gt_boxes, rot_mat

    def __call__(self, results):
        gt_boxes = results['gt_bboxes_3d'].tensor
        gt_boxes[:,2] = gt_boxes[:,2] + 0.5*gt_boxes[:,5]
        rotate_bda, scale_bda, flip_dx, flip_dy, tran_bda = \
            self.sample_bda_augmentation()
        bda_mat = torch.zeros(4, 4)
        bda_mat[3, 3] = 1
        gt_boxes, bda_rot = self.bev_transform(gt_boxes, rotate_bda, scale_bda,
                                               flip_dx, flip_dy, tran_bda)
        if 'points' in results:
            points = results['points'].tensor
            points_aug = (bda_rot @ points[:, :3].unsqueeze(-1)).squeeze(-1)
            points[:,:3] = points_aug + tran_bda
            points = results['points'].new_point(points)
            results['points'] = points
        bda_mat[:3, :3] = bda_rot
        bda_mat[:3, 3] = torch.from_numpy(tran_bda)
        if len(gt_boxes) == 0:
            gt_boxes = torch.zeros(0, 9)
        results['gt_bboxes_3d'] = \
            LiDARInstance3DBoxes(gt_boxes, box_dim=gt_boxes.shape[-1],
                                 origin=(0.5, 0.5, 0.5))
        if 'img_inputs' in results:
            imgs, rots, trans, intrins = results['img_inputs'][:4]
            post_rots, post_trans = results['img_inputs'][4:]
            results['img_inputs'] = (imgs, rots, trans, intrins, post_rots,
                                     post_trans, bda_mat)
        if 'voxel_semantics' in results:
            if flip_dx:
                results['voxel_semantics'] = results['voxel_semantics'][::-1,...].copy()
                results['mask_lidar'] = results['mask_lidar'][::-1,...].copy()
                results['mask_camera'] = results['mask_camera'][::-1,...].copy()
            if flip_dy:
                results['voxel_semantics'] = results['voxel_semantics'][:,::-1,...].copy()
                results['mask_lidar'] = results['mask_lidar'][:,::-1,...].copy()
                results['mask_camera'] = results['mask_camera'][:,::-1,...].copy()
        return results

@PIPELINES.register_module()
class GetHeightFromOccGT(object):
    def __init__(
            self,
            data_config,
            is_train=False,
            sequential=False,
    ):
        self.is_train = is_train
        self.data_config = data_config

    def choose_cams(self):
        """
        Returns:
            cam_names: List[CAM_Name0, CAM_Name1, ...]
        """
        if self.is_train and self.data_config['Ncams'] < len(
                self.data_config['cams']):
            cam_names = np.random.choice(
                self.data_config['cams'],
                self.data_config['Ncams'],
                replace=False)
        else:
            cam_names = self.data_config['cams']
        return cam_names

    def equation_plane(self, points): 
        x1, y1, z1 = points[0, 0], points[0, 1], points[0, 2]
        x2, y2, z2 = points[1, 0], points[1, 1], points[1, 2]
        x3, y3, z3 = points[2, 0], points[2, 1], points[2, 2]
        a1 = x2 - x1
        b1 = y2 - y1
        c1 = z2 - z1
        a2 = x3 - x1
        b2 = y3 - y1
        c2 = z3 - z1
        a = b1 * c2 - b2 * c1
        b = a2 * c1 - a1 * c2
        c = a1 * b2 - b1 * a2
        d = (- a * x1 - b * y1 - c * z1)
        return np.array([a, b, c, d])

    def get_denorm(self, sweepego2sweepsensor):
        ground_points_lidar = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
        ground_points_lidar = np.concatenate((ground_points_lidar, np.ones((ground_points_lidar.shape[0], 1))), axis=1)
        ground_points_cam = np.matmul(sweepego2sweepsensor, ground_points_lidar.T).T
        denorm = -1 * self.equation_plane(ground_points_cam)
        return denorm
    
    def get_sensor2virtual(self, denorm):
        origin_vector = np.array([0, 1, 0])    
        target_vector = -1 * np.array([denorm[0], denorm[1], denorm[2]])
        target_vector_norm = target_vector / np.sqrt(target_vector[0]**2 + target_vector[1]**2 + target_vector[2]**2)       
        sita = math.acos(np.inner(target_vector_norm, origin_vector))
        n_vector = np.cross(target_vector_norm, origin_vector) 
        n_vector = n_vector / np.sqrt(n_vector[0]**2 + n_vector[1]**2 + n_vector[2]**2)
        n_vector = n_vector.astype(np.float32)
        rot_mat, _ = cv2.Rodrigues(n_vector * sita)
        rot_mat = rot_mat.astype(np.float32)
        sensor2virtual = np.eye(4)
        sensor2virtual[:3, :3] = rot_mat
        return sensor2virtual.astype(np.float32)

    
    def get_reference_height(self, denorm):
        ref_height = np.abs(denorm[3]) / np.sqrt(denorm[0]**2 + denorm[1]**2 + denorm[2]**2)
        return ref_height.astype(np.float32)

    def __call__(self, results):
        occ_gt_path = results['occ_gt_path']
        occ_gt_path = os.path.join(occ_gt_path, "labels.npz")

        occ_labels = np.load(occ_gt_path)
        semantics = occ_labels['semantics']
        mask_lidar = occ_labels['mask_lidar']
        mask_camera = occ_labels['mask_camera']

        semantics = torch.from_numpy(semantics)
        mask_lidar = torch.from_numpy(mask_lidar)
        mask_camera = torch.from_numpy(mask_camera)

        if results.get('flip_dx', False):
            semantics = torch.flip(semantics, [0])
            mask_lidar = torch.flip(mask_lidar, [0])
            mask_camera = torch.flip(mask_camera, [0])

        if results.get('flip_dy', False):
            semantics = torch.flip(semantics, [1])
            mask_lidar = torch.flip(mask_lidar, [1])
            mask_camera = torch.flip(mask_camera, [1])
        

        height_gt = torch.zeros_like(semantics)
        height_gt[semantics != 0] = 1
        results['height_gt'] = height_gt
        #########################################################
        cams = self.choose_cams()
        sweep_sensor2virtual_mats = list()
        sweep_reference_heights = list()
        for cam in cams:
            # sensor2virtual_mats=list()
            # reference_heights = list()
            # for sweep_idx, cam_info in enumerate(results['curr']['cams'][cam]):
            w, x, y, z = results['curr']['cams'][cam]['sensor2ego_rotation']      # 四元数格式
            # sensor to ego
            sensor2ego_rot = torch.Tensor(
                Quaternion(w, x, y, z).rotation_matrix)     # (3, 3)
            sensor2ego_tran = torch.Tensor(
                results['curr']['cams'][cam]['sensor2ego_translation'])   # (3, )
            sensor2ego = sensor2ego_rot.new_zeros((4, 4))
            sensor2ego[3, 3] = 1
            sensor2ego[:3, :3] = sensor2ego_rot
            sensor2ego[:3, -1] = sensor2ego_tran
            
            sweepego2sweepsensor = sensor2ego.inverse()
            denorm = self.get_denorm(sweepego2sweepsensor.numpy())
            
            sensor2virtual = torch.Tensor(self.get_sensor2virtual(denorm))
            sweep_sensor2virtual_mats.append(sensor2virtual)

            sweep_reference_heights.append(torch.tensor(self.get_reference_height(denorm)))
            
            # sweep_sensor2virtual_mats.append(torch.stack(sensor2virtual_mats))
            # sweep_reference_heights.append(torch.tensor(reference_heights))
        results['sweep_sensor2virtual_mats'] = torch.stack(sweep_sensor2virtual_mats)
        results['sweep_reference_heights'] = torch.stack(sweep_reference_heights)

        return results

@PIPELINES.register_module()
class PointToMultiViewHeight(object):
    def __init__(self, grid_config, downsample=1):
        self.downsample = downsample
        self.grid_config = grid_config

    def points2heightmap(self, points, height, width):
        """
        Args:
            points: (N_points, 3):  3: (u, v, d)
            height: int
            width: int

        Returns:
            height_map：(H, W)
        """
        height_, width_ = height // self.downsample, width // self.downsample
        height_map = torch.zeros((height_, width_), dtype=torch.float32)
        coor = torch.round(points[:, :2] / self.downsample)     # (N_points, 2)  2: (u, v)
        depth = points[:, 2]    # (N_points, )哦
        height = points[:, -1]  
        kept1 = (coor[:, 0] >= 0) & (coor[:, 0] < width_) & (
            coor[:, 1] >= 0) & (coor[:, 1] < height_) & (
                height < self.grid_config['height'][1]) & (
                    height >= self.grid_config['height'][0])& (
                depth < self.grid_config['depth'][1]) & (
                    depth >= self.grid_config['depth'][0])
        # 获取有效投影点.
        coor, height, depth = coor[kept1], height[kept1], depth[kept1]    # (N, 2), (N, )
        ranks = coor[:, 0] + coor[:, 1] * width_
        sort = (ranks + depth / 100.).argsort()
        coor, height, ranks = coor[sort], height[sort], ranks[sort]
        kept2 = torch.ones(coor.shape[0], device=coor.device, dtype=torch.bool)
        kept2[1:] = (ranks[1:] != ranks[:-1])
        coor, height = coor[kept2], height[kept2]
        coor = coor.to(torch.long)
        height_map[coor[:, 1], coor[:, 0]] = height
        return height_map

    def __call__(self, results):
        points_lidar = results['points']
        imgs, sensor2egos, ego2globals, intrins = results['img_inputs'][:4]
        post_rots, post_trans, bda = results['img_inputs'][4:]
        height_map_list = []
        for cid in range(len(results['cam_names'])):
            cam_name = results['cam_names'][cid]    # CAM_TYPE
            # 猜测liadr和cam不是严格同步的，因此lidar_ego和cam_ego可能会不一致.
            # 因此lidar-->cam的路径不采用:   lidar --> ego --> cam
            # 而是： lidar --> lidar_ego --> global --> cam_ego --> cam
            lidar2lidarego = np.eye(4, dtype=np.float32)
            lidar2lidarego[:3, :3] = Quaternion(
                results['curr']['lidar2ego_rotation']).rotation_matrix
            lidar2lidarego[:3, 3] = results['curr']['lidar2ego_translation']
            lidar2lidarego = torch.from_numpy(lidar2lidarego)

            lidarego2global = np.eye(4, dtype=np.float32)
            lidarego2global[:3, :3] = Quaternion(
                results['curr']['ego2global_rotation']).rotation_matrix
            lidarego2global[:3, 3] = results['curr']['ego2global_translation']
            lidarego2global = torch.from_numpy(lidarego2global)

            cam2camego = np.eye(4, dtype=np.float32)
            cam2camego[:3, :3] = Quaternion(
                results['curr']['cams'][cam_name]
                ['sensor2ego_rotation']).rotation_matrix
            cam2camego[:3, 3] = results['curr']['cams'][cam_name][
                'sensor2ego_translation']
            cam2camego = torch.from_numpy(cam2camego)

            camego2global = np.eye(4, dtype=np.float32)
            camego2global[:3, :3] = Quaternion(
                results['curr']['cams'][cam_name]
                ['ego2global_rotation']).rotation_matrix
            camego2global[:3, 3] = results['curr']['cams'][cam_name][
                'ego2global_translation']
            camego2global = torch.from_numpy(camego2global)

            cam2img = np.eye(4, dtype=np.float32)
            cam2img = torch.from_numpy(cam2img)
            cam2img[:3, :3] = intrins[cid]

            # lidar --> lidar_ego --> global --> cam_ego --> cam
            lidar2cam = torch.inverse(camego2global.matmul(cam2camego)).matmul(
                lidarego2global.matmul(lidar2lidarego))
            lidar2img = cam2img.matmul(lidar2cam)
            points_img = points_lidar.tensor[:, :3].matmul(
                lidar2img[:3, :3].T) + lidar2img[:3, 3].unsqueeze(0)     # (N_points, 3)  3: (ud, vd, d)
            
            #varify
            # points_lidar_ego = lidar2lidarego[:3, :3].view(1, 3, 3).matmul(points_lidar.tensor[:, :3].unsqueeze(-1)) + lidar2lidarego[:3, 3].view(3, 1)
            # points_global = lidarego2global[:3, :3].view(1, 3, 3).matmul(points_lidar_ego) + lidar2lidarego[:3, 3].view(3, 1)
            # points_cam_ego = torch.inverse(camego2global)[:3, :3].view(1, 3, 3).matmul(points_global) + torch.inverse(camego2global)[:3, 3].view(3, 1)
            # points_cam = torch.inverse(cam2camego)[:3, :3].view(1, 3, 3).matmul(points_cam_ego) + torch.inverse(cam2camego)[:3, 3].view(3, 1)
            # points_img_ = cam2img[:3, :3].view(1, 3, 3).matmul(points_cam) + cam2img[:3, 3].view(3, 1)
            ################################################################################

            # lidar --> lidar_ego --> global --> camera_ego --> ego get ego height
            lidar2camego = torch.inverse(camego2global).matmul(
                lidarego2global.matmul(lidar2lidarego))
            points_ego = points_lidar.tensor[:, :3].matmul(
                lidar2camego[:3, :3].T) + lidar2camego[:3, 3].unsqueeze(0) 
            #varify
            # lidar2camego_ = torch.inverse(camego2global.matmul(cam2camego)).matmul(
            #     lidarego2global.matmul(lidar2lidarego))
            # points_camego_ = points_lidar.tensor[:, :3].matmul(
            #     lidar2camego_[:3, :3].T) + lidar2camego_[:3, 3].unsqueeze(0) 
            # points_ego_ = sensor2egos[cid][:3, :3].view(1, 3, 3).matmul(points_camego_.unsqueeze(-1)).squeeze() + \
            #                     sensor2egos[cid][:3, 3]

            
            points_img = torch.cat(
                [points_img[:, :2] / points_img[:, 2:3], points_img[:, 2:3],points_ego[:, 2:3]],
                1)      # (N_points, 3):  3: (u, v, h)
            

            # 再考虑图像增广
            depth = points_img[:, 2].clone()
            points_img[:, :3] = points_img[:, :3].matmul(
                post_rots[cid].T) + post_trans[cid:cid + 1, :]      # (N_points, 3):  3: (u, v, d)
            # points_img = points_img.matmul(
            #     post_rots[cid].T) + post_trans[cid:cid + 1, :]      # (N_points, 3):  3: (u, v, d)
            height_map = self.points2heightmap(points_img,
                                             imgs.shape[2],     # H
                                             imgs.shape[3]      # W
                                             )
            height_map_list.append(height_map)
        height_map = torch.stack(height_map_list)
        results['gt_height'] = height_map
        return results
    
@PIPELINES.register_module()
class LoadMltiViewFromFileBackshoot(object):
    def __init__(
            self,
            cam_config=None,
            img_norm_cfg=None, 
            pred_dict_range = None,
            bev_feature_shape = None,
            calib_keys = None,
            is_train=False,
            sequential=False,
    ):
        self.is_train = is_train
        self.cam_config =  cam_config
        self.sequential = sequential
        self.img_norm_cfg = img_norm_cfg
        self.calib_keys = calib_keys
        self.mapping_dict = {}
        self.pred_dict_range = pred_dict_range
        self.bev_feature_shape = bev_feature_shape

    
    def mmlabNormalize(self, img):
        mean = np.array(self.img_norm_cfg['mean'], dtype=np.float32)
        std = np.array(self.img_norm_cfg['std'], dtype=np.float32)
        to_rgb = True
        img = imnormalize(np.array(img), mean, std, to_rgb)
        img = torch.tensor(img).float().permute(2, 0, 1).contiguous()
        return img

    def get_rot(self, h):
        return torch.Tensor([
            [np.cos(h), np.sin(h)],
            [-np.sin(h), np.cos(h)],
        ])
    
    def img_transform_core(self, img, post_rot, post_tran, crop):
        # adjust image
        img = np.array(img).astype(np.float32)
        img = cv2.warpAffine(img,
                             np.concatenate([post_rot,
                                            post_tran.reshape(2,1)],
                                            axis=1),
                             (crop[2]-crop[0], crop[3]-crop[1]),
                             flags=cv2.INTER_LINEAR)
        return img
    
    def img_transform(self, img, post_rot, post_tran, resize, resize_dims,
                      crop, flip, rotate):
        """
        Args:
            img: PIL.Image
            post_rot: torch.eye(2)
            post_tran: torch.eye(2)
            resize: float, resize的比例.
            resize_dims: Tuple(W, H), resize后的图像尺寸
            crop: (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip: bool
            rotate: float 旋转角度
        Returns:
            img: PIL.Image
            post_rot: Tensor (2, 2)
            post_tran: Tensor (2, )
        """

        # post-homography transformation
        # 将上述变换以矩阵表示.
        post_rot *= resize
        post_tran -= torch.Tensor(crop[:2])
        if flip:
            A = torch.Tensor([[-1, 0], [0, 1]])
            b = torch.Tensor([crop[2] - crop[0], 0])
            post_rot = A.matmul(post_rot)
            post_tran = A.matmul(post_tran) + b
        A = self.get_rot(rotate / 180 * np.pi)
        b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        b = A.matmul(-b) + b
        post_rot = A.matmul(post_rot)
        post_tran = A.matmul(post_tran) + b

        img = self.img_transform_core(img, post_rot, post_tran, crop)

        return img, post_rot, post_tran

    def parse_calibInfo(self, calibinfo):
        exec = []
        intri = []
        distort = [] 
        xi = []
        exec_R = []
        exec_T = []

        for cam in self.cam_config['cam_order']:
            exec_matix = np.zeros((4, 4))
            exec_matix[:3, :3] = np.array(calibinfo[cam]['exec_R'])
            exec_matix[:3, 3] = np.array(calibinfo[cam]['exec_T'])
            exec_matix[3, 3] = 1
            exec_R.append(np.array(calibinfo[cam]['exec_R']))
            exec_T.append(np.array(calibinfo[cam]['exec_T']))
            exec.append(exec_matix)
            intri.append(np.array(calibinfo[cam]['intri']).astype(np.float32))
            distort.append(np.array([calibinfo[cam]['distort']['kc2'], calibinfo[cam]['distort']['kc3'], calibinfo[cam]['distort']['kc4'], calibinfo[cam]['distort']['kc5']]).astype(np.float32))
            xi.append(np.array(calibinfo[cam]['xi']).astype(np.float32))
        return np.stack(exec_R), np.stack(exec_T), np.stack(exec), np.stack(intri), np.stack(distort), np.stack(xi)
    

    def sample_augmentation(self, H, W, flip=None, scale=None):
        """
        Args:
            H:
            W:
            flip:
            scale:
        Returns:
            resize: resize比例float.
            resize_dims: (resize_W, resize_H)
            crop: (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip: 0 / 1
            rotate: 随机旋转角度float
        """
        fH, fW = self.cam_config['input_size']
        if self.is_train:
            resize = float(fW) / float(W)
            resize += np.random.uniform(*self.cam_config['resize'])    # resize的比例, 位于[fW/W − 0.06, fW/W + 0.11]之间.
            resize_dims = (int(W * resize), int(H * resize))            # resize后的size
            newW, newH = resize_dims
            crop_h = int((1 - np.random.uniform(*self.cam_config['crop_h'])) *
                         newH) - fH     # s * H - H_in
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))       # max(0, s * W - fW)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = self.cam_config['flip'] and np.random.choice([0, 1])
            rotate = np.random.uniform(*self.cam_config['rot'])
        else:
            resize = float(fW) / float(W)
            if scale is not None:
                resize += scale
            else:
                resize += self.cam_config.get('resize_test', 0.0)
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.mean(self.cam_config['crop_h'])) * newH) - fH
            crop_w = int(max(0, newW - fW) / 2)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False if flip is None else flip
            rotate = 0
        return resize, resize_dims, crop, flip, rotate        
    
    def img_transform_core_cv2(self, img, post_rot, post_tran, crop):
        """
        对图像应用仿射变换。
        
        Args:
            img (numpy.ndarray): 输入图像，形状为 (H, W, C)。
            post_rot (torch.Tensor): 旋转矩阵，形状为 (2, 2)。
            post_tran (torch.Tensor): 平移向量，形状为 (2,)。
            crop (tuple): 裁剪参数 (left, upper, right, lower)。
        
        Returns:
            img (numpy.ndarray): 变换后的图像。
        """
        # 确保输入图像是 NumPy 数组
        img = img.numpy().astype(np.float32)
        
        # 构造仿射变换矩阵
        M = np.concatenate([post_rot.numpy(), post_tran.numpy().reshape(2, 1)], axis=1)
        
        # 应用仿射变换
        img = cv2.warpAffine(img,
                            M,
                            (crop[2] - crop[0], crop[3] - crop[1]),
                            flags=cv2.INTER_LINEAR)
        
        return img
    
    # TODO
    def get_map_dict(self, results):
        '''
        pred_dict_range: [(-10, 10), (-10, 10), (-1.0, 2.0)]
        bev_feature_shape: (40, 40, 4)
        image_feature_shape: (120, 160)
        camera_param: ['camera_intrinsic', 'ego2camera_matrix', 'image_orgin_shape', 'distort_param'])
        '''
        # import pdb;pdb.set_trace()
        imgs_aug, sensor2egos, ego2globals, intrins, post_rots, post_trans, bda, imgs_ori = results['img_inputs']
        crops, resizes, resize_dims, rotates, flips = results['crop_mask']

        image_feature_shape = (imgs_ori.shape[2] // self.cam_config['downsample'], imgs_ori.shape[3] // self.cam_config['downsample'])
        x_range, y_range, z_range = self.pred_dict_range[0], self.pred_dict_range[1], self.pred_dict_range[2]
        bev_feature_h, bev_feature_w, num_points_in_pillar = self.bev_feature_shape[0], self.bev_feature_shape[1], \
                                                             self.bev_feature_shape[2]
        image_feature_h, image_feature_w = image_feature_shape[0], image_feature_shape[1]
        camera_intrinsic = intrins
        ego2camera_matrix = np.linalg.inv(sensor2egos)

        aug2d_rots = results['img_inputs'][6]
        aug2d_trans = results['img_inputs'][7]

        #TODO exec noise
        # ego2camera_matrix_noise = self.add_angle_noise(ego2camera_matrix)
        
        image_origin_shape = imgs_ori.shape

        n_cam = camera_intrinsic.shape[0]
        # [0.5, 0.5, 0.75]
        grid_size = [(self.pred_dict_range[i][1] - self.pred_dict_range[i][0]) / self.bev_feature_shape[i] for i in
                     range(len(self.bev_feature_shape))]
        # [9.75,.....-9.75], shape=(40,), 可以看出，前x, 左y
        frustum_x = np.linspace(x_range[1] - grid_size[0] / 2, x_range[0] + grid_size[0] / 2, bev_feature_h)
        frustum_y = np.linspace(y_range[1] - grid_size[1] / 2, y_range[0] + grid_size[1] / 2, bev_feature_w)
        # array([-1.,  0.,  1.,  2.])
        frustum_z = np.linspace(z_range[0], z_range[1], num_points_in_pillar)

        # TODO XYZ
        # (40, 40, 4, 1)
        frustum_x = np.tile(frustum_x.reshape((bev_feature_h, 1, 1, 1)), (1, bev_feature_w, num_points_in_pillar, 1))
        frustum_y = np.tile(frustum_y.reshape((1, bev_feature_w, 1, 1)), (bev_feature_h, 1, num_points_in_pillar, 1))
        frustum_z = np.tile(frustum_z.reshape((1, 1, num_points_in_pillar, 1)), (bev_feature_h, bev_feature_w, 1, 1))
        frustum_ones = np.ones_like(frustum_x)
        # 组合成物理BEV空间坐标系  (40, 40, 4, 3)
        frustum = np.concatenate([frustum_x, frustum_y, frustum_z, frustum_ones], axis=-1)
        frustum = frustum[None, :].repeat(n_cam, axis=0)[..., None].reshape(n_cam, bev_feature_h, bev_feature_w, num_points_in_pillar, 1, 4)

        # TODO XYZ
        # (4 4, 4) -> (4, h, w, z, 4, 4)
        # ego2camera_matrix = np.tile(ego2camera_matrix.T .reshape(n_cam, 1, 1, 1, 4, 4),
        #                             (1, bev_feature_h, bev_feature_w, num_points_in_pillar, 1, 1))
        frustum = torch.from_numpy(frustum).float()
        ######################################
        # 1. 左乘bda的逆
        if bda is not None:
            bda_inv = torch.inverse(bda.view(1, 1, 1, 1, 3, 3))           # (1,1,1,1,3,3)
            frustum_3d = frustum[..., :3]                                # (n_cam,h,w,z,3)
            frustum_3d = bda_inv.matmul(frustum_3d.unsqueeze(-1)).squeeze(-1)  # 逆变换
            frustum = torch.cat([frustum_3d, frustum[..., 3:]], dim=-1)

            frustum[..., :3] = frustum[..., :3] - sensor2egos[:,:3, 3].view(n_cam, 1, 1, 1, 1, 3)  # 平移

        # 2 ego->camera
        ego2camera_matrix = np.transpose(ego2camera_matrix, (0, 2, 1))
        ego2camera_matrix = np.tile(ego2camera_matrix.reshape(n_cam, 1, 1, 1, 4, 4),
                                    (1, bev_feature_h, bev_feature_w, num_points_in_pillar, 1, 1))
        
        frustum_reshaped = frustum.permute(0, 1, 2, 3, 5, 4)
        points = torch.from_numpy(ego2camera_matrix.astype(np.float32))@frustum_reshaped
                                  
        position_in_camera = points.reshape(n_cam, bev_feature_h, bev_feature_w, num_points_in_pillar, 4, 1).squeeze()


        ####################################
        depth = position_in_camera[..., 2]

        # TODO debug
        '''
        Args:
        frustum: (6, 200, 200, 4, 1, 4) (n_cam, h, w, z, 1, (x, y, z, 1))
        bda: (3, 3)
        bda_inv: (1, 1, 1, 1, 3, 3)
        frustum_3d: (6, 200, 200, 4, 1, 3) (n_cam, h ,w, z, 1, (x, y, z))
        frustum_tensor: (6, 200, 200, 4, 1, 4)
        '''

        # # 2. ego -> camera
        # ego2cam = torch.from_numpy(ego2camera_matrix).float()            # (6, 200, 200, 4, 4, 4)
        # cam_points = torch.einsum("chwzij,chwzkj->chwzki",
        #                   ego2cam.inverse(),
        #                   frustum)    
        # cam_points = cam_points[..., :3]                                  # (n_cam,h,w,z,1, 3)      

        '''
        Args:
        cam_points: (6, 200, 200, 4, 1, 3)
        '''
        # 3. camera -> (du,dv,d)
        cam_points = position_in_camera[..., :3]  # 去掉倒数第二维的 1，形状变为 (n_cam, h, w, z, 3) 
        uvd = torch.einsum("cij,chwzj->chwzi",
                        intrins,
                        cam_points)          # (n_cam,h,w,z,3)
        duv = uvd[..., :2] / uvd[..., 2:3]                              # (n_cam,h,w,z,2)
        d   = uvd[..., 2]                                               # (n_cam,h,w,z)

        # 4. 逆 2D 数据增强（post_rot & post_trans）
        uvd_hom = torch.cat([duv, torch.ones_like(duv[..., :1])], dim=-1)  # (n_cam,h,w,z,3)
        
        uvd_hom += post_trans.view(n_cam, 1, 1, 1, 3)

        uvd_hom = torch.einsum("cij,chwzj->chwzi",
                            post_rots,
                            uvd_hom)  # (n_cam,h,w,z,3)

        # 最终与原 frustum 同域的 (u,v,d)
        u = uvd_hom[..., 0]                                             # (n_cam,h,w,z)
        v = uvd_hom[..., 1]                                             # (n_cam,h,w,z)
        d = d                                                           # (n_cam,h,w,z)

        n_cam, h, w, z = u.shape
        ori_height = image_origin_shape[2]
        ori_width = image_origin_shape[3]
        ori_depth = num_points_in_pillar


        #   def img_transform_core(self, img, resize_dims, crop, flip, rotate):
        #     # adjust image
        #     img = img.resize(resize_dims)
        #     img = img.crop(crop)
        #     if flip:
        #         img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
        #     img = img.rotate(rotate)
        # return img
        #### 生成crop mask
        
        # 首先 resize the image accordingly
        # 然后，crop the image based on the crop
        # 接着，如果flip=1，那我们transpose这个image
        # 然后rotate这个image，得到最后的mask。
        # 最后，将这个mask进行逆运算，得到对应的原始的图像的mask
        # 3. 对每个相机应用旋转
        # TODO 确认所有的操作是在原始的大小下进行的操作，还是裁剪后的大小。如果是在裁剪完的图上做的话，把mask的大小还原到原始大小上进行crop mask
        #   crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
        uv = torch.stack([u, v], dim=-1)
        
        # Initialize final valid mask (H,W,Z)
        final_valid_mask = torch.zeros((n_cam, h, w, num_points_in_pillar), dtype=torch.bool)

        for cam_idx in range(n_cam):
            # Create two images:
            # 1. For marking original points (with IDs)
            # 2. For transformed visibility check
            img_marker = Image.new("L", (ori_width, ori_height), 0)
            pixels_marker = img_marker.load()
            
            # Create ID mapping (u,v) -> (i,j,k)
            id_map = {}
            uv_coords = uv[cam_idx].round().long()
            
            # Assign unique IDs to each point
            current_id = 1
            for i in range(w):
                for j in range(h):
                    for k in range(z):
                        u_img, v_img = uv_coords[i, j, k]
                        if 0 <= u_img < ori_width and 0 <= v_img < ori_height:
                            pixels_marker[u_img, v_img] = current_id
                            id_map[current_id] = (i, j, k)
                            current_id += 1
            
            # Apply transformations to the marked image
            resize_a, resize_b = np.array(resize_dims[cam_idx])
            img_marker = img_marker.resize((resize_a, resize_b))
            img_marker = img_marker.crop(np.array(crops[cam_idx]))
            if np.array(flips[cam_idx]):
                img_marker = img_marker.transpose(Image.FLIP_LEFT_RIGHT)
            if np.array(rotates[cam_idx]) is not None:
                img_marker = img_marker.rotate(np.array(rotates[cam_idx]))
            
            # Find surviving points
            img_np = np.array(img_marker)
            surviving_ids = img_np[img_np > 0]
            
            # Update final valid mask
            for sid in surviving_ids:
                i, j, k = id_map[sid]
                final_valid_mask[cam_idx, i, j, k] = True
        
    
    

        # mask掉Z小于0的 (4, 40, 40, 4, 1)
        camera_mask = depth > 1e-3

        # mask掉投影超出图像边界的点 (4, 6400)
        u_mask = (u < image_origin_shape[3]) & (u >= 1e-3)
        v_mask = (v < image_origin_shape[2]) & (v >= 1e-3)
        image_mask = u_mask & v_mask
        # (4, 40, 40, 4, 1) -> (4, 1, 40, 40, 4,) -> (4, 6400)
        camera_mask = camera_mask.reshape(4, 1, -1).squeeze()
        image_mask = image_mask.reshape(4, 1, -1).squeeze()
        crop_mask = final_valid_mask.reshape(4, 1, -1).squeeze()

        # (4, 6400)
        total_mask = (image_mask & camera_mask & crop_mask).squeeze().reshape(n_cam, -1)

        # 计算backbone缩放后的特征图的坐标
        x = u / image_origin_shape[3] * image_feature_w
        y = v / image_origin_shape[2] * image_feature_h

        x = x.reshape(6, 1, -1).squeeze()
        y = y.reshape(6, 1, -1).squeeze()

        # (3, 6, 6400)
        grid_in_image = torch.cat([total_mask[None, ...], x[None, ...], y[None, ...]], axis=0)
        return grid_in_image
    
    def __call__(self, results):
        # results['img_inputs'] = self.get_inputs(results)
        # TODO view_transform的get_ego_coor的逆操作
        mapping_dict = self.get_map_dict(results)

        imgs_aug, sensor2egos, ego2globals, intrins, post_rots, post_trans, bda, imgs_ori = results['img_inputs']
        results['img_inputs'] = (imgs_aug, sensor2egos, ego2globals, intrins, post_rots, 
                                 post_trans, bda, imgs_ori, mapping_dict)
        # imgs_aug, sensor2egos, ego2globals, intrins, post_rots, post_trans, bda, imgs_ori = results['img_inputs']
        # mapping_dict = results['mapping_dict_M']
        return results
