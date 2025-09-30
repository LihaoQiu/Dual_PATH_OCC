# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from mmcv.runner import BaseModule, force_fp32
from mmdet3d.models.builder import NECKS
from ...ops import bev_pool_v2
from torch.cuda.amp.autocast_mode import autocast
import torch.nn.functional as F
import numpy as np
from .m2bev_neck import M2BevNeck
from PIL import Image

@NECKS.register_module(force=True)
class FastBEV_DepthGridSample_ViewTransformer(BaseModule):
    r"""Lift-Splat-Shoot view transformer with BEVPoolv2 implementation.

    Please refer to the `paper <https://arxiv.org/abs/2008.05711>`_ and
        `paper <https://arxiv.org/abs/2211.17111>`

    Args:
        grid_config (dict): Config of grid alone each axis in format of
            (lower_bound, upper_bound, interval). axis in {x,y,z,depth}.
        input_size (tuple(int)): Size of input images in format of (height,
            width).
        downsample (int): Down sample factor from the input size to the feature
            size.
        in_channels (int): Channels of input feature.
        out_channels (int): Channels of transformed feature.
        accelerate (bool): Whether the view transformation is conducted with
            acceleration. Note: the intrinsic and extrinsic of cameras should
            be constant when 'accelerate' is set true.
        sid (bool): Whether to use Spacing Increasing Discretization (SID)
            depth distribution as `STS: Surround-view Temporal Stereo for
            Multi-view 3D Detection`.
        collapse_z (bool): Whether to collapse in z direction.
    """

    def __init__(
        self,
        grid_config,
        input_size,
        pred_dict_range=None,
        bev_feature_shape=None,
        cam_config=None,
        downsample=16,
        in_channels=512,
        out_channels=64,
        neck_C = 4,
        wheelbase=1.4,
        loss_grid_sample_weight=1,
        accelerate=False,
        sid=False,
        collapse_z=True,
        use_mask=False,
        class_balance=False,
    ):
        super(FastBEV_DepthGridSample_ViewTransformer, self).__init__()
        self.grid_config = grid_config
        self.downsample = downsample
        self.create_grid_infos(**grid_config)
        self.sid = sid

        ######
        self.pred_dict_range = pred_dict_range
        self.bev_feature_shape = bev_feature_shape
        self.cam_config = cam_config
        self.loss_grid_sample_weight=loss_grid_sample_weight
        self.use_mask = use_mask
        self.class_balance = class_balance
        ######

        self.D = int((grid_config['depth'][1] - grid_config['depth'][0]) / grid_config['depth'][2])

        self.depth = grid_config['depth'][1]
        self.depth_step = grid_config['depth'][2]

        self.in_channels = in_channels
        self.out_channels = out_channels


        self.depth_net = nn.Conv2d(
            in_channels, self.D + self.out_channels, kernel_size=1, padding=0)

        self.height_fuse = M2BevNeck(in_channels=self.out_channels * self.n_points_per_pillar,
                                   out_channels=self.out_channels * neck_C,
                                   num_layers=2,
                                   stride=1,
                                   is_transpose=False,
                                   fuse=dict(in_channels=self.out_channels * self.n_points_per_pillar, out_channels=self.out_channels * self.n_points_per_pillar),
                                   norm_cfg=dict(type='BN', requires_grad=True))

    def create_grid_infos(self, x, y, z, **kwargs):
        """Generate the grid information including the lower bound, interval,
        and size.

        Args:
            x (tuple(float)): Config of grid alone x axis in format of
                (lower_bound, upper_bound, interval).
            y (tuple(float)): Config of grid alone y axis in format of
                (lower_bound, upper_bound, interval).
            z (tuple(float)): Config of grid alone z axis in format of
                (lower_bound, upper_bound, interval).
            **kwargs: Container for other potential parameters
        """
        self.grid_lower_bound = torch.Tensor([cfg[0] for cfg in [x, y, z]])     # (min_x, min_y, min_z)
        self.grid_interval = torch.Tensor([cfg[2] for cfg in [x, y, z]])        # (dx, dy, dz)
        self.grid_size = torch.Tensor([(cfg[1] - cfg[0]) / cfg[2]
                                       for cfg in [x, y, z]])     
        self.n_points_per_pillar =  int(self.grid_size[2])     # (Dx, Dy, Dz)


    def get_mlp_input(self, rot, tran, intrin, post_rot, post_tran, bda):
        return None
    
    
    def apply_transforms_to_uv(
        self,
        uv: torch.Tensor,           # [B, n_cam, w, h, z, 2]   float
        resize_dims: torch.Tensor,  # [B, n_cam, 2]   int or float
        crops: torch.Tensor,        # [B, n_cam, 4]   [x1, y1, x2, y2]
        flips: torch.Tensor,        # [B, n_cam]      bool
        rotates: torch.Tensor,      # [B, n_cam]      float (degrees)
        ori_width: int,
        ori_height: int,
    ):
        """
        Batched GPU-accelerated version of visibility check.
        
        Returns:
            final_valid_mask: [B, n_cam, w, h, z]   bool
        """
        B, n_cam, w, h, z, _ = uv.shape
        device = uv.device

        # Flatten spatial dims: treat all (i,j,k) points independently
        uv_flat = uv.view(B, n_cam, -1, 2)  # [B, n_cam, w*h*z, 2]
        mask = torch.ones((B, n_cam, w * h * z), dtype=torch.bool, device=device)

        # Step 1: Round and check if in original image bounds
        uv_round = uv_flat.round().long()  # [B, n_cam, N, 2]
        u, v = uv_round[..., 0], uv_round[..., 1]  # [B, n_cam, N]

        # Check bounds in original image
        valid_orig = (u >= 0) & (u < ori_width) & (v >= 0) & (v < ori_height)
        mask = mask & valid_orig

        # Convert to float for affine transforms
        uv_norm = uv_flat  # we'll work in pixel coordinates

        # Step 2: Apply resize (scale)
        # resize_dims: [B, n_cam, 2] -> [B, n_cam, 1, 2]
        resize_dims = resize_dims.to(device).float().unsqueeze(2)  # [B, n_cam, 1, 2]
        ori_dims = torch.tensor([ori_width, ori_height], device=device).float()  # [2]
        scale = resize_dims / ori_dims  # [B, n_cam, 1, 2]
        uv_norm = uv_norm * scale  # [B, n_cam, N, 2]

        # Step 3: Apply crop
        # crops: [B, n_cam, 4] -> x1, y1, x2, y2
        crops = crops.to(device).float().view(B, n_cam, 1, 4)  # [B, n_cam, 1, 4]
        x1, y1 = crops[..., 0], crops[..., 1]
        # Translate coordinates: subtract crop origin
        uv_norm[..., 0] -= x1
        uv_norm[..., 1] -= y1

        # Check if points are inside cropped region
        crop_w = crops[..., 2] - crops[..., 0]  # [B, n_cam, 1]
        crop_h = crops[..., 3] - crops[..., 1]
        in_crop = (uv_norm[..., 0] >= 0) & (uv_norm[..., 0] < crop_w) & \
                (uv_norm[..., 1] >= 0) & (uv_norm[..., 1] < crop_h)
        mask = mask & in_crop

        # Step 4: Apply flip (horizontal)
        flips = flips.to(device).bool()  # [B, n_cam]
        for b in range(B):
            for cam_idx in range(n_cam):
                if flips[b, cam_idx]:
                    # Flip u coordinate: new_u = (crop_w - 1 - u)
                    width = crop_w[b, cam_idx]
                    uv_norm[b, cam_idx, :, 0] = width - 1 - uv_norm[b, cam_idx, :, 0]

        # Step 5: Apply rotation (around center of cropped image)
        rotates = rotates.to(device).float()  # [B, n_cam] in degrees
        for b in range(B):
            for cam_idx in range(n_cam):
                angle_deg = rotates[b, cam_idx]
                if abs(angle_deg) > 1e-3:  # avoid no-op
                    angle_rad = torch.deg2rad(angle_deg)
                    center_x = (crop_w[b, cam_idx] - 1) / 2
                    center_y = (crop_h[b, cam_idx] - 1) / 2

                    # Translate to center
                    u_c = uv_norm[b, cam_idx, :, 0] - center_x
                    v_c = uv_norm[b, cam_idx, :, 1] - center_y

                    # Rotate
                    cos_a, sin_a = torch.cos(angle_rad), torch.sin(angle_rad)
                    new_u = cos_a * u_c - sin_a * v_c
                    new_v = sin_a * u_c + cos_a * v_c

                    # Translate back
                    uv_norm[b, cam_idx, :, 0] = new_u + center_x
                    uv_norm[b, cam_idx, :, 1] = new_v + center_y

                    # Update mask: check if rotated points are still in bounds
                    in_rot = (uv_norm[b, cam_idx, :, 0] >= 0) & (uv_norm[b, cam_idx, :, 0] < crop_w[b, cam_idx]) & \
                            (uv_norm[b, cam_idx, :, 1] >= 0) & (uv_norm[b, cam_idx, :, 1] < crop_h[b, cam_idx])
                    mask[b, cam_idx] &= in_rot

        # Final valid mask
        final_valid_mask = mask.view(B, n_cam, w, h, z)  # reshape back

        return final_valid_mask

    def get_mapping_dict(self, results, crop_mask_infos):
        '''
        pred_dict_range: [(-10, 10), (-10, 10), (-1.0, 2.0)]
        bev_feature_shape: (40, 40, 4)
        image_feature_shape: (120, 160)
        camera_param: ['camera_intrinsic', 'ego2camera_matrix', 'image_orgin_shape', 'distort_param'])
        '''
        # import pdb;pdb.set_trace()
        imgs_aug, sensor2egos, ego2globals, intrins, post_rots, post_trans, bda, imgs_ori = results
        crops, resizes, resize_dims, rotates, flips = crop_mask_infos

        image_feature_shape = (imgs_ori.shape[2] // self.cam_config['downsample'], imgs_ori.shape[3] // self.cam_config['downsample'])
        x_range, y_range, z_range = self.pred_dict_range[0], self.pred_dict_range[1], self.pred_dict_range[2]
        bev_feature_h, bev_feature_w, num_points_in_pillar = self.bev_feature_shape[0], self.bev_feature_shape[1], \
                                                             self.bev_feature_shape[2]
        image_feature_h, image_feature_w = image_feature_shape[0], image_feature_shape[1]
        
        image_origin_shape = imgs_ori.shape

        # 2. 生成Frustum网格（PyTorch版）
        grid_size = [(x_range[1] - x_range[0]) / bev_feature_h,
                    (y_range[1] - y_range[0]) / bev_feature_w,
                    (z_range[1] - z_range[0]) / num_points_in_pillar]
        
        # 使用torch.linspace替代np.linspace（直接生成GPU张量）
        frustum_x = torch.linspace(
            x_range[1] - grid_size[0]/2,
            x_range[0] + grid_size[0]/2,
            bev_feature_h,
            device=sensor2egos.device  # 自动继承输入张量的设备
        )
        frustum_y = torch.linspace(
            y_range[1] - grid_size[1]/2,
            y_range[0] + grid_size[1]/2,
            bev_feature_w,
            device=sensor2egos.device
        )
        frustum_z = torch.linspace(
            z_range[0],
            z_range[1],
            num_points_in_pillar,
            device=sensor2egos.device
        )

        # 使用PyTorch广播机制替代np.tile
        frustum_x = frustum_x.view(-1, 1, 1, 1).expand(-1, bev_feature_w, num_points_in_pillar, 1)
        frustum_y = frustum_y.view(1, -1, 1, 1).expand(bev_feature_h, -1, num_points_in_pillar, 1)
        frustum_z = frustum_z.view(1, 1, -1, 1).expand(bev_feature_h, bev_feature_w, -1, 1)
        frustum_ones = torch.ones_like(frustum_x)
        
        # 拼接为BEV坐标 (H, W, Z, 4)
        frustum = torch.cat([frustum_x, frustum_y, frustum_z, frustum_ones], dim=-1)

        # 扩展为多相机版本 (N_cam, H, W, Z, 1, 4)
        B = sensor2egos.shape[0]
        n_cam = sensor2egos.shape[1]

        frustum = frustum.unsqueeze(0).expand(n_cam, -1, -1, -1, -1).unsqueeze(-2)

        # 再扩展batch维度 (B, n_cam, h, w, z, 1, 4)
        frustum = frustum.unsqueeze(0).expand(B, -1, -1, -1, -1, -1, -1)
        ######################################
        # 1. 左乘bda的逆
        if bda is not None:
            bda_inv = torch.inverse(bda.view(B, 1, 1, 1, 1, 3, 3))
            frustum_3d = frustum[..., :3].permute(0, 1, 2, 3, 4, 6, 5)
            frustum_3d = bda_inv @ frustum_3d  # 直接使用@运算符
            frustum = torch.cat([frustum_3d.permute(0, 1, 2, 3, 4, 6, 5), frustum[..., 3:]], dim=-1)
        # frustum[..., :3] -= sensor2egos[:, :, :3, 3].view(B, n_cam, 1, 1, 1, 1, 3)

        # 4. Ego->Camera转换（避免numpy操作）
        ego2camera_matrix = torch.inverse(sensor2egos)
        ego2camera_matrix = ego2camera_matrix.view(B, n_cam, 1, 1, 1, 4, 4).expand(
            -1, -1, bev_feature_h, bev_feature_w, num_points_in_pillar, -1, -1)
        
        # 矩阵乘法（保持原始维度顺序）
        points = torch.matmul(
            ego2camera_matrix,
            frustum.permute(0, 1, 2, 3, 4, 6, 5)
        )
        position_in_camera = points.squeeze(-1)  # (B, N_cam, H, W, Z, 4)
                                  
         # 返回与原始代码完全一致的输出
        depth = position_in_camera[..., 2]

        # 3. camera -> (du,dv,d)
        depth = position_in_camera[..., 2].unsqueeze(-1)
        cam_points = position_in_camera[..., :3]  # 去掉倒数第二维的 1，形状变为 (B, n_cam, h, w, z, 3) 
        cam_points = cam_points / depth
        intrins = intrins.view(B, n_cam, 1, 1, 1, 3, 3)
        uvd_hom = (intrins @ cam_points.unsqueeze(-1)).squeeze()                             # (B, n_cam,h,w,z,2)
        # d   = uvd[..., 2]                                               # (B, n_cam,h,w,z)

        # 4. 逆 2D 数据增强（post_rot & post_trans）
        uvd_hom = torch.cat([uvd_hom[..., :2], torch.ones_like(uvd_hom[..., :1])], dim=-1)  # (n_cam,h,w,z,3)
        
        post_trans = post_trans.view(B, n_cam, 1, 1, 1, 3)  # [1, n_cam, 1, 1, 1, 3]

        # uvd_hom += post_trans

        post_rots = post_rots.view(B, n_cam, 1, 1, 1, 3, 3)  # [1, n_cam, 1, 1, 1, 3, 3]
        uvd_hom = uvd_hom.unsqueeze(-1)  # [..., 3, 1]

        uvd_hom = post_rots @ uvd_hom  # [B, n_cam, h, w, z, 3, 1]
        uvd_hom = uvd_hom.squeeze(-1)  # [..., 3]

        # 最终与原 frustum 同域的 (u,v,d)
        u = uvd_hom[..., 0]                                             # (B, n_cam,h,w,z)
        v = uvd_hom[..., 1]                                             # (B, n_cam,h,w,z)

        _, _, h, w, z = u.shape
        ori_height = image_origin_shape[3]
        ori_width = image_origin_shape[4]
        ori_depth = num_points_in_pillar

        uv = torch.stack([u, v], dim=-1)
        
        final_valid_mask = self.apply_transforms_to_uv(uv=uv,
                                                       resize_dims=resize_dims,
                                                       crops=crops,
                                                       flips=flips,
                                                       rotates=rotates,
                                                       ori_width=ori_width,
                                                       ori_height=ori_height)
    
        # mask掉Z小于0的 (4, 40, 40, 4, 1)
        camera_mask = depth > 1e-3

        # mask掉投影超出图像边界的点 (4, 6400)
        u_mask = (u < image_origin_shape[3]) & (u >= 1e-3)
        v_mask = (v < image_origin_shape[2]) & (v >= 1e-3)
        image_mask = u_mask & v_mask
        # (4, 40, 40, 4, 1) -> (4, 1, 40, 40, 4,) -> (4, 6400)
        camera_mask = camera_mask.reshape(B, n_cam, 1, -1).squeeze()
        image_mask = image_mask.reshape(B, n_cam, 1, -1).squeeze()
        crop_mask = final_valid_mask.reshape(B, n_cam, 1, -1).squeeze()

        # (4, 6, 6400)
        # total_mask = (image_mask & camera_mask & crop_mask).squeeze().reshape(B, n_cam, -1)

        total_mask = (image_mask & camera_mask).squeeze().reshape(B, n_cam, -1)

        # 计算backbone缩放后的特征图的坐标
        x = u / image_origin_shape[3] * image_feature_w
        y = v / image_origin_shape[2] * image_feature_h

        x = x.reshape(B, n_cam, 1, -1).squeeze()
        y = y.reshape(B, n_cam, 1, -1).squeeze()

        # (3, 4, 6, -1)
        grid_in_image = torch.cat([total_mask[None, ...], x[None, ...], y[None, ...]], axis=0)
        # grid_in_image = torch.cat([total_mask[None, ...], x[None, ...], y[None, ...]], axis=0)
        return grid_in_image
    

    def grid_sample_occupancy_loss(self, occ_pred, voxel_semantics, mask_camera):
        """
        二值占用损失函数，仅预测体素是否被占用
        
        Args:
            occ_pred: (B, Dx, Dy, Dz, 1)  # 注意：最后一个维度大小为1
            voxel_semantics: (B, Dx, Dy, Dz)
            mask_camera: (B, Dx, Dy, Dz)
        Returns:
            dict: 包含二值占用损失的字典
        """
        loss = dict()

        B, C, H, W, Z = occ_pred.shape
        occ_pred = occ_pred.view(B, C, H, W, Z)

        Z_out = mask_camera.shape[-1]
        if Z != Z_out:
            occ_pred = F.interpolate(
                occ_pred,
                size=(H, W, Z_out),
                mode='trilinear',
                align_corners=True
            )  
            voxel_semantics = F.interpolate(
                voxel_semantics,
                size=(H, W, Z_out),
                mode='trilinear',
                align_corners=True
            ) 
        

        # 提取第一个通道作为占用预测 (logits)，
        occupancy_logits = occ_pred.squeeze(1) # [B, H, W, Z]

        # 创建二值标签：0=未占用，1=占用
        # 假设原始标签中0表示未占用，>0表示占用
        binary_labels = (voxel_semantics > 0).float()  # (B, Dx, Dy, Dz)
        # binary_labels = binary_labels[mask_camera]

        if self.use_mask:
            # 展平所有张量
            binary_labels = binary_labels.reshape(-1)            # (B*Dx*Dy*Dz,)
            occupancy_pred = occupancy_logits.reshape(-1)          # (B*Dx*Dy*Dz,)
            mask_camera = mask_camera.reshape(-1).float()        # (B*Dx*Dy*Dz,)
            
            nonzero_mask = (binary_labels > 0) & (mask_camera > 0)
            if nonzero_mask.sum() > 0:
            # 在非0样本上计算L2 Loss
                loss_value = F.mse_loss(
                    occupancy_pred[nonzero_mask],
                    binary_labels[nonzero_mask],
                    reduction='mean'
                )
            else:
                # 如果没有非0样本，损失为0
                loss_value = torch.tensor(0.0, device=occupancy_pred.device)
                    # 计算正负样本权重（用于类别平衡）
                    
            # if self.class_balance:
            #     # 计算正样本（占用）和负样本（空闲）的数量
            #     num_positive = (binary_labels == 1).sum()
            #     num_negative = (binary_labels == 0).sum()
                
            #     # 避免除以零
            #     if num_positive == 0 or num_negative == 0:
            #         pos_weight = torch.tensor(1.0, device=occupancy_logits.device)
            #     else:
            #         # 正样本权重与负样本数量成正比
            #         pos_weight = num_negative / num_positive
            # else:
            #     pos_weight = torch.tensor(1.0, device=occupancy_logits.device)
            
            # # 创建二值交叉熵损失函数
            # bce_loss = torch.nn.BCEWithLogitsLoss(
            #     reduction='none', 
            #     pos_weight=pos_weight
            # )
            
            # # 计算每个体素的损失
            # per_voxel_loss = bce_loss(occupancy_pred, binary_labels)

            # # 应用相机掩码
            # masked_loss = per_voxel_loss * mask_camera
            
            # masked_loss = masked_loss[nonzero_mask]
            
            # # 计算平均损失
            # if mask_camera.sum() > 0:
            #     loss_value = masked_loss.sum() / mask_camera.sum()
            # else:
            #     loss_value = masked_loss.sum() * 0  # 如果没有有效样本，损失为0    
            
            # #######################
            # pos_count = nonzero_mask.sum()
            # if pos_count > 0:
            #     bce_pos_only = masked_loss.sum() / (pos_count.float())
            # else:
            #     bce_pos_only = masked_loss.sum() * 0.0
                
            
            # # ===== 添加 IoU Loss（soft-Jaccard）=====
            # eps = 1e-6
            # valid_mask = (mask_camera > 0)  # bool, 与 BCE 不同：IoU 需要看正负整体

            # # 概率而不是 logits
            # probs = torch.sigmoid(occupancy_pred)

            # # 取有效区域
            # p = probs[valid_mask]
            # y = binary_labels[valid_mask]

            # if p.numel() == 0 or y.sum() == 0:
            #     # 没有可评估像素或 GT 全空：不惩罚
            #     iou_loss = torch.zeros((), device=occupancy_pred.device)
            # else:
            #     inter = (p * y).sum()
            #     union = (p + y - p * y).sum()
            #     iou = inter / (union + eps)
            #     iou_loss = 1.0 - iou

            # total_loss = bce_pos_only + iou_loss
            # ##########
        else:
            # 展平所有张量
            binary_labels = binary_labels.reshape(-1)            # (B*Dx*Dy*Dz,)
            occupancy_logits = occupancy_logits.reshape(-1)          # (B*Dx*Dy*Dz,)
            
            # 计算正负样本权重
            if self.class_balance:
                num_positive = (binary_labels == 1).sum()
                num_negative = (binary_labels == 0).sum()
                
                if num_positive == 0 or num_negative == 0:
                    pos_weight = torch.tensor(1.0, device=occupancy_logits.device)
                else:
                    pos_weight = num_negative / num_positive
            else:
                pos_weight = torch.tensor(1.0, device=occupancy_logits.device)
            
            # 创建二值交叉熵损失函数
            bce_loss = torch.nn.BCEWithLogitsLoss(
                pos_weight=pos_weight
            )

            loss_value = bce_loss(occupancy_logits, binary_labels)
            
        loss['loss_grid_sample'] = self.loss_grid_sample_weight * loss_value
        
        return loss
    
    def forward(self, input, img_metas):
        """Transform image-view feature into bird-eye-view feature.

        Args:
            input (list(torch.tensor)):
                imgs:  (B, N_views, 3, H, W)        # N_views = 6 * (N_history + 1)
                sensor2egos: (B, N_views, 4, 4)
                ego2globals: (B, N_views, 4, 4)
                intrins:     (B, N_views, 3, 3)
                post_rots:   (B, N_views, 3, 3)
                post_trans:  (B, N_views, 3)
                bda_rot:  (B, 3, 3)
        Returns:
            bev_feat: (B, C, Dy, Dx)
            depth: (B*N, D, fH, fW)
        """
        image_feature = input[0]    # (B, N, C_in, fH, fW)
        B, N, C, H, W = image_feature.shape
        # x = x.view(B * N, C, H, W)      # (B*N, C_in, fH, fW)
        #########################################################################
        x = image_feature.view(B * N, C, H, W)      # (B*N, C_in, fH, fW)

        # (B*N, C_in, fH, fW) --> (B*N, D+C, fH, fW)
        x = self.depth_net(x)
        depth_digit = x[:, :self.D, ...]    # (B*N, D, fH, fW)
        tran_feat = x[:, self.D:self.D + self.out_channels, ...].view(B, N, self.out_channels, H, W)    # (B*N, C, fH, fW)
        
        ############ # TODO replace this with gt_depth
        depth = depth_digit.softmax(dim=1).view(B, N, self.D, H, W)   
        gt_depth = input[-1]
        device = gt_depth.device
        
        ########
        _, _, Hgt, Wgt     = gt_depth.shape
        # 1) Downsample GT depth to feature size
        gt_depth = F.interpolate(
            gt_depth.view(B * N, 1, Hgt, Wgt).float(),
            size=(H, W), mode='bilinear', align_corners=True
        ).view(B, N, H, W)   # [B, N, 16, 44]
        
        # 2) Define uniform binning: [near, far) with 0.5 step -> D = 88 bins
        near = 1.0
        far  = 45.0
        step = 0.5
        D_expected = int(round((far - near) / step))  # 44 / 0.5 = 88
        assert self.D == D_expected, f"self.D={self.D} != expected {D_expected} from step {step}"
        
        # 3) Filter invalid (< near). Also clamp to [near, far - eps) so index stays in-range
        valid = gt_depth >= near

        # 4) Clamp to keep index in range [0, D-1] (treat far as open interval)
        gt_clamped = gt_depth.clamp(min=near, max=far - 1e-8)
        
        # 5) Map to bin index
        # Use floor for interval binning [1.0,1.5), [1.5,2.0), ... [44.5,45.0)
        bin_pos = (gt_clamped - near) / step                  # [B,N,H,W] in [0, D)
        idx = bin_pos.floor().long().clamp_(0, self.D - 1)    # [B,N,H,W]
        
        # 6) One-hot over D and zero-out invalid pixels
        gt_vol = F.one_hot(idx, num_classes=self.D)           # [B,N,H,W,D]
        gt_vol = gt_vol.permute(0, 1, 4, 2, 3).contiguous()   # [B,N,D,H,W]
        gt_vol = gt_vol.to(dtype=gt_depth.dtype)
        
        # Zero-out invalid (<1.0) so those pixels contribute nothing
        gt_vol = gt_vol * valid.unsqueeze(2).to(gt_vol.dtype) # [B,N,D,H,W]
        ############################################################################

        bev_x, bev_y, bev_z = int(self.grid_size[0]), int(self.grid_size[1]), int(self.grid_size[2])

        # (3, 4, 6, 200*200*4)
        grid_in_image = input[-3].contiguous()

        grid_in_image = grid_in_image.permute(1, 2, 0, 3)

        total_mask = grid_in_image[:, :, 0, ...]  # (N, 6400)
        x = grid_in_image[:, :,1, ...]   # (N, 6400)
        y = grid_in_image[:,:, 2, ...]   # (N, 6400)
        # d = grid_in_image[:,3, ...]  # (N, 6400)

        x_normalized = (x / (W - 1)) * 2 - 1  # 归一化到 [-1, 1]
        y_normalized = (y / (H - 1)) * 2 - 1  # 归一化到 [-1, 1]
        d_normalized = (y / (self.depth - 1)) * 2 - 1

        grid = torch.stack([x_normalized, y_normalized, d_normalized], dim=-1)  # (N, 6400, 2)
        # grid = torch.stack([x_normalized, y_normalized], dim=-1)  # (N, 6400, 2)
        # grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)  # (B, N, 6400, 2)

        # bev_feature = torch.zeros(B, self.out_channels, bev_x, bev_y, bev_z, device=image_feature.device)
        bev_depth_feature = torch.zeros(B, 1, bev_x, bev_y, bev_z, device=image_feature.device)
        gt_bev_depth_feature = torch.zeros(B, 1, bev_x, bev_y, bev_z, device=image_feature.device, requires_grad=False)

        # 遍历每个相机
        for cam_id in range(N):
            # 提取当前相机的图像特征
            single_image_feature = tran_feat[:, cam_id]  # (B, C, H, W)
            single_depth = depth[:, cam_id] 
            
            gt_single_depth = gt_vol[:, cam_id]

            mask = total_mask[:, cam_id, :].bool()
            mask = mask.view(B, bev_x, bev_y, bev_z)
            single_grid = grid[:, cam_id,:, :2].reshape(B, bev_x, bev_y, bev_z, 2)
            # single_grid = grid[:, cam_id].reshape(B, bev_x, bev_y, bev_z, 2)

            ########################################################################################
            grid_pad = grid[:, cam_id].reshape(B, bev_x, bev_y, bev_z, 3)
            sampled_depth_feature = F.grid_sample(single_depth.view(B, 1, self.D, H, W), grid_pad.view(B, 1, 1, -1, 3).float(), align_corners=True).view(B, 1, bev_x, bev_y, bev_z)
            
            with torch.no_grad():
                grid_pad_gt = grid_pad.detach()
                gt_single_depth = gt_single_depth.detach()
                gt_sampled_depth_feature = F.grid_sample(gt_single_depth.view(B, 1, self.D, H, W), grid_pad_gt.view(B, 1, 1, -1, 3).float(), align_corners=True).view(B, 1, bev_x, bev_y, bev_z)
                gt_bev_depth_feature += gt_sampled_depth_feature
            ########################################################################################
            assert not gt_bev_depth_feature.requires_grad
            ########################################################################################
            bev_depth_feature += sampled_depth_feature
            ########################################################################################
        
        return bev_depth_feature, gt_bev_depth_feature
