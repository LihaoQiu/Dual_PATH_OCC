# Copyright (c) OpenMMLab. All rights reserved.
import torch
from torch import nn
from mmcv.cnn import ConvModule
from mmcv.runner import BaseModule
import numpy as np
from mmdet3d.models.builder import HEADS, build_loss
from ..losses.semkitti_loss import sem_scal_loss, geo_scal_loss
from ..losses.lovasz_softmax import lovasz_softmax
import torch.nn.functional as F

nusc_class_frequencies = np.array([
    944004,
    1897170,
    152386,
    2391677,
    16957802,
    724139,
    189027,
    2074468,
    413451,
    2384460,
    5916653,
    175883646,
    4275424,
    51393615,
    61411620,
    105975596,
    116424404,
    1892500630
])


@HEADS.register_module()
class BEVOCCHead3D(BaseModule):
    def __init__(self,
                 in_dim=32,
                 out_dim=32,
                 use_mask=True,
                 num_classes=18,
                 use_predicter=True,
                 class_balance=False,
                 loss_occ=None
                 ):
        super(BEVOCCHead3D, self).__init__()
        self.out_dim = out_dim
        out_channels = out_dim if use_predicter else num_classes
        self.final_conv = ConvModule(
            in_dim,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
            conv_cfg=dict(type='Conv3d')
        )
        self.use_predicter = use_predicter
        if use_predicter:
            self.predictor = nn.Sequential(
                nn.Linear(self.out_dim, self.out_dim*2),
                nn.Softplus(),
                nn.Linear(self.out_dim*2, num_classes),
            )

        self.num_classes = num_classes
        self.use_mask = use_mask
        self.class_balance = class_balance
        if self.class_balance:
            class_weights = torch.from_numpy(1 / np.log(nusc_class_frequencies[:num_classes] + 0.001))
            self.cls_weights = class_weights
            loss_occ['class_weight'] = class_weights

        self.loss_occ = build_loss(loss_occ)

    def forward(self, img_feats):
        """
        Args:
            img_feats: (B, C, Dz, Dy, Dx)

        Returns:

        """
        # (B, C, Dz, Dy, Dx) --> (B, C, Dz, Dy, Dx) --> (B, Dx, Dy, Dz, C)
        occ_pred = self.final_conv(img_feats).permute(0, 4, 3, 2, 1)
        if self.use_predicter:
            # (B, Dx, Dy, Dz, C) --> (B, Dx, Dy, Dz, 2*C) --> (B, Dx, Dy, Dz, n_cls)
            occ_pred = self.predictor(occ_pred)

        return occ_pred

    def loss(self, occ_pred, voxel_semantics, mask_camera):
        """
        Args:
            occ_pred: (B, Dx, Dy, Dz, n_cls)
            voxel_semantics: (B, Dx, Dy, Dz)
            mask_camera: (B, Dx, Dy, Dz)
        Returns:

        """
        loss = dict()
        voxel_semantics = voxel_semantics.long()
        if self.use_mask:
            mask_camera = mask_camera.to(torch.int32)   # (B, Dx, Dy, Dz)
            # (B, Dx, Dy, Dz) --> (B*Dx*Dy*Dz, )
            voxel_semantics = voxel_semantics.reshape(-1)
            # (B, Dx, Dy, Dz, n_cls) --> (B*Dx*Dy*Dz, n_cls)
            preds = occ_pred.reshape(-1, self.num_classes)
            # (B, Dx, Dy, Dz) --> (B*Dx*Dy*Dz, )
            mask_camera = mask_camera.reshape(-1)

            if self.class_balance:
                valid_voxels = voxel_semantics[mask_camera.bool()]
                num_total_samples = 0
                for i in range(self.num_classes):
                    num_total_samples += (valid_voxels == i).sum() * self.cls_weights[i]
            else:
                num_total_samples = mask_camera.sum()

            loss_occ = self.loss_occ(
                preds,      # (B*Dx*Dy*Dz, n_cls)
                voxel_semantics,    # (B*Dx*Dy*Dz, )
                mask_camera,        # (B*Dx*Dy*Dz, )
                avg_factor=num_total_samples
            )
        else:
            voxel_semantics = voxel_semantics.reshape(-1)
            preds = occ_pred.reshape(-1, self.num_classes)

            if self.class_balance:
                num_total_samples = 0
                for i in range(self.num_classes):
                    num_total_samples += (voxel_semantics == i).sum() * self.cls_weights[i]
            else:
                num_total_samples = len(voxel_semantics)

            loss_occ = self.loss_occ(
                preds,
                voxel_semantics,
                avg_factor=num_total_samples
            )

        loss['loss_occ'] = loss_occ
        return loss

    def get_occ(self, occ_pred, img_metas=None):
        """
        Args:
            occ_pred: (B, Dx, Dy, Dz, C)
            img_metas:

        Returns:
            List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        """
        occ_score = occ_pred.softmax(-1)    # (B, Dx, Dy, Dz, C)
        occ_res = occ_score.argmax(-1)      # (B, Dx, Dy, Dz)
        occ_res = occ_res.cpu().numpy().astype(np.uint8)     # (B, Dx, Dy, Dz)
        return list(occ_res)


@HEADS.register_module()
class BEVOCCHead2D(BaseModule):
    def __init__(self,
                 in_dim=256,
                 out_dim=256,
                 Dz=16,
                 use_mask=True,
                 num_classes=18,
                 use_predicter=True,
                 class_balance=False,
                 loss_occ=None,
                 ):
        super(BEVOCCHead2D, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.Dz = Dz
        out_channels = out_dim if use_predicter else num_classes * Dz
        self.final_conv = ConvModule(
            self.in_dim,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
            conv_cfg=dict(type='Conv2d')
        )
        self.use_predicter = use_predicter
        if use_predicter:
            self.predictor = nn.Sequential(
                nn.Linear(self.out_dim, self.out_dim * 2),
                nn.Softplus(),
                nn.Linear(self.out_dim * 2, num_classes * Dz),
            )

        self.channel_compressor = nn.Conv3d(
            in_channels=64,
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0
        )

        self.use_mask = use_mask
        self.num_classes = num_classes

        self.class_balance = class_balance
        if self.class_balance:
            class_weights = torch.from_numpy(1 / np.log(nusc_class_frequencies[:num_classes] + 0.001))
            self.cls_weights = class_weights
            loss_occ['class_weight'] = class_weights        # ce loss
        self.loss_occ = build_loss(loss_occ)

        self.z_decay_factor = 0.3
        self.z_weight_scale = 3.0
        
    def forward(self, img_feats):
        """
        Args:
            img_feats: (B, C, Dy, Dx)

        Returns:

        """
        # (B, C, Dy, Dx) --> (B, C, Dy, Dx) --> (B, Dx, Dy, C)
        occ_pred = self.final_conv(img_feats).permute(0, 3, 2, 1)
        bs, Dx, Dy = occ_pred.shape[:3]
        if self.use_predicter:
            # (B, Dx, Dy, C) --> (B, Dx, Dy, 2*C) --> (B, Dx, Dy, Dz*n_cls)
            occ_pred = self.predictor(occ_pred)
            occ_pred = occ_pred.view(bs, Dx, Dy, self.Dz, self.num_classes)

        return occ_pred

    def loss(self, occ_pred, voxel_semantics, mask_camera):
        """
        Args:
            occ_pred: (B, Dx, Dy, Dz, n_cls)
            voxel_semantics: (B, Dx, Dy, Dz)
            mask_camera: (B, Dx, Dy, Dz)
        Returns:

        """
        loss = dict()
        voxel_semantics = voxel_semantics.long()
        if self.use_mask:
            mask_camera = mask_camera.to(torch.int32)   # (B, Dx, Dy, Dz)
            # (B, Dx, Dy, Dz) --> (B*Dx*Dy*Dz, )
            voxel_semantics = voxel_semantics.reshape(-1)
            # (B, Dx, Dy, Dz, n_cls) --> (B*Dx*Dy*Dz, n_cls)
            preds = occ_pred.reshape(-1, self.num_classes)
            # (B, Dx, Dy, Dz) --> (B*Dx*Dy*Dz, )
            mask_camera = mask_camera.reshape(-1)

            if self.class_balance:
                valid_voxels = voxel_semantics[mask_camera.bool()]
                num_total_samples = 0
                for i in range(self.num_classes):
                    num_total_samples += (valid_voxels == i).sum() * self.cls_weights[i]
            else:
                num_total_samples = mask_camera.sum()

            loss_occ = self.loss_occ(
                preds,      # (B*Dx*Dy*Dz, n_cls)
                voxel_semantics,    # (B*Dx*Dy*Dz, )
                mask_camera,        # (B*Dx*Dy*Dz, )
                avg_factor=num_total_samples
            )
            loss['loss_occ'] = loss_occ
        else:
            voxel_semantics = voxel_semantics.reshape(-1)
            preds = occ_pred.reshape(-1, self.num_classes)

            if self.class_balance:
                num_total_samples = 0
                for i in range(self.num_classes):
                    num_total_samples += (voxel_semantics == i).sum() * self.cls_weights[i]
            else:
                num_total_samples = len(voxel_semantics)

            loss_occ = self.loss_occ(
                preds,
                voxel_semantics,
                avg_factor=num_total_samples
            )

            loss['loss_occ'] = loss_occ
        return loss

    def loss_with_ramp(self, occ_pred, voxel_semantics, mask_camera):
        """
        Args:
            occ_pred: (B, Dx, Dy, Dz, n_cls)
            voxel_semantics: (B, Dx, Dy, Dz)
            mask_camera: (B, Dx, Dy, Dz)
        Returns:
        """
        loss = dict()
        voxel_semantics = voxel_semantics.long()
        
        # 获取原始形状信息
        B, Dx, Dy, Dz = voxel_semantics.shape
        
        # 创建z方向权重 (z越小权重越大)
        # 你可以根据需要调整权重函数
        z_indices = torch.arange(Dz, dtype=torch.float32, device=voxel_semantics.device)
        
        # 方案1: 线性递减权重 (从底部到顶部线性递减)
        z_weights = (Dz - z_indices) / Dz * self.z_weight_scale + (1 - self.z_weight_scale)
        
        z_weights = torch.sigmoid(z_weights)
        # z_weights = (z_weights - z_weights.min()) / (z_weights.max() - z_weights.min() + 1e-8)
        # # 方案2: 指数递减权重 (更强调底部)
        z_weights = torch.exp(-z_indices / (Dz * self.z_decay_factor))
        
        # 方案3: 分段权重 (底部高权重，顶部低权重)
        bottom_ratio = 0.3  # 底部40%高权重
        z_weights = torch.where(z_indices < Dz * bottom_ratio, 
                               self.z_weight_scale, 
                               1.0)
        
        # 扩展z_weights到完整的voxel grid: (Dz,) -> (B, Dx, Dy, Dz)
        z_weights = z_weights.view(1, 1, 1, Dz).expand(B, Dx, Dy, Dz)
        
        if self.use_mask:
            mask_camera = mask_camera.to(torch.int32)
            
            # Reshape所有tensor
            voxel_semantics = voxel_semantics.reshape(-1)  # (B*Dx*Dy*Dz,)
            preds = occ_pred.reshape(-1, self.num_classes)  # (B*Dx*Dy*Dz, n_cls)
            mask_camera = mask_camera.reshape(-1)  # (B*Dx*Dy*Dz,)
            z_weights = z_weights.reshape(-1)  # (B*Dx*Dy*Dz,)
            
            # 创建综合权重：z_weights * mask_camera
            sample_weights = z_weights * mask_camera.float()
            
            if self.class_balance:
                valid_voxels = voxel_semantics[mask_camera.bool()]
                valid_z_weights = z_weights[mask_camera.bool()]
                num_total_samples = 0
                for i in range(self.num_classes):
                    class_mask = (valid_voxels == i)
                    # 将z权重纳入class balance计算
                    num_total_samples += (valid_z_weights[class_mask].sum() * self.cls_weights[i])
            else:
                # 使用加权的总样本数
                num_total_samples = mask_camera.sum()
            
            loss_occ = self.loss_occ(
                preds,
                voxel_semantics,
                weight=sample_weights,  # 传入z方向加权的权重
                avg_factor=num_total_samples
            )
            loss['loss_occ'] = loss_occ * 8
            
        else:
            voxel_semantics = voxel_semantics.reshape(-1)
            preds = occ_pred.reshape(-1, self.num_classes)
            z_weights = z_weights.reshape(-1)
            
            if self.class_balance:
                num_total_samples = 0
                for i in range(self.num_classes):
                    class_mask = (voxel_semantics == i)
                    # 将z权重纳入class balance计算
                    num_total_samples += (z_weights[class_mask].sum() * self.cls_weights[i])
            else:
                # 使用加权的总样本数
                num_total_samples = z_weights.sum()
            
            loss_occ = self.loss_occ(
                preds,
                voxel_semantics,
                weight=z_weights,  # 传入z方向权重
                avg_factor=num_total_samples
            )
            loss['loss_occ'] = loss_occ
        
        return loss


    def get_occ(self, occ_pred, img_metas=None):
        """
        Args:
            occ_pred: (B, Dx, Dy, Dz, C)
            img_metas:

        Returns:
            List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        """
        occ_score = occ_pred.softmax(-1)    # (B, Dx, Dy, Dz, C)
        occ_res = occ_score.argmax(-1)      # (B, Dx, Dy, Dz)
        occ_res = occ_res.cpu().numpy().astype(np.uint8)     # (B, Dx, Dy, Dz)
        return list(occ_res)
    
    def binary_occupancy_loss(self, occ_pred, voxel_semantics, mask_camera):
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

        B, C, Z, H, W = occ_pred.shape
        occ_pred = occ_pred.view(B, C, H, W, Z)

        Z_out = voxel_semantics.shape[-1]
        if Z != Z_out:
            occ_pred = F.interpolate(
                occ_pred,
                size=(H, W, Z_out),
                mode='trilinear',
                align_corners=True
            )  
        


        # 提取第一个通道作为占用预测 (logits)，
        occupancy_logits = occupancy_logits.squeeze(1) # [B, H, W, Z]

        # 创建二值标签：0=未占用，1=占用
        # 假设原始标签中0表示未占用，>0表示占用
        binary_labels = (voxel_semantics > 0).float()  # (B, Dx, Dy, Dz)
        
        if self.use_mask:
            # 展平所有张量
            binary_labels = binary_labels.reshape(-1)            # (B*Dx*Dy*Dz,)
            occupancy_logits = occupancy_logits.reshape(-1)          # (B*Dx*Dy*Dz,)
            mask_camera = mask_camera.reshape(-1).float()        # (B*Dx*Dy*Dz,)
            
            # 计算正负样本权重（用于类别平衡）
            if self.class_balance:
                # 计算正样本（占用）和负样本（空闲）的数量
                num_positive = (binary_labels == 1).sum()
                num_negative = (binary_labels == 0).sum()
                
                # 避免除以零
                if num_positive == 0 or num_negative == 0:
                    pos_weight = torch.tensor(1.0, device=occupancy_logits.device)
                else:
                    # 正样本权重与负样本数量成正比
                    pos_weight = num_negative / num_positive
            else:
                pos_weight = torch.tensor(1.0, device=occupancy_logits.device)
            
            # 创建二值交叉熵损失函数
            bce_loss = torch.nn.BCEWithLogitsLoss(
                reduction='none', 
                pos_weight=pos_weight
            )
            
            # 计算每个体素的损失
            per_voxel_loss = bce_loss(occupancy_logits, binary_labels)
            
            # 应用相机掩码
            masked_loss = per_voxel_loss * mask_camera
            
            # 计算平均损失
            if mask_camera.sum() > 0:
                loss_value = masked_loss.sum() / mask_camera.sum()
            else:
                loss_value = masked_loss.sum() * 0  # 如果没有有效样本，损失为0    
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
            
        loss['loss_occ_binary'] = loss_value
        
        return loss
    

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

        Z_out = voxel_semantics.shape[-1]
        if Z != Z_out:
            occ_pred = F.interpolate(
                occ_pred,
                size=(H, W, Z_out),
                mode='trilinear',
                align_corners=True
            )  
        

        # 提取第一个通道作为占用预测 (logits)，
        occupancy_logits = occ_pred.squeeze(1) # [B, H, W, Z]

        # 创建二值标签：0=未占用，1=占用
        # 假设原始标签中0表示未占用，>0表示占用
        binary_labels = (voxel_semantics > 0).float()  # (B, Dx, Dy, Dz)
        
        if self.use_mask:
            # 展平所有张量
            binary_labels = binary_labels.reshape(-1)            # (B*Dx*Dy*Dz,)
            occupancy_logits = occupancy_logits.reshape(-1)          # (B*Dx*Dy*Dz,)
            mask_camera = mask_camera.reshape(-1).float()        # (B*Dx*Dy*Dz,)
            
            # 计算正负样本权重（用于类别平衡）
            if self.class_balance:
                # 计算正样本（占用）和负样本（空闲）的数量
                num_positive = (binary_labels == 1).sum()
                num_negative = (binary_labels == 0).sum()
                
                # 避免除以零
                if num_positive == 0 or num_negative == 0:
                    pos_weight = torch.tensor(1.0, device=occupancy_logits.device)
                else:
                    # 正样本权重与负样本数量成正比
                    pos_weight = num_negative / num_positive
            else:
                pos_weight = torch.tensor(1.0, device=occupancy_logits.device)
            
            # 创建二值交叉熵损失函数
            bce_loss = torch.nn.BCEWithLogitsLoss(
                reduction='none', 
                pos_weight=pos_weight
            )
            
            # 计算每个体素的损失
            per_voxel_loss = bce_loss(occupancy_logits, binary_labels)
            
            # 应用相机掩码
            masked_loss = per_voxel_loss * mask_camera
            
            # 计算平均损失
            if mask_camera.sum() > 0:
                loss_value = masked_loss.sum() / mask_camera.sum()
            else:
                loss_value = masked_loss.sum() * 0  # 如果没有有效样本，损失为0    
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
            
        loss['loss_grid_sample'] = loss_value
        
        return loss


@HEADS.register_module()
class BEVOCCHead2DJN(BaseModule):
    def __init__(self,
                 in_dim=256,
                 out_dim=256,
                 Dz=16,
                 use_mask=True,
                 num_classes=18,
                 use_predicter=True,
                 class_balance=False,
                 loss_occ=None,
                 train_od=False
                 ):
        super(BEVOCCHead2DJN, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.Dz = Dz
        out_channels = out_dim if use_predicter else num_classes * Dz
        self.channel_compressor = nn.Conv3d(
            in_channels=64,
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0
        )
        # self.final_conv = ConvModule(
        #     self.in_dim,
        #     out_channels,
        #     kernel_size=3,
        #     stride=1,
        #     padding=1,
        #     bias=True,
        #     conv_cfg=dict(type='Conv2d')
        # )
        self.use_predicter = use_predicter
        # # TODO separate height by jn
        # if use_predicter:
        #     self.predicter1 = nn.Sequential(
        #         nn.Linear(self.out_dim // 2, self.out_dim),
        #         nn.Softplus(),
        #         nn.Linear(self.out_dim, num_classes * Dz // 2),
        #     )
        #     self.predicter2 = nn.Sequential(
        #         nn.Linear(self.out_dim // 2, self.out_dim),
        #         nn.Softplus(),
        #         nn.Linear(self.out_dim, num_classes * Dz // 2),
        #     )
        # TODO FC replaced by conv jn
        # if use_predicter:
        #     self.predicter1 = ConvModule(
        #         self.out_dim // 2,
        #         num_classes * Dz // 2,
        #         kernel_size=3,
        #         stride=1,
        #         padding=1,
        #         bias=True,
        #         conv_cfg=dict(type='Conv2d')
        #     )
        #     self.predicter2 = ConvModule(
        #         self.out_dim // 2,
        #         num_classes * Dz // 2,
        #         kernel_size=3,
        #         stride=1,
        #         padding=1,
        #         bias=True,
        #         conv_cfg=dict(type='Conv2d')
        #     )
        # TODO explicit voxel feats
        self.voxel_conv = ConvModule(
            self.in_dim,
            in_dim * Dz,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
            conv_cfg=dict(type='Conv2d')
        )
        # self.bev_conv = ConvModule(
        #     in_dim * Dz,
        #     in_dim,
        #     kernel_size=3,
        #     stride=1,
        #     padding=1,
        #     bias=True,
        #     conv_cfg=dict(type='Conv2d')
        # )

        if use_predicter:
            self.voxel_predicter = nn.Sequential(
                nn.Linear(self.in_dim, self.in_dim * 2),
                nn.Softplus(),
                nn.Linear(self.in_dim * 2, num_classes),
            )

        self.use_mask = use_mask
        self.num_classes = num_classes

        self.class_balance = class_balance
        if self.class_balance:
            class_weights = torch.from_numpy(1 / np.log(nusc_class_frequencies[:num_classes] + 0.001))
            self.cls_weights = class_weights
            loss_occ['class_weight'] = class_weights        # ce loss
        self.loss_occ = build_loss(loss_occ)
        self.train_od = train_od

    def forward(self, img_feats):
        """
        Args:
            img_feats: (B, C, Dy, Dx)

        Returns:

        """
        # TODO separate height /jacob.wang/projects/Flashocc/FlashOCC/workdirs/flashocc-r50_seperate_height
        # # (B, C, Dy, Dx) --> (B, C, Dy, Dx) --> (B, Dx, Dy, C)
        # occ_pred = self.final_conv(img_feats).permute(0, 3, 2, 1)
        # bs, Dx, Dy = occ_pred.shape[:3]
        # if self.use_predicter:
        #     # (B, Dx, Dy, C) --> (B, Dx, Dy, 2*C) --> (B, Dx, Dy, Dz*n_cls)
        #     # top half
        #     occ_pred1 = self.predicter1(occ_pred[..., :256])
        #     occ_pred1 = occ_pred1.view(bs, Dx, Dy, self.Dz // 2, self.num_classes)
        #
        #     # bottom half
        #     occ_pred2 = self.predicter2(occ_pred[..., 256:])
        #     occ_pred2 = occ_pred2.view(bs, Dx, Dy, self.Dz // 2, self.num_classes)
        #
        #     occ_pred = torch.cat([occ_pred1, occ_pred2], dim=3)
        # return occ_pred

        # TODO FC relaced by conv by jn
        # # (B, C, Dy, Dx) --> (B, C, Dy, Dx) --> (B, Dx, Dy, C)
        # occ_pred = self.final_conv(img_feats)
        # bs, Dx, Dy = occ_pred.shape[0], occ_pred.shape[-1], occ_pred.shape[-2]
        # if self.use_predicter:
        #     # (B, Dx, Dy, C) --> (B, Dx, Dy, 2*C) --> (B, Dx, Dy, Dz*n_cls)
        #     # top half
        #     occ_pred1 = self.predicter1(occ_pred[:, :256]).permute(0, 3, 2, 1)
        #     occ_pred1 = occ_pred1.view(bs, Dx, Dy, self.Dz // 2, self.num_classes)
        #
        #     # bottom half
        #     occ_pred2 = self.predicter2(occ_pred[:, 256:]).permute(0, 3, 2, 1)
        #     occ_pred2 = occ_pred2.view(bs, Dx, Dy, self.Dz // 2, self.num_classes)
        #
        #     occ_pred = torch.cat([occ_pred1, occ_pred2], dim=3)
        #
        # return occ_pred

        # TODO Z*feats -> Z*cls_logits
        # (B, C, Dy, Dx) --> (B, C, Dy, Dx) --> (B, Dx, Dy, C)
        voxel_feats = self.voxel_conv(img_feats).permute(0, 3, 2, 1)
        bs, Dx, Dy = voxel_feats.shape[:3]
        voxel_feats = voxel_feats.view(bs, Dx, Dy, self.Dz, self.in_dim) #([B, 200, 200, 4096]) -> ([6, 200, 200, 16, 256])
        # import pdb;pdb.set_trace()
        if self.use_predicter:
            occ_pred = self.voxel_predicter(voxel_feats) #([B, 200, 200, 16, 256]) -> ([B, 200, 200, 16, 18])

        # TODO bev feats by jn
        # if self.train_od:
        #     bev_feats = torch.cat(voxel_feats.unbind(dim=3), 3).permute(0, 3, 1, 2)
        #     bev_feats = self.bev_conv(bev_feats)
        if self.train_od:
            return occ_pred, img_feats
        else:
            return occ_pred


    def loss(self, occ_pred, voxel_semantics, mask_camera):
        """
        Args:
            occ_pred: (B, Dx, Dy, Dz, n_cls)
            voxel_semantics: (B, Dx, Dy, Dz)
            mask_camera: (B, Dx, Dy, Dz)
        Returns:

        """
        loss = dict()
        voxel_semantics = voxel_semantics.long()
        if self.use_mask:
            mask_camera = mask_camera.to(torch.int32)   # (B, Dx, Dy, Dz)
            # (B, Dx, Dy, Dz) --> (B*Dx*Dy*Dz, )
            voxel_semantics = voxel_semantics.reshape(-1)
            # (B, Dx, Dy, Dz, n_cls) --> (B*Dx*Dy*Dz, n_cls)
            preds = occ_pred.reshape(-1, self.num_classes)
            # (B, Dx, Dy, Dz) --> (B*Dx*Dy*Dz, )
            mask_camera = mask_camera.reshape(-1)

            if self.class_balance:
                valid_voxels = voxel_semantics[mask_camera.bool()]
                num_total_samples = 0
                for i in range(self.num_classes):
                    num_total_samples += (valid_voxels == i).sum() * self.cls_weights[i]
            else:
                num_total_samples = mask_camera.sum()

            loss_occ = self.loss_occ(
                preds,      # (B*Dx*Dy*Dz, n_cls)
                voxel_semantics,    # (B*Dx*Dy*Dz, )
                mask_camera,        # (B*Dx*Dy*Dz, )
                avg_factor=num_total_samples
            )
            loss['loss_occ'] = loss_occ
        else:
            voxel_semantics = voxel_semantics.reshape(-1)
            preds = occ_pred.reshape(-1, self.num_classes)

            if self.class_balance:
                num_total_samples = 0
                for i in range(self.num_classes):
                    num_total_samples += (voxel_semantics == i).sum() * self.cls_weights[i]
            else:
                num_total_samples = len(voxel_semantics)

            loss_occ = self.loss_occ(
                preds,
                voxel_semantics,
                avg_factor=num_total_samples
            )

            loss['loss_occ'] = loss_occ
        return loss

    def get_occ(self, occ_pred, img_metas=None):
        """
        Args:
            occ_pred: (B, Dx, Dy, Dz, C)
            img_metas:

        Returns:
            List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        """
        occ_score = occ_pred.softmax(-1)    # (B, Dx, Dy, Dz, C)
        occ_res = occ_score.argmax(-1)      # (B, Dx, Dy, Dz)
        occ_res = occ_res.cpu().numpy().astype(np.uint8)     # (B, Dx, Dy, Dz)
        return list(occ_res)
    
    def binary_occupancy_loss(self, occ_pred, voxel_semantics, mask_camera):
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

        B, C, Z, H, W = occ_pred.shape
        occ_pred = occ_pred.view(B, C, H, W, Z)

        Z_out = voxel_semantics.shape[-1]
        if Z != Z_out:
            occ_pred = F.interpolate(
                occ_pred,
                size=(H, W, Z_out),
                mode='trilinear',
                align_corners=True
            )  
        


        # 提取第一个通道作为占用预测 (logits)，
        # TODO use conv to make channel 1
        occupancy_logits = self.channel_compressor(occ_pred) # [B, 1, H, W, Z]
        occupancy_logits = occupancy_logits.squeeze(1) # [B, H, W, Z]

        # 创建二值标签：0=未占用，1=占用
        # 假设原始标签中0表示未占用，>0表示占用
        binary_labels = (voxel_semantics > 0).float()  # (B, Dx, Dy, Dz)
        
        if self.use_mask:
            # 展平所有张量
            binary_labels = binary_labels.reshape(-1)            # (B*Dx*Dy*Dz,)
            occupancy_logits = occupancy_logits.reshape(-1)          # (B*Dx*Dy*Dz,)
            mask_camera = mask_camera.reshape(-1).float()        # (B*Dx*Dy*Dz,)
            
            # 计算正负样本权重（用于类别平衡）
            if self.class_balance:
                # 计算正样本（占用）和负样本（空闲）的数量
                num_positive = (binary_labels == 1).sum()
                num_negative = (binary_labels == 0).sum()
                
                # 避免除以零
                if num_positive == 0 or num_negative == 0:
                    pos_weight = torch.tensor(1.0, device=occupancy_logits.device)
                else:
                    # 正样本权重与负样本数量成正比
                    pos_weight = num_negative / num_positive
            else:
                pos_weight = torch.tensor(1.0, device=occupancy_logits.device)
            
            # 创建二值交叉熵损失函数
            bce_loss = torch.nn.BCEWithLogitsLoss(
                reduction='none', 
                pos_weight=pos_weight
            )
            
            # 计算每个体素的损失
            per_voxel_loss = bce_loss(occupancy_logits, binary_labels)
            
            # 应用相机掩码
            masked_loss = per_voxel_loss * mask_camera
            
            # 计算平均损失
            if mask_camera.sum() > 0:
                loss_value = masked_loss.sum() / mask_camera.sum()
            else:
                loss_value = masked_loss.sum() * 0  # 如果没有有效样本，损失为0    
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
            
        loss['loss_occ_binary'] = loss_value
        
        return loss
    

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

        occ_pred = occ_pred.permute(0, 1, 3, 4, 2)
        B, C, H, W, Z = occ_pred.shape
        occ_pred = occ_pred.view(B, C, H, W, Z)

        Z_out = voxel_semantics.shape[-1]
        if Z != Z_out:
            occ_pred = F.interpolate(
                occ_pred,
                size=(H, W, Z_out),
                mode='trilinear',
                align_corners=True
            )  
        

        # 提取第一个通道作为占用预测 (logits)，
        # TODO use conv to make channel 1
        occupancy_logits = self.channel_compressor(occ_pred) # [B, 1, H, W, Z]
        occupancy_logits = occupancy_logits.squeeze(1) # [B, H, W, Z]

        # 创建二值标签：0=未占用，1=占用
        # 假设原始标签中0表示未占用，>0表示占用
        binary_labels = (voxel_semantics > 0).float()  # (B, Dx, Dy, Dz)
        
        if self.use_mask:
            # 展平所有张量
            binary_labels = binary_labels.reshape(-1)            # (B*Dx*Dy*Dz,)
            occupancy_logits = occupancy_logits.reshape(-1)          # (B*Dx*Dy*Dz,)
            mask_camera = mask_camera.reshape(-1).float()        # (B*Dx*Dy*Dz,)
            
            # 计算正负样本权重（用于类别平衡）
            if self.class_balance:
                # 计算正样本（占用）和负样本（空闲）的数量
                num_positive = (binary_labels == 1).sum()
                num_negative = (binary_labels == 0).sum()
                
                # 避免除以零
                if num_positive == 0 or num_negative == 0:
                    pos_weight = torch.tensor(1.0, device=occupancy_logits.device)
                else:
                    # 正样本权重与负样本数量成正比
                    pos_weight = num_negative / num_positive
            else:
                pos_weight = torch.tensor(1.0, device=occupancy_logits.device)
            
            # 创建二值交叉熵损失函数
            bce_loss = torch.nn.BCEWithLogitsLoss(
                reduction='none', 
                pos_weight=pos_weight
            )
            
            # 计算每个体素的损失
            per_voxel_loss = bce_loss(occupancy_logits, binary_labels)
            
            # 应用相机掩码
            masked_loss = per_voxel_loss * mask_camera
            
            # 计算平均损失
            if mask_camera.sum() > 0:
                loss_value = masked_loss.sum() / mask_camera.sum()
            else:
                loss_value = masked_loss.sum() * 0  # 如果没有有效样本，损失为0    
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
            
        loss['loss_occ_binary'] = loss_value
        
        return loss


@HEADS.register_module()
class BEVOCCHead2D_V2(BaseModule):      # Use stronger loss setting
    def __init__(self,
                 in_dim=256,
                 out_dim=256,
                 Dz=16,
                 use_mask=True,
                 num_classes=18,
                 use_predicter=True,
                 class_balance=False,
                 loss_occ=None,
                 ):
        super(BEVOCCHead2D_V2, self).__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.Dz = Dz

        # voxel-level prediction
        self.occ_convs = nn.ModuleList()
        self.final_conv = ConvModule(
            in_dim,
            self.out_dim,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
            conv_cfg=dict(type='Conv2d')
        )
        self.use_predicter = use_predicter
        if use_predicter:
            self.predictor = nn.Sequential(
                nn.Linear(self.out_dim, self.out_dim * 2),
                nn.Softplus(),
                nn.Linear(self.out_dim * 2, num_classes * Dz),
            )

        self.use_mask = use_mask
        self.num_classes = num_classes

        self.class_balance = class_balance
        if self.class_balance:
            class_weights = torch.from_numpy(1 / np.log(nusc_class_frequencies[:num_classes] + 0.001))
            self.cls_weights = class_weights
        self.loss_occ = build_loss(loss_occ)

    def forward(self, img_feats):
        """
        Args:
            img_feats: (B, C, Dy=200, Dx=200)
            img_feats: [(B, C, 100, 100), (B, C, 50, 50), (B, C, 25, 25)]   if ms
        Returns:

        """
        # (B, C, Dy, Dx) --> (B, C, Dy, Dx) --> (B, Dx, Dy, C)
        occ_pred = self.final_conv(img_feats).permute(0, 3, 2, 1)
        bs, Dx, Dy = occ_pred.shape[:3]
        if self.use_predicter:
            # (B, Dx, Dy, C) --> (B, Dx, Dy, 2*C) --> (B, Dx, Dy, Dz*n_cls)
            occ_pred = self.predicter(occ_pred)
            occ_pred = occ_pred.view(bs, Dx, Dy, self.Dz, self.num_classes)

        return occ_pred

    def loss(self, occ_pred, voxel_semantics, mask_camera):
        """
        Args:
            occ_pred: (B, Dx, Dy, Dz, n_cls)
            voxel_semantics: (B, Dx, Dy, Dz)
            mask_camera: (B, Dx, Dy, Dz)
        Returns:

        """
        loss = dict()
        voxel_semantics = voxel_semantics.long()    # (B, Dx, Dy, Dz)
        preds = occ_pred.permute(0, 4, 1, 2, 3).contiguous()    # (B, n_cls, Dx, Dy, Dz)
        loss_occ = self.loss_occ(
            preds,
            voxel_semantics,
            weight=self.cls_weights.to(preds),
        ) * 100.0
        loss['loss_occ'] = loss_occ
        loss['loss_voxel_sem_scal'] = sem_scal_loss(preds, voxel_semantics)
        loss['loss_voxel_geo_scal'] = geo_scal_loss(preds, voxel_semantics, non_empty_idx=17)
        loss['loss_voxel_lovasz'] = lovasz_softmax(torch.softmax(preds, dim=1), voxel_semantics)

        return loss

    def get_occ(self, occ_pred, img_metas=None):
        """
        Args:
            occ_pred: (B, Dx, Dy, Dz, C)
            img_metas:

        Returns:
            List[(Dx, Dy, Dz), (Dx, Dy, Dz), ...]
        """
        occ_score = occ_pred.softmax(-1)    # (B, Dx, Dy, Dz, C)
        occ_res = occ_score.argmax(-1)      # (B, Dx, Dy, Dz)
        occ_res = occ_res.cpu().numpy().astype(np.uint8)     # (B, Dx, Dy, Dz)
        return list(occ_res)
