# Copyright (c) Phigent Robotics. All rights reserved.
import torch
import torch.nn.functional as F
import torch.nn as nn
from mmcv.runner import force_fp32

from mmdet3d.models import DETECTORS
from .bevdet import BEVDet
from mmdet3d.models import builder
import os
import scipy.io as sio
import numpy as np

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)
  
class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)
    def forward(self, x): return self.conv(self.pool(x))

class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        # after upsample, we concat skip → channels = in_ch + skip_ch; we’ll pass expected total to DoubleConv
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # pad if needed (should already match here)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)  
    
@DETECTORS.register_module()
class BEVDepth(BEVDet):
    def __init__(self, img_backbone, img_neck, img_view_transformer, img_view_transformer_grid_sample, img_bev_encoder_backbone, img_bev_encoder_neck,
                 pts_bbox_head=None, c2h=True, **kwargs):
        super(BEVDepth, self).__init__(img_backbone=img_backbone,
                                       img_neck=img_neck,
                                       img_view_transformer=img_view_transformer,
                                       img_bev_encoder_backbone=img_bev_encoder_backbone,
                                       img_bev_encoder_neck=img_bev_encoder_neck,
                                       pts_bbox_head=pts_bbox_head
                                       )
        if img_view_transformer_grid_sample is not None:
            self.img_view_transformer_grid_sample = builder.build_neck(img_view_transformer_grid_sample)
        else:
            self.img_view_transformer_grid_sample = None # Or some other default value
        self.c2h = c2h
        
        
        ########################### lss feat fuse
        self.lss_level = kwargs['lss_level']
        self.grid_config = kwargs['grid_config']
        self.z_bev = kwargs['z_bev']
        
        self.proj0 = nn.Conv2d(256, 256, 1, bias=False)
        self.proj1 = nn.Conv2d(512, 256, 1, bias=False)
        self.proj2 = nn.Conv2d(1024, 256, 1, bias=False)
        
        fused_in = 256 * 3
        # encoder
        self.enc1 = DoubleConv(fused_in, 256)
        self.down1 = Down(256, 512)
        
        # bottleneck
        self.bottleneck = DoubleConv(512, 512)
        
        # decoder
        self.up1 = Up(256 + 512, 256)
        self.out = nn.Conv2d(256, 256, 1)
        
        ###########################
        save_bin_dir = '/home/qiul1/Dual_Group_OCC-master/visualize_lss_feature/gaussian_loss_supervision'
        save_bevencoder_dir = '/home/qiul1/Dual_Group_OCC-master/visualize_bev_encoder_feature/gaussian_loss_supervision'
        os.makedirs(save_bin_dir, exist_ok=True)
        os.makedirs(save_bevencoder_dir, exist_ok=True)
        self.save_bin_dir = save_bin_dir
        self.save_bevencoder_dir = save_bevencoder_dir
        self.print_feat = False
        
        

    def image_encoder(self, img, stereo=False):
        """
        Args:
            img: (B, N, 3, H, W)
            stereo: bool
        Returns:
            x: (B, N, C, fH, fW)
            stereo_feat: (B*N, C_stereo, fH_stereo, fW_stereo) / None
        """
        imgs = img
        B, N, C, imH, imW = imgs.shape
        imgs = imgs.view(B * N, C, imH, imW)
        x = self.img_backbone(imgs)
        stereo_feat = None
        if stereo:
            stereo_feat = x[0]
            x = x[1:]
        if self.with_img_neck:
            x = self.img_neck(x)
            if type(x) in [list, tuple]:
                x = x[0]
        _, output_dim, ouput_H, output_W = x.shape
        x = x.view(B, N, output_dim, ouput_H, output_W)
        return x, stereo_feat

    @force_fp32()
    def bev_encoder(self, x):
        """
        Args:
            x: (B, C, Dy, Dx)
        Returns:
            x: (B, C', 2*Dy, 2*Dx)
        """
        x = self.img_bev_encoder_backbone(x)
        x = self.img_bev_encoder_neck(x)
        if type(x) in [list, tuple]:
            x = x[0]
        return x
        
    def prepare_inputs(self, inputs):
        # split the inputs into each frame
        # assert len(inputs) == 8
        B, N, C, H, W = inputs[0].shape
        imgs, sensor2egos, ego2globals, intrins, post_rots, post_trans, bda, imgs_ori = \
            inputs

        sensor2egos = sensor2egos.view(B, N, 4, 4)
        ego2globals = ego2globals.view(B, N, 4, 4)

        # calculate the transformation from adj sensor to key ego
        keyego2global = ego2globals[:, 0,  ...].unsqueeze(1)    # (B, 1, 4, 4)
        global2keyego = torch.inverse(keyego2global.double())   # (B, 1, 4, 4)
        sensor2keyegos = \
            global2keyego @ ego2globals.double() @ sensor2egos.double()     # (B, N_views, 4, 4)
        sensor2keyegos = sensor2keyegos.float()

        return [imgs, sensor2keyegos, ego2globals, intrins,
                post_rots, post_trans, bda, imgs_ori]

    def Multiscale_lss_fuse(self, mlvl_feat):
        x0, x1, x2 = mlvl_feat
        
     # 1) match spatial size to x0 and project channels to 256
        target_hw = x0.shape[-2:]
        x0p = self.proj0(x0)  # already 200x200
        x1p = self.proj1(F.interpolate(x1, size=target_hw, mode='bilinear', align_corners=False))
        x2p = self.proj2(F.interpolate(x2, size=target_hw, mode='bilinear', align_corners=False))

        fused = torch.cat([x0p, x1p, x2p], dim=1)  # (B, 768, 200, 200)

        # 2) shallow U-Net
        e1 = self.enc1(fused)        # (B,256,200,200)
        d1 = self.down1(e1)          # (B,512,100,100)
        b  = self.bottleneck(d1)     # (B,512,100,100)
        u1 = self.up1(b, e1)         # (B,256,200,200)

        # 3) output
        out = self.out(u1)           # (B,256,200,200)
        
        return out
        
    
    def extract_img_feat(self, img_inputs, img_metas, sigma, **kwargs):
        """ Extract features of images.
        img_inputs:
            imgs:  (B, N_views, 3, H, W)
            sensor2egos: (B, N_views, 4, 4)
            ego2globals: (B, N_views, 4, 4)
            intrins:     (B, N_views, 3, 3)
            post_rots:   (B, N_views, 3, 3)
            post_trans:  (B, N_views, 3)
            bda_rot:  (B, 3, 3)
        Returns:
            x: [(B, C', H', W'), ]
            depth: (B*N, D, fH, fW)
        """
        imgs, sensor2keyegos, ego2globals, intrins, post_rots, post_trans, bda, imgs_ori = self.prepare_inputs(img_inputs)
        x, _ = self.image_encoder(imgs)    # x: (B, N, C, fH, fW)
        mlp_input = self.img_view_transformer.get_mlp_input(
            sensor2keyegos, ego2globals, intrins, post_rots, post_trans, bda)  # (B, N_views, 27)
        
        bev_depth_feature = []
        gt_bev_depth_feature = []
        # if self.training:
        #     crop_mask_info = kwargs['crop_mask']
        #     gt_depth = kwargs['gt_depth'] 

        #     # get_mapping_dict basically generates the correspondance between each grid in BEV space to the uv on the image
        #     mapping_dict = self.img_view_transformer_grid_sample.get_mapping_dict(img_inputs, crop_mask_info)
        
        #     if self.img_view_transformer_grid_sample is not None:
        #         bev_depth_feature, gt_bev_depth_feature = self.img_view_transformer_grid_sample([x, sensor2keyegos, ego2globals, intrins, post_rots,
        #                                         post_trans, bda, imgs_ori, mapping_dict, mlp_input, gt_depth], img_metas)


        gt_depth = []
        filename = []
        if not self.training:
            filename = kwargs['filename'][0][0]['img_paths']
        # if not self.training:
        #     gt_depth = kwargs['gt_depth']
        x, depth, x_ = self.img_view_transformer([x, sensor2keyegos, ego2globals, intrins, post_rots,
                                            post_trans, bda, mlp_input, gt_depth, filename])
        # x: (B, C, Dy, Dx)
        # depth: (B*N, D, fH, fW)

        # if not self.training and self.print_feat:
        #     save_filename = os.path.basename(filename)
        #     # 去掉扩展名
        #     stem, _ = os.path.splitext(save_filename)
        #     parts = stem.split("__")
        #     result = "__".join(parts[-2:])
            
        #     lss_feat = x[0].detach().cpu().numpy()
        #     save_path = os.path.join(self.save_bin_dir, f"{result}.mat")
        #     sio.savemat(save_path, {"lss_feat": lss_feat})  # key = "depth"
        #     print(f"Saved {save_path}, shape={lss_feat.shape}")
                
        # Add U-net here
        x = self.Multiscale_lss_fuse(x)
        if self.c2h:
            x = self.bev_encoder(x)
        else:
            x = self.bev_encoder(x_)
            
        if not self.training and self.print_feat:
            save_filename = os.path.basename(filename)
            # 去掉扩展名
            stem, _ = os.path.splitext(save_filename)
            parts = stem.split("__")
            result = "__".join(parts[-2:])
            
            bevencoder_feat = x[0].detach().cpu().numpy()
            save_path = os.path.join(self.save_bevencoder_dir, f"{result}.mat")
            sio.savemat(save_path, {"lss_feat": bevencoder_feat})  # key = "depth"
            print(f"Saved {save_path}, shape={bevencoder_feat.shape}")
            
        return [x], depth, [x_], [bev_depth_feature, gt_bev_depth_feature]

    def extract_feat(self, points, img_inputs, img_metas, sigma=None, **kwargs):
        """Extract features from images and points."""
        """
        points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
        img_inputs:
                imgs:  (B, N_views, 3, H, W)        
                sensor2egos: (B, N_views, 4, 4)
                ego2globals: (B, N_views, 4, 4)
                intrins:     (B, N_views, 3, 3)
                post_rots:   (B, N_views, 3, 3)
                post_trans:  (B, N_views, 3)
                bda_rot:  (B, 3, 3)
        """
        img_feats, depth, lss_feats, bev_depth_feature = self.extract_img_feat(img_inputs, img_metas, sigma, **kwargs)
        pts_feats = None
        return img_feats, pts_feats, depth, lss_feats, bev_depth_feature

    def forward_train(self,
                      points=None,
                      img_inputs=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      img_metas=None,
                      gt_bboxes=None,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      **kwargs):
        """Forward training function.

        Args:
            points (list[torch.Tensor], optional): Points of each sample.
                Defaults to None.
            img_inputs:
                imgs:  (B, N_views, 3, H, W)        # N_views = 6 * (N_history + 1)
                sensor2egos: (B, N_views, 4, 4)
                ego2globals: (B, N_views, 4, 4)
                intrins:     (B, N_views, 3, 3)
                post_rots:   (B, N_views, 3, 3)
                post_trans:  (B, N_views, 3)
                bda_rot:  (B, 3, 3)
            gt_bboxes_3d (list[:obj:`BaseInstance3DBoxes`], optional):
                Ground truth 3D boxes. Defaults to None.
            gt_labels_3d (list[torch.Tensor], optional): Ground truth labels
                of 3D boxes. Defaults to None.
            img_metas (list[dict], optional): Meta information of each sample.
                Defaults to None.
            gt_bboxes (list[torch.Tensor], optional): Ground truth 2D boxes in
                images. Defaults to None.
            gt_labels (list[torch.Tensor], optional): Ground truth labels
                of 2D boxes in images. Defaults to None.
            gt_bboxes_ignore (list[torch.Tensor], optional): Ground truth
                2D boxes in images to be ignored. Defaults to None.

        Returns:
            dict: Losses of different branches.
        """
        img_feats, pts_feats, depth = self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)
        gt_depth = kwargs['gt_depth']   # (B, N_views, img_H, img_W)
        loss_depth = self.img_view_transformer.get_depth_loss(gt_depth, depth)
        losses = dict(loss_depth=loss_depth)
        losses_pts = self.forward_pts_train(img_feats, gt_bboxes_3d,
                                            gt_labels_3d, img_metas,
                                            gt_bboxes_ignore)
        losses.update(losses_pts)
        return losses

    def forward_test(self,
                     points=None,
                     img_inputs=None,
                     img_metas=None,
                     **kwargs):
        """
        Args:
            points (list[torch.Tensor]): the outer list indicates test-time
                augmentations and inner torch.Tensor should have a shape NxC,
                which contains all points in the batch.
            img_metas (list[list[dict]]): the outer list indicates test-time
                augs (multiscale, flip, etc.) and the inner list indicates
                images in a batch
            img (list[torch.Tensor], optional): the outer
                list indicates test-time augmentations and inner
                torch.Tensor should have a shape NxCxHxW, which contains
                all images in the batch. Defaults to None.
        """
        for var, name in [(img_inputs, 'img_inputs'),
                          (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError('{} must be a list, but got {}'.format(
                    name, type(var)))

        num_augs = len(img_inputs)
        if num_augs != len(img_metas):
            raise ValueError(
                'num of augmentations ({}) != num of image meta ({})'.format(
                    len(img_inputs), len(img_metas)))

        if not isinstance(img_inputs[0][0], list):
            img_inputs = [img_inputs] if img_inputs is None else img_inputs
            points = [points] if points is None else points
            return self.simple_test(points[0], img_metas[0], img_inputs[0],
                                    **kwargs)
        else:
            return self.aug_test(None, img_metas[0], img_inputs[0], **kwargs)

    def aug_test(self, points, img_metas, img=None, rescale=False):
        """Test function without augmentaiton."""
        assert False

    def simple_test(self,
                    points,
                    img_metas,
                    img_inputs=None,
                    rescale=False,
                    **kwargs):
        """Test function without augmentaiton.
        Returns:
            bbox_list: List[dict0, dict1, ...]   len = bs
            dict: {
                'pts_bbox':  dict: {
                              'boxes_3d': (N, 9)
                              'scores_3d': (N, )
                              'labels_3d': (N, )
                             }
            }
        """
        img_feats, _, _ = self.extract_feat(
            points, img_inputs=img_inputs, img_metas=img_metas, **kwargs)
        bbox_list = [dict() for _ in range(len(img_metas))]
        bbox_pts = self.simple_test_pts(img_feats, img_metas, rescale=rescale)
        # bbox_pts: List[dict0, dict1, ...],  len = batch_size
        # dict: {
        #   'boxes_3d': (N, 9)
        #   'scores_3d': (N, )
        #   'labels_3d': (N, )
        # }
        for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
            result_dict['pts_bbox'] = pts_bbox
        return bbox_list

    def forward_dummy(self,
                      points=None,
                      img_metas=None,
                      img_inputs=None,
                      **kwargs):
        img_feats, _, _ = self.extract_feat(
            points, img=img_inputs, img_metas=img_metas, **kwargs)
        assert self.with_pts_bbox
        outs = self.pts_bbox_head(img_feats)
        return outs
