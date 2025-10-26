# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from mmcv.runner import BaseModule, force_fp32
from mmdet3d.models.builder import NECKS
from ...ops import bev_pool_v2
from ..model_utils import DepthNet
from torch.cuda.amp.autocast_mode import autocast
import torch.nn.functional as F
import math
import os
import numpy as np
import scipy.io as sio


@NECKS.register_module(force=True)
class LSSViewTransformer(BaseModule):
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
        downsample=16,
        in_channels=512,
        out_channels=64,
        accelerate=False,
        sid=False,
        collapse_z=True,
    ):
        super(LSSViewTransformer, self).__init__()
        self.grid_config = grid_config
        self.downsample = downsample
        self.grid_size = []
        self.create_grid_infos(**grid_config)
        self.sid = sid
        self.frustum = self.create_frustum(grid_config['depth'],
                                           input_size, downsample)      # (D, fH, fW, 3)  3:(u, v, d)
        self.out_channels = out_channels
        self.in_channels = in_channels
        self.depth_net = nn.Conv2d(
            in_channels, self.D + self.out_channels, kernel_size=1, padding=0)
        self.accelerate = accelerate
        self.initial_flag = True
        self.collapse_z = collapse_z
        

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
        # level_lss = int((len(self.grid_config) - 2) / 3)
        # self.grid_lower_bound = torch.Tensor([self.dict_to_infos(self.grid_config, 0, 1)[0], 
        #                                              self.dict_to_infos(self.grid_config, 1, 1)[0], 
        #                                              self.dict_to_infos(self.grid_config, 2, 1)[0]])  # (min_x, min_y, min_z)
        # self.grid_interval = torch.Tensor([self.dict_to_infos(self.grid_config, 0, 1)[2], 
        #                                           self.dict_to_infos(self.grid_config, 1, 1)[2], 
        #                                           self.dict_to_infos(self.grid_config, 2, 1)[2]])      # (dx, dy, dz)
        # for i in range(level_lss):          
        #     self.grid_size.append(torch.Tensor([(self.dict_to_infos(self.grid_config, 3*i, 1)[1] - self.dict_to_infos(self.grid_config, 3*i, 1)[0]) / self.dict_to_infos(self.grid_config, 3*i, 1)[2],
        #                                       (self.dict_to_infos(self.grid_config, 3*i+1, 1)[1] - self.dict_to_infos(self.grid_config, 3*i+1, 1)[0]) / self.dict_to_infos(self.grid_config, 3*i+1, 1)[2],
        #                                       (self.dict_to_infos(self.grid_config, 3*i+2, 1)[1] - self.dict_to_infos(self.grid_config, 3*i+2, 1)[0]) / self.dict_to_infos(self.grid_config, 3*i+2, 1)[2]]))                   # (Dx, Dy, Dz)
        self.grid_lower_bound = torch.Tensor([cfg[0] for cfg in [x, y, z]])     # (min_x, min_y, min_z)
        self.grid_interval = torch.Tensor([cfg[2] for cfg in [x, y, z]])        # (dx, dy, dz)
        self.grid_size = torch.Tensor([(cfg[1] - cfg[0]) / cfg[2]
                                       for cfg in [x, y, z]])                   # (Dx, Dy, Dz)


    def dict_to_infos(self, dict_name, row, column):
        return list(dict_name.items())[row][column]
    
    # def create_grid_infos(self, x, y, z, **kwargs):
    #     """Generate the grid information including the lower bound, interval,
    #     and size.

    #     Args:
    #         x (tuple(float)): Config of grid alone x axis in format of
    #             (lower_bound, upper_bound, interval).
    #         y (tuple(float)): Config of grid alone y axis in format of
    #             (lower_bound, upper_bound, interval).
    #         z (tuple(float)): Config of grid alone z axis in format of
    #             (lower_bound, upper_bound, interval).
    #         **kwargs: Container for other potential parameters
    #     """
    #     self.grid_lower_bound = torch.Tensor([cfg[0] for cfg in [x, y, z]])     # (min_x, min_y, min_z)
    #     self.grid_interval = torch.Tensor([cfg[2] for cfg in [x, y, z]])        # (dx, dy, dz)
    #     self.grid_size = torch.Tensor([(cfg[1] - cfg[0]) / cfg[2]
    #                                    for cfg in [x, y, z]])                   # (Dx, Dy, Dz)
        
    def create_frustum(self, depth_cfg, input_size, downsample):
        """Generate the frustum template for each image.

        Args:
            depth_cfg (tuple(float)): Config of grid alone depth axis in format
                of (lower_bound, upper_bound, interval).
            input_size (tuple(int)): Size of input images in format of (height,
                width).
            downsample (int): Down sample scale factor from the input size to
                the feature size.
        Returns:
            frustum: (D, fH, fW, 3)  3:(u, v, d)
        """
        H_in, W_in = input_size
        H_feat, W_feat = H_in // downsample, W_in // downsample
        d = torch.arange(*depth_cfg, dtype=torch.float)\
            .view(-1, 1, 1).expand(-1, H_feat, W_feat)      # (D, fH, fW)
        self.D = d.shape[0]
        if self.sid:
            d_sid = torch.arange(self.D).float()
            depth_cfg_t = torch.tensor(depth_cfg).float()
            d_sid = torch.exp(torch.log(depth_cfg_t[0]) + d_sid / (self.D-1) *
                              torch.log((depth_cfg_t[1]-1) / depth_cfg_t[0]))
            d = d_sid.view(-1, 1, 1).expand(-1, H_feat, W_feat)

        x = torch.linspace(0, W_in - 1, W_feat,  dtype=torch.float)\
            .view(1, 1, W_feat).expand(self.D, H_feat, W_feat)      # (D, fH, fW)
        y = torch.linspace(0, H_in - 1, H_feat,  dtype=torch.float)\
            .view(1, H_feat, 1).expand(self.D, H_feat, W_feat)      # (D, fH, fW)

        return torch.stack((x, y, d), -1)    # (D, fH, fW, 3)  3:(u, v, d)

    def get_lidar_coor(self, sensor2ego, ego2global, cam2imgs, post_rots, post_trans,
                       bda):
        """Calculate the locations of the frustum points in the lidar
        coordinate system.

        Args:
            rots (torch.Tensor): Rotation from camera coordinate system to
                lidar coordinate system in shape (B, N_cams, 3, 3).
            trans (torch.Tensor): Translation from camera coordinate system to
                lidar coordinate system in shape (B, N_cams, 3).
            cam2imgs (torch.Tensor): Camera intrinsic matrixes in shape
                (B, N_cams, 3, 3).
            post_rots (torch.Tensor): Rotation in camera coordinate system in
                shape (B, N_cams, 3, 3). It is derived from the image view
                augmentation.
            post_trans (torch.Tensor): Translation in camera coordinate system
                derived from image view augmentation in shape (B, N_cams, 3).

        Returns:
            torch.tensor: Point coordinates in shape
                (B, N_cams, D, ownsample, 3)
        """
        B, N, _, _ = sensor2ego.shape

        # post-transformation
        # B x N x D x H x W x 3
        points = self.frustum.to(sensor2ego) - post_trans.view(B, N, 1, 1, 1, 3)
        points = torch.inverse(post_rots).view(B, N, 1, 1, 1, 3, 3)\
            .matmul(points.unsqueeze(-1))

        # cam_to_ego
        points = torch.cat(
            (points[..., :2, :] * points[..., 2:3, :], points[..., 2:3, :]), 5)
        combine = sensor2ego[:,:,:3,:3].matmul(torch.inverse(cam2imgs))
        points = combine.view(B, N, 1, 1, 1, 3, 3).matmul(points).squeeze(-1)
        points += sensor2ego[:,:,:3, 3].view(B, N, 1, 1, 1, 3)
        points = bda.view(B, 1, 1, 1, 1, 3,
                          3).matmul(points.unsqueeze(-1)).squeeze(-1)
        return points

    def get_ego_coor(self, sensor2ego, ego2global, cam2imgs, post_rots, post_trans,
                     bda):
        """Calculate the locations of the frustum points in the lidar
        coordinate system.

        Args:
            sensor2ego (torch.Tensor): Transformation from camera coordinate system to
                ego coordinate system in shape (B, N_cams, 4, 4).
            ego2global (torch.Tensor): Translation from ego coordinate system to
                global coordinate system in shape (B, N_cams, 4, 4).
            cam2imgs (torch.Tensor): Camera intrinsic matrixes in shape
                (B, N_cams, 3, 3).
            post_rots (torch.Tensor): Rotation in camera coordinate system in
                shape (B, N_cams, 3, 3). It is derived from the image view
                augmentation.
            post_trans (torch.Tensor): Translation in camera coordinate system
                derived from image view augmentation in shape (B, N_cams, 3).
            bda (torch.Tensor): Transformation in bev. (B, 3, 3)

        Returns:
            torch.tensor: Point coordinates in shape (B, N, D, fH, fW, 3)
        """
        B, N, _, _ = sensor2ego.shape

        # post-transformation
        # (D, fH, fW, 3) - (B, N, 1, 1, 1, 3) --> (B, N, D, fH, fW, 3)
        points = self.frustum.to(sensor2ego) - post_trans.view(B, N, 1, 1, 1, 3)  # post_trans：2D数据增强的T
        # (B, N, 1, 1, 1, 3, 3) @ (B, N, D, fH, fW, 3, 1)  --> (B, N, D, fH, fW, 3, 1)
        points = torch.inverse(post_rots).view(B, N, 1, 1, 1, 3, 3).matmul(points.unsqueeze(-1))  # post_rots:2D数据增强的R

        # cam_to_ego
        # (B, N_, D, fH, fW, 3, 1)  3: (du, dv, d)
        points = torch.cat(
            (points[..., :2, :] * points[..., 2:3, :], points[..., 2:3, :]), 5)
        # R_{c->e} @ K^-1
        combine = sensor2ego[:, :, :3, :3].matmul(torch.inverse(cam2imgs))  # sensor2ego是外参。cam2image是内参
        # (B, N, 1, 1, 1, 3, 3) @ (B, N, D, fH, fW, 3, 1)  --> (B, N, D, fH, fW, 3, 1)
        # --> (B, N, D, fH, fW, 3)
        points = combine.view(B, N, 1, 1, 1, 3, 3).matmul(points).squeeze(-1)
        # (B, N, D, fH, fW, 3) + (B, N, 1, 1, 1, 3) --> (B, N, D, fH, fW, 3)
        points += sensor2ego[:, :, :3, 3].view(B, N, 1, 1, 1, 3)

        # (B, 1, 1, 1, 3, 3) @ (B, N, D, fH, fW, 3, 1) --> (B, N, D, fH, fW, 3, 1)
        # --> (B, N, D, fH, fW, 3)
        points = bda.view(B, 1, 1, 1, 1, 3,
                          3).matmul(points.unsqueeze(-1)).squeeze(-1)  # bda是bev空间的3D数据增强
        return points

    def init_acceleration_v2(self, coor):
        """Pre-compute the necessary information in acceleration including the
        index of points in the final feature.

        Args:
            coor (torch.tensor): Coordinate of points in lidar space in shape
                (B, N, D, H, W, 3).
            x (torch.tensor): Feature of points in shape
                (B, N_cams, D, H, W, C).
        """

        ranks_bev, ranks_depth, ranks_feat, \
            interval_starts, interval_lengths = \
            self.voxel_pooling_prepare_v2(coor)
        # ranks_bev: (N_points, ),
        # ranks_depth: (N_points, ),
        # ranks_feat: (N_points, ),
        # interval_starts: (N_pillar, )
        # interval_lengths: (N_pillar, )

        self.ranks_bev = ranks_bev.int().contiguous()
        self.ranks_feat = ranks_feat.int().contiguous()
        self.ranks_depth = ranks_depth.int().contiguous()
        self.interval_starts = interval_starts.int().contiguous()
        self.interval_lengths = interval_lengths.int().contiguous()

    def voxel_pooling_v2(self, coor, depth, feat):
        """
        Args:
            coor: (B, N, D, fH, fW, 3)
            depth: (B, N, D, fH, fW)
            feat: (B, N, C, fH, fW)
        Returns:
            bev_feat: (B, C*Dz(=1), Dy, Dx)
        """
        bev_feat = []
        bev_feat_c2h = []
        feat = feat.permute(0, 1, 3, 4, 2)      # (B, N, fH, fW, C)
        ranks_bev, ranks_depth, ranks_feat, \
            interval_starts, interval_lengths = \
            self.voxel_pooling_prepare_v2(coor)
        # ranks_bev: (N_points, ),
        # ranks_depth: (N_points, ),
        # ranks_feat: (N_points, ),
        # interval_starts: (N_pillar, )
        # interval_lengths: (N_pillar, )
        if ranks_feat is None:
            print('warning ---> no points within the predefined '
                  'bev receptive field')
            dummy = torch.zeros(size=[
                feat.shape[0], feat.shape[2],
                int(self.grid_size[2]),
                int(self.grid_size[1]),
                int(self.grid_size[0])
            ]).to(feat)     # (B, C, Dz, Dy, Dx)
            dummy = torch.cat(dummy.unbind(dim=2), 1)   # (B, C*Dz, Dy, Dx)
            return dummy
        
        bev_feat_shape = (depth.shape[0], int(self.grid_size[2]),
                        int(self.grid_size[1]), int(self.grid_size[0]),
                        feat.shape[-1])       # (B, Dz, Dy, Dx, C)

        bev_feat_tmp = bev_pool_v2(depth, feat, ranks_depth, ranks_feat, ranks_bev,
                            bev_feat_shape, interval_starts,
                            interval_lengths)   # (B, C, Dz, Dy, Dx)
        bev_feat.append(bev_feat_tmp)
        # collapse Z
        # if self.collapse_z:
        bev_feat_c2h_tmp = torch.cat(bev_feat_tmp.unbind(dim=2), 1)     # (B, C*Dz, Dy, Dx)
        bev_feat_c2h.append(bev_feat_c2h_tmp)
            
        return bev_feat_c2h, bev_feat

    def voxel_pooling_prepare_v2(self, coor):
        """Data preparation for voxel pooling.
        Args:
            coor (torch.tensor): Coordinate of points in the lidar space in
                shape (B, N, D, H, W, 3).
        Returns:
            tuple[torch.tensor]:
                ranks_bev: Rank of the voxel that a point is belong to in shape (N_points, ),
                    rank介于(0, B*Dx*Dy*Dz-1).
                ranks_depth: Reserved index of points in the depth space in shape (N_Points),
                    rank介于(0, B*N*D*fH*fW-1).
                ranks_feat: Reserved index of points in the feature space in shape (N_Points),
                    rank介于(0, B*N*fH*fW-1).
                interval_starts: (N_pillar, )
                interval_lengths: (N_pillar, )
        """
        B, N, D, H, W, _ = coor.shape
        num_points = B * N * D * H * W
        # record the index of selected points for acceleration purpose
        ranks_depth = torch.range(
            0, num_points - 1, dtype=torch.int, device=coor.device)    # (B*N*D*H*W, ), [0, 1, ..., B*N*D*fH*fW-1]
        ranks_feat = torch.range(
            0, num_points // D - 1, dtype=torch.int, device=coor.device)   # [0, 1, ...,B*N*fH*fW-1]
        ranks_feat = ranks_feat.reshape(B, N, 1, H, W)
        ranks_feat = ranks_feat.expand(B, N, D, H, W).flatten()     # (B*N*D*fH*fW, )

        # convert coordinate into the voxel space
        # ((B, N, D, fH, fW, 3) - (3, )) / (3, ) --> (B, N, D, fH, fW, 3)   3:(x, y, z)  grid coords.
        coor = ((coor - self.grid_lower_bound.to(coor)) /
                self.grid_interval.to(coor))
        coor = coor.long().view(num_points, 3)      # (B, N, D, fH, fW, 3) --> (B*N*D*fH*fW, 3)
        # (B, N*D*fH*fW) --> (B*N*D*fH*fW, 1)
        batch_idx = torch.range(0, B - 1).reshape(B, 1). \
            expand(B, num_points // B).reshape(num_points, 1).to(coor)
        coor = torch.cat((coor, batch_idx), 1)      # (B*N*D*fH*fW, 4)   4: (x, y, z, batch_id)

        # filter out points that are outside box
        kept = (coor[:, 0] >= 0) & (coor[:, 0] < self.grid_size[0]) & \
               (coor[:, 1] >= 0) & (coor[:, 1] < self.grid_size[1]) & \
               (coor[:, 2] >= 0) & (coor[:, 2] < self.grid_size[2])
        if len(kept) == 0:
            return None, None, None, None, None

        # (N_points, 4), (N_points, ), (N_points, )
        coor, ranks_depth, ranks_feat = \
            coor[kept], ranks_depth[kept], ranks_feat[kept]

        # get tensors from the same voxel next to each other
        ranks_bev = coor[:, 3] * (
            self.grid_size[2] * self.grid_size[1] * self.grid_size[0])
        ranks_bev += coor[:, 2] * (self.grid_size[1] * self.grid_size[0])
        ranks_bev += coor[:, 1] * self.grid_size[0] + coor[:, 0]
        order = ranks_bev.argsort()
        # (N_points, ), (N_points, ), (N_points, )
        ranks_bev, ranks_depth, ranks_feat = \
            ranks_bev[order], ranks_depth[order], ranks_feat[order]

        kept = torch.ones(
            ranks_bev.shape[0], device=ranks_bev.device, dtype=torch.bool)
        kept[1:] = ranks_bev[1:] != ranks_bev[:-1]
        interval_starts = torch.where(kept)[0].int()
        if len(interval_starts) == 0:
            return None, None, None, None, None
        interval_lengths = torch.zeros_like(interval_starts)
        interval_lengths[:-1] = interval_starts[1:] - interval_starts[:-1]
        interval_lengths[-1] = ranks_bev.shape[0] - interval_starts[-1]
        return ranks_bev.int().contiguous(), ranks_depth.int().contiguous(
        ), ranks_feat.int().contiguous(), interval_starts.int().contiguous(
        ), interval_lengths.int().contiguous()

    def pre_compute(self, input):
        if self.initial_flag:
            coor = self.get_ego_coor(*input[1:7])       # (B, N, D, fH, fW, 3)
            self.init_acceleration_v2(coor)
            self.initial_flag = False

    def view_transform_core(self, input, depth, tran_feat):
        """
        Args:
            input (list(torch.tensor)):
                imgs:  (B, N, 3, H, W)        # N_views = 6 * (N_history + 1)
                sensor2egos: (B, N, 4, 4)
                ego2globals: (B, N, 4, 4)
                intrins:     (B, N, 3, 3)
                post_rots:   (B, N, 3, 3)
                post_trans:  (B, N, 3)
                bda_rot:  (B, 3, 3)
            depth:  (B*N, D, fH, fW)
            tran_feat: (B*N, C, fH, fW)
        Returns:
            bev_feat: (B, C*Dz(=1), Dy, Dx)
            depth: (B*N, D, fH, fW)
        """
        B, N, C, H, W = input[0].shape

        # Lift-Splat
        if self.accelerate:
            feat = tran_feat.view(B, N, self.out_channels, H, W)      # (B, N, C, fH, fW)
            feat = feat.permute(0, 1, 3, 4, 2)      # (B, N, fH, fW, C)
            depth = depth.view(B, N, self.D, H, W)      # (B, N, D, fH, fW)
            bev_feat_shape = (depth.shape[0], int(self.grid_size[2]),
                              int(self.grid_size[1]), int(self.grid_size[0]),
                              feat.shape[-1])   # (B, Dz, Dy, Dx, C)
            bev_feat = bev_pool_v2(depth, feat, self.ranks_depth,
                                   self.ranks_feat, self.ranks_bev,
                                   bev_feat_shape, self.interval_starts,
                                   self.interval_lengths)   # (B, C, Dz, Dy, Dx)

            bev_feat = bev_feat.squeeze(2)      # (B, C, Dy, Dx)
        else:
            coor = self.get_ego_coor(*input[1:7])   # (B, N, D, fH, fW, 3)
            bev_feat_c2h, bev_feat = self.voxel_pooling_v2(
                coor, depth.view(B, N, self.D, H, W),
                tran_feat.view(B, N, self.out_channels, H, W))      # (B, C*Dz(=1), Dy, Dx)
        return bev_feat_c2h, depth, bev_feat

    def view_transform(self, input, depth, tran_feat):
        """
        Args:
            input (list(torch.tensor)):
                imgs:  (B, N, C, H, W)        # N_views = 6 * (N_history + 1)
                sensor2egos: (B, N, 4, 4)
                ego2globals: (B, N, 4, 4)
                intrins:     (B, N, 3, 3)
                post_rots:   (B, N, 3, 3)
                post_trans:  (B, N, 3)
                bda_rot:  (B, 3, 3)
            depth:  (B*N, D, fH, fW)
            tran_feat: (B*N, C, fH, fW)
        Returns:
            bev_feat: (B, C, Dy, Dx)
            depth: (B*N, D, fH, fW)
        """
        if self.accelerate:
            self.pre_compute(input)
        return self.view_transform_core(input, depth, tran_feat)

    def forward(self, input):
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
        x = input[0]    # (B, N, C_in, fH, fW)
        B, N, C, H, W = x.shape
        x = x.view(B * N, C, H, W)      # (B*N, C_in, fH, fW)

        # (B*N, C_in, fH, fW) --> (B*N, D+C, fH, fW)
        x = self.depth_net(x)
        depth_digit = x[:, :self.D, ...]    # (B*N, D, fH, fW)
        tran_feat = x[:, self.D:self.D + self.out_channels, ...]    # (B*N, C, fH, fW)
        depth = depth_digit.softmax(dim=1)
        return self.view_transform(input, depth, tran_feat)

    def get_mlp_input(self, rot, tran, intrin, post_rot, post_tran, bda):
        return None


@NECKS.register_module()
class LSSViewTransformerBEVDepth(LSSViewTransformer):
    def __init__(self, loss_depth_weight=3.0, depthnet_cfg=dict(), **kwargs):
        super(LSSViewTransformerBEVDepth, self).__init__(**kwargs)
        self.loss_depth_weight = loss_depth_weight
        self.depth_net = DepthNet(
            in_channels=self.in_channels,
            mid_channels=self.in_channels,
            context_channels=self.out_channels,
            depth_channels=self.D,
            **depthnet_cfg)

        self.match_conv = nn.Conv1d(
                in_channels=88,
                out_channels=256,
                kernel_size=1
            )
        
        self.idx = 0
        
        # save_bin_dir = '/home/qiul1/Dual_Group_OCC-master/visualize_depth/gaussian_loss_sigma200_depth_ckpt'
        # os.makedirs(save_bin_dir, exist_ok=True)
        # self.save_bin_dir = save_bin_dir

    def get_mlp_input(self, sensor2ego, ego2global, intrin, post_rot, post_tran, bda):
        """
        Args:
            sensor2ego: (B, N_views=6, 4, 4)
            ego2global: (B, N_views=6, 4, 4)
            intrin: (B, N_views, 3, 3)
            post_rot: (B, N_views, 3, 3)
            post_tran: (B, N_views, 3)
            bda: (B, 3, 3)
        Returns:
            mlp_input: (B, N_views, 27)
        """
        B, N, _, _ = sensor2ego.shape
        bda = bda.view(B, 1, 3, 3).repeat(1, N, 1, 1)   # (B, 3, 3) --> (B, N, 3, 3)
        mlp_input = torch.stack([
            intrin[:, :, 0, 0],     # fx
            intrin[:, :, 1, 1],     # fy
            intrin[:, :, 0, 2],     # cx
            intrin[:, :, 1, 2],     # cy
            post_rot[:, :, 0, 0],
            post_rot[:, :, 0, 1],
            post_tran[:, :, 0],
            post_rot[:, :, 1, 0],
            post_rot[:, :, 1, 1],
            post_tran[:, :, 1],
            bda[:, :, 0, 0],
            bda[:, :, 0, 1],
            bda[:, :, 1, 0],
            bda[:, :, 1, 1],
            bda[:, :, 2, 2]
        ], dim=-1)      # (B, N_views, 15)
        sensor2ego = sensor2ego[:, :, :3, :].reshape(B, N, -1)
        mlp_input = torch.cat([mlp_input, sensor2ego], dim=-1)      # (B, N_views, 27)
        return mlp_input

    def forward(self, input, stereo_metas=None):
        """
        Args:
            input (list(torch.tensor)):
                imgs:  (B, N_views, 3, H, W)        # N_views = 6 * (N_history + 1)
                sensor2egos: (B, N_views, 4, 4)
                ego2globals: (B, N_views, 4, 4)
                intrins:     (B, N_views, 3, 3)
                post_rots:   (B, N_views, 3, 3)
                post_trans:  (B, N_views, 3)
                bda_rot:  (B, 3, 3)
                mlp_input: (B, N_views, 27)
            stereo_metas:  None or dict{
                k2s_sensor: (B, N_views, 4, 4)
                intrins: (B, N_views, 3, 3)
                post_rots: (B, N_views, 3, 3)
                post_trans: (B, N_views, 3)
                frustum: (D, fH_stereo, fW_stereo, 3)  3:(u, v, d)
                cv_downsample: 4,
                downsample: self.img_view_transformer.downsample=16,
                grid_config: self.img_view_transformer.grid_config,
                cv_feat_list: [feat_prev_iv, stereo_feat]
            }
        Returns:
            bev_feat: (B, C, Dy, Dx)
            depth: (B*N, D, fH, fW)
        """
        (x, rots, trans, intrins, post_rots, post_trans, bda,
         mlp_input) = input[:8]

        B, N, C, H, W = x.shape
        x = x.view(B * N, C, H, W)      # (B*N_views, C, fH, fW)
        
        x = self.depth_net(x, mlp_input, stereo_metas)      # (B*N_views, D+C_context, fH, fW)
        depth_digit = x[:, :self.D, ...]    # (B*N_views, D, fH, fW)
        tran_feat = x[:, self.D:self.D + self.out_channels, ...]    # (B*N_views, C_context, fH, fW)
        
        depth = depth_digit.softmax(dim=1)  # (B*N_views, D, fH, fW)
        
        # if not self.training:
        #     self.idx += 1
            
        #     print(filename)
        #     save_filename = os.path.basename(filename)
        #     # 去掉扩展名
        #     stem, _ = os.path.splitext(save_filename)
        #     parts = stem.split("__")
        #     result = "__".join(parts[-2:])
        #     cam_id = 1
        #     depth_cam_0 = depth[cam_id].detach().cpu().numpy()
            
        #     save_path = os.path.join(self.save_bin_dir, f"{result}.mat")
        #     sio.savemat(save_path, {"depth": depth_cam_0})  # key = "depth"
        #     print(f"Saved {save_path}, shape={depth_cam_0.shape}")
            
        bev_feat_c2h, depth, bev_feat = self.view_transform(input, depth, tran_feat)
        return bev_feat_c2h, depth, bev_feat

    def _blur_along_depth(self, prob, sigma_m, bin_size_m: float):
        """
        prob: [B*N, D, fH, fW]
        sigma_m: scalar Tensor (meters), requires_grad=True
        """
        # convert meters -> bins, keep grad
        sigma_bins = (sigma_m / bin_size_m).clamp(1e-3, 20.0)

        # choose odd kernel size covering ~±3σ (size itself needn't be differentiable)
        ksize = int(2 * math.ceil(3.0 * float(sigma_bins.detach().cpu())) + 1)

        # (optional) cap kernel so it's not larger than the depth dimension
        D = prob.shape[1]
        ksize = min(ksize, 2 * D - 1)

        # build 1D Gaussian kernel along depth (keep sigma with grad on the correct device)
        z = torch.arange(ksize, device=prob.device, dtype=prob.dtype) - ksize // 2
        sigma_bins_dev = sigma_bins.to(prob.device)
        kernel = torch.exp(-0.5 * (z / sigma_bins_dev)**2)
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, ksize)  # [out_ch=1, in_ch=1, K]

        # depthwise blur: [B*N, D, H, W] -> [B*N*H*W, 1, D] -> conv1d -> reshape back
        Bn, D, H, W = prob.shape
        x = prob.permute(0, 2, 3, 1).reshape(-1, 1, D)
        y = F.conv1d(x, kernel, padding=ksize // 2)
        prob_blur = y.view(Bn, H, W, D).permute(0, 3, 1, 2)
        return prob_blur


    def depth_to_onehot_bins(
        self,
        gt_depth,                # [B, n_cam, H, W]，单位：米（连续深度）
        D=152,                   # 深度通道数
        bin_size=0.5,            # 每个 bin 的分辨率（米）
        d_min=1.0,               # 最小深度（米）
        out_hw=(16, 44),         # 空间下采样后的尺寸 (H_out, W_out)
        invalid_threshold=0.0,   # 小于等于该值视作无效（可按需改）
        keep_mask=True           # 是否返回有效像素掩码
    ):
        """
        返回:
        depth_oh: [B*n_cam, D, H_out, W_out]  one-hot（空间用最近邻下采样，保持离散标签）
        valid_mask (可选): [B*n_cam, 1, H_out, W_out]  有效像素=1
        """
        B, Nc, H, W = gt_depth.shape
        Bn = B * Nc

        # 合并相机维到 batch
        depth = gt_depth.reshape(Bn, H, W)  # [B*n_cam, H, W]

        # 有效像素掩码（> invalid_threshold 且在深度范围内）
        d_max = d_min + D * bin_size
        valid = (depth > invalid_threshold) & (depth >= d_min) & (depth < d_max)

        # 连续深度 -> bin 索引（0..D-1，整数）
        # 使用 floor 对齐到左闭右开区间 [d_min + k*bin, d_min + (k+1)*bin)
        idx = torch.floor((depth - d_min) / bin_size).clamp(0, D - 1).long()  # [Bn, H, W]

        # one-hot 编码到通道维
        depth_oh = F.one_hot(idx, num_classes=D).permute(0, 3, 1, 2).float()  # [Bn, D, H, W]

        # 对无效像素，清零（保持“无标签”状态，避免误导训练；也可以改成把 bin=0 置1）
        depth_oh = depth_oh * valid.unsqueeze(1).float()

        # 仅对空间维度做最近邻下采样，保持离散 one-hot 属性
        depth_oh = F.interpolate(depth_oh, size=out_hw, mode='nearest')

        return depth_oh
    
    
    def blur_depth_onehot(
        self,
        depth_oh: torch.Tensor,   # [B*n_cam, D, H, W]，来自 depth_to_onehot_bins
        sigma: float,           # 高斯标准差（单位：米）
        bin_num = 152,
        bin_size_m: float = 0.5,  # 每个 bin 的米数
        d_min: float = 0.0,       # 深度范围起点（米），与生成 one-hot 的配置一致
        push_m: float = 0.0,      # 额外把 μ 往“里”推的偏移（米）；正数=更远
        use_bin_centers: bool = False,  # True: 用每个bin中心 (k+0.5), False: 用左边界 k
        eps: float = 1e-8,
    ):
        """
        返回与输入同形状的模糊分布 [B*n_cam, D, H, W]，每像素深度维和为1；无效像素仍全0。
        """
        Bn, D, H, W = depth_oh.shape
        device, dtype = depth_oh.device, depth_oh.dtype

        # 有效像素：通道和>0
        sums = depth_oh.sum(dim=1, keepdim=True)      # [Bn,1,H,W]
        valid = depth_oh > 0.0

        # 用 argmax 拿到中心 bin 索引
        idx = depth_oh.argmax(dim=1).to(dtype)        # [Bn,H,W]  (0..D-1)

        mu = idx - 1
        
        # 施加米级偏移（正值=往更远的深度推）
        mu = mu + float(push_m)

        # Bin coordinates [0..D-1]
        bins = torch.arange(bin_num, device=device, dtype=dtype).view(1, bin_num, 1, 1)

        # Unnormalized Gaussian: exp(-0.5 * ((k - mu)/sigma)^2)
        dist = torch.exp(-0.5 * ((bins - mu.unsqueeze(1)) / (sigma + eps)) ** 2)  # (B*N_views, fH, fW, D)
        


        # 归一化 + 无效像素清零
        dist = dist / (dist.sum(dim=1, keepdim=True) + eps)
        dist = torch.where(valid, dist, torch.zeros_like(dist))
        return dist


    def get_downsampled_gt_depth(self, gt_depths):
        """
        Input:
            gt_depths: (B, N_views, img_h, img_w)
        Output:
            gt_depths: (B*N_views*fH*fW, D)
        """
        B, N, H, W = gt_depths.shape
        # (B*N_views, fH, downsample, fW, downsample, 1)
        gt_depths = gt_depths.view(B * N,
                                   H // self.downsample, self.downsample,
                                   W // self.downsample, self.downsample,
                                   1)
        # (B*N_views, fH, fW, 1, downsample, downsample)
        gt_depths = gt_depths.permute(0, 1, 3, 5, 2, 4).contiguous()
        # (B*N_views*fH*fW, downsample, downsample)
        gt_depths = gt_depths.view(-1, self.downsample * self.downsample)
        gt_depths_tmp = torch.where(gt_depths == 0.0,
                                    1e5 * torch.ones_like(gt_depths),
                                    gt_depths)
        gt_depths = torch.min(gt_depths_tmp, dim=-1).values
        # (B*N_views, fH, fW)
        gt_depths = gt_depths.view(B * N, H // self.downsample, W // self.downsample)

        if not self.sid:
            # (D - (min_dist - interval_dist)) / interval_dist
            # = (D - min_dist) / interval_dist + 1
            gt_depths = (gt_depths - (self.grid_config['depth'][0] -
                                      self.grid_config['depth'][2])) / \
                        self.grid_config['depth'][2]
        else:
            gt_depths = torch.log(gt_depths) - torch.log(
                torch.tensor(self.grid_config['depth'][0]).float())
            gt_depths = gt_depths * (self.D - 1) / torch.log(
                torch.tensor(self.grid_config['depth'][1] - 1.).float() /
                self.grid_config['depth'][0])
            gt_depths = gt_depths + 1.

        gt_depths = torch.where((gt_depths < self.D + 1) & (gt_depths >= 0.0),
                                gt_depths, torch.zeros_like(gt_depths))     # (B*N_views, fH, fW)
        gt_depths = F.one_hot(
            gt_depths.long(), num_classes=self.D + 1).view(-1, self.D + 1)[:, 1:]   # (B*N_views*fH*fW, D)
        return gt_depths.float()

    @force_fp32()
    def get_depth_loss(self, depth_labels, depth_preds):
        """
        Args:
            depth_labels: (B, N_views, img_h, img_w)
            depth_preds: (B*N_views, D, fH, fW)
        Returns:

        """
        depth_labels = self.get_downsampled_gt_depth(depth_labels)      # (B*N_views*fH*fW, D)
        # (B*N_views, D, fH, fW) --> (B*N_views, fH, fW, D) --> (B*N_views*fH*fW, D)
        depth_preds = depth_preds.permute(0, 2, 3,
                                          1).contiguous().view(-1, self.D)
        fg_mask = torch.max(depth_labels, dim=1).values > 0.0
        depth_labels = depth_labels[fg_mask]
        depth_preds = depth_preds[fg_mask]
        with autocast(enabled=False):
            depth_loss = F.binary_cross_entropy(
                depth_preds,
                depth_labels,
                reduction='none',
            ).sum() / max(1.0, fg_mask.sum())
        return self.loss_depth_weight * depth_loss
    
    # def get_gt_depth_without_downsample(self, gt_depths):
    #     """
    #     Input:
    #         gt_depths: (B, N, H, W)
    #     Output:
    #         depth_labels: (B*N*H*W, D)
    #     """
    #     B, N, H, W = gt_depths.shape
    #     gt_depths = gt_depths.view(-1, H * W)  # (B*N, H*W)

    #     # 替换零值，防止干扰最小值选择（虽然这里不是取 min）
    #     gt_depths_tmp = torch.where(gt_depths == 0.0,
    #                                 1e5 * torch.ones_like(gt_depths),
    #                                 gt_depths)

    #     # 这里我们不需要取 min，而是保留每个像素点
    #     gt_depths = gt_depths_tmp  # (B*N, H*W)

    #     # 恢复为 (B*N*H*W,)
    #     gt_depths = gt_depths.view(-1)

    #     # 离散化深度值
    #     if not self.sid:
    #         # 线性离散化
    #         gt_depths = (gt_depths - (self.grid_config['depth'][0] -
    #                                 self.grid_config['depth'][2])) / \
    #                     self.grid_config['depth'][2]
    #     else:
    #         # 对数离散化
    #         gt_depths = torch.log(gt_depths) - torch.log(
    #             torch.tensor(self.grid_config['depth'][0]).float())
    #         gt_depths = gt_depths * (self.D - 1) / torch.log(
    #             torch.tensor(self.grid_config['depth'][1] - 1.).float() /
    #             self.grid_config['depth'][0])
    #         gt_depths = gt_depths + 1.

    #     # 限制 bin 范围
    #     gt_depths = torch.clamp(gt_depths, min=0.0, max=self.D)

    #     # 转换为 long 类型
    #     gt_depths = gt_depths.long()  # (B*N*H*W,)

    #     # one-hot 编码并去掉第 0 类（无效类）
    #     depth_labels = F.one_hot(gt_depths, num_classes=self.D + 1)[:, 1:]  # (B*N*H*W, D)

    #     return depth_labels.float()

    @force_fp32()
    def get_depth_l2_loss(self, depth_labels, depth_preds):
        """
        Args:
            depth_labels: (B, N_views, img_h, img_w)
            depth_preds: (B*N_views, D, fH, fW)
        Returns:

        """
        B, N_views = depth_labels.shape[:2]

        # TODO
        depth_preds_value = torch.argmax(depth_preds, dim=1)

        depth_preds = depth_preds.view(B * N_views, len(depth_preds[1]), -1)

        depth_preds = self.match_conv(depth_preds)  # (24, 256, 704)

        depth_preds = depth_preds.permute(0, 2, 1)

        depth_labels = depth_labels.view(B * N_views, -1, depth_labels.shape[-1])

        depth_labels = depth_labels.permute(0, 2, 1)

        # 5. 展平所有维度，保留 depth 维度
        depth_preds = depth_preds.reshape(-1, depth_preds.shape[-1])         # (4*6*256*704, 88)
        depth_labels = depth_labels.reshape(-1, depth_preds.shape[-1])        # (4*6*256*704, 88)

        # 6. 构建前景 mask：只计算深度 > 0 的点
        fg_mask = torch.max(depth_labels, dim=1).values > 0.0

        # 7. 应用 mask
        depth_preds = depth_preds[fg_mask]
        depth_labels = depth_labels[fg_mask]

        # 8. 计算 L2 loss
        with autocast(enabled=False):
            depth_loss = F.mse_loss(
                depth_preds,
                depth_labels,
                reduction='mean'
            )

        # 9. 返回加权 loss
        return self.loss_depth_weight * depth_loss
    
    
    @force_fp32()
    def get_blurry_depth_loss(self, depth_labels, depth_preds, sigma):
        """
        Args:
            depth_labels: (B, N_views, img_h, img_w)
            depth_preds: (B*N_views, D, fH, fW)
        Returns:

        """
        depth_labels = self.get_downsampled_blurry_gt_depth(depth_labels, sigma)
        # (B*N_views, D, fH, fW) --> (B*N_views, fH, fW, D) --> (B*N_views*fH*fW, D)
        depth_preds = depth_preds.permute(0, 2, 3,
                                          1).contiguous().view(-1, self.D)
        # depth_preds = depth_preds.permute(0, 2, 3,
        #                                 1).contiguous()[:,].view(-1, self.D)
        fg_mask = torch.max(depth_labels, dim=1).values > 0.0
        depth_labels = depth_labels[fg_mask]
        depth_preds = depth_preds[fg_mask]
        eps = 1e-8
        q = depth_preds.clamp_min(eps)
        q = q / (q.sum(dim=1, keepdim=True) + eps)      # normalize to a categorical distribution
        log_q = q.log()
        with autocast(enabled=False):
            # Soft cross-entropy = -sum p * log q
            depth_loss = -(depth_labels * log_q).sum(dim=1)  # (M,)
            depth_loss = depth_loss.sum() / max(1.0, fg_mask.sum())
        return self.loss_depth_weight * depth_loss
    
    
    def get_downsampled_blurry_gt_depth(self, gt_depths, sigma):
        """
        Input:
            gt_depths: (B, N_views, img_h, img_w)
        Output:
            gt_depths: (B*N_views*fH*fW, D)
        """
        B, N, H, W = gt_depths.shape
        # (B*N_views, fH, downsample, fW, downsample, 1)
        gt_depths = gt_depths.view(B * N,
                                   H // self.downsample, self.downsample,
                                   W // self.downsample, self.downsample,
                                   1)
        # (B*N_views, fH, fW, 1, downsample, downsample)
        gt_depths = gt_depths.permute(0, 1, 3, 5, 2, 4).contiguous()
        # (B*N_views*fH*fW, downsample, downsample)
        gt_depths = gt_depths.view(-1, self.downsample * self.downsample)
        gt_depths_tmp = torch.where(gt_depths == 0.0,
                                    1e5 * torch.ones_like(gt_depths),
                                    gt_depths)
        gt_depths = torch.min(gt_depths_tmp, dim=-1).values
        # (B*N_views, fH, fW)
        gt_depths = gt_depths.view(B * N, H // self.downsample, W // self.downsample)

        if not self.sid:
            # (D - (min_dist - interval_dist)) / interval_dist
            # = (D - min_dist) / interval_dist + 1
            gt_depths = (gt_depths - (self.grid_config['depth'][0] -
                                      self.grid_config['depth'][2])) / \
                        self.grid_config['depth'][2]
        else:
            gt_depths = torch.log(gt_depths) - torch.log(
                torch.tensor(self.grid_config['depth'][0]).float())
            gt_depths = gt_depths * (self.D - 1) / torch.log(
                torch.tensor(self.grid_config['depth'][1] - 1.).float() /
                self.grid_config['depth'][0])
            gt_depths = gt_depths + 1.

        gt_depths = torch.where((gt_depths < self.D + 1) & (gt_depths >= 0.0),
                                gt_depths, torch.zeros_like(gt_depths))     # (B*N_views, fH, fW)

        #########################
        # indices = torch.arange(self.D, device=gt_depths.device).float()  # (D,)    
        # probs = torch.exp(-0.5 * ((indices.view(1, 1, 1, -1) - gt_depths.unsqueeze(-1)) / sigma) ** 2).view(-1, self.D)
        # probs = probs / probs.sum(dim=-1, keepdim=True)
        # return probs.float()

        # Final shape: (B*N_views*fH*fW, D)
        ###########################
                # TODO change this from one hot to a certain distribution
        valid_mask = gt_depths > 0.0

        # Center (fractional) in 0..D-1 bin space; invalid stays <= -1 after subtraction
        eps = 1e-8
        mu = gt_depths - 0.0  # (B*N_views, fH, fW)
        push_m = 0.0
        d_int = float(self.grid_config['depth'][2])  # bin size in meters (e.g., 0.5)
        push_bins = push_m / (d_int + eps)
        
        mu = mu + push_bins

        # Bin coordinates [0..D-1]
        bins = torch.arange(self.D, device=gt_depths.device, dtype=gt_depths.dtype).view(1, 1, 1, self.D)

        # Unnormalized Gaussian: exp(-0.5 * ((k - mu)/sigma)^2)
        dist = torch.exp(-0.5 * ((bins - mu.unsqueeze(-1)) / (sigma + eps)) ** 2)  # (B*N_views, fH, fW, D)

        # Zero out invalid pixels to preserve your original "all zeros for invalid" behavior
        # dist = torch.where(valid_mask.unsqueeze(-1), dist, torch.zeros_like(dist))

        # Normalize each pixel's distribution
        dist = dist / (dist.sum(dim=-1, keepdim=True) + eps)  # (B*N_views, fH, fW, D)

        # Final shape: (B*N_views*fH*fW, D)
        
        # Cut off and only supervise part of the depth distribution
        gt_depths = dist.view(-1, self.D).float()
        return gt_depths
        ###########################


@NECKS.register_module()
class LSSViewTransformerBEVStereo(LSSViewTransformerBEVDepth):
    def __init__(self,  **kwargs):
        super(LSSViewTransformerBEVStereo, self).__init__(**kwargs)
        # (D, fH_stereo, fW_stereo, 3)  3:(u, v, d)
        self.cv_frustum = self.create_frustum(kwargs['grid_config']['depth'],
                                              kwargs['input_size'],
                                              downsample=4)
