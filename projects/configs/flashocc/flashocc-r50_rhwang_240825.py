_base_ = ['../../../mmdetection3d/configs/_base_/datasets/nus-3d.py',
          '../../../mmdetection3d/configs/_base_/default_runtime.py']

plugin = True
plugin_dir = '/projects/mmdet3d_plugin/'
# point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
point_cloud_range = [-40.0, -40.0, -1, 40.0, 40.0, 6.4]
# For nuScenes we usually do 10-class detection
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]

data_config = {
    'cams': [
        'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT',
        'CAM_BACK', 'CAM_BACK_RIGHT'
    ],
    'Ncams':
    6,
    'input_size': (256, 704),
    'src_size': (900, 1600),

    # Augmentation
    'resize': (-0.06, 0.11),
    'rot': (-5.4, 5.4),
    'flip': True,
    'crop_h': (0.0, 0.0),
    'resize_test': 0.00,
}

grid_config = {
    'x': [-40, 40, 0.4],
    'y': [-40, 40, 0.4],
    'z': [-1, 5.4, 6.4],
    'depth': [1.0, 45.0, 0.5],
    'height': [-1.0, 5.4, 0.1],
} # 针对看空间转化的结果

z_bev = int((grid_config['z'][1] - grid_config['z'][0]) / grid_config['z'][2]) # n个高度

work_dir = '/defaultShare/newnfs/ruihao.wang/models/flashocc/240825/'

voxel_size = [0.05, 0.05, 0.2] #针对真gt

numC_Trans = 64

train_od = False

model = dict(
    type='BEVDetOCCJN',
    # type='BEVDetOCCJN',  # TODO occ by jn since explicit voxel
    train_od=train_od,
    img_backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(2, 3),
        frozen_stages=-1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=False,
        with_cp=True,
        style='pytorch',
        pretrained='torchvision://resnet50',
    ),
    img_neck=dict(
        type='CustomFPN',
        in_channels=[1024, 2048],
        out_channels=256,
        num_outs=1,
        start_level=0,
        out_ids=[0]),
    img_view_transformer=dict(
        type='LSSViewTransformer',
        grid_config=grid_config,
        input_size=data_config['input_size'],
        in_channels=256,
        out_channels=numC_Trans,
        sid=False,
        collapse_z=True,
        downsample=16),
    img_bev_encoder_backbone=dict(
        type='CustomResNet',
        numC_input=numC_Trans * z_bev,
        num_channels=[numC_Trans * 2, numC_Trans * 4, numC_Trans * 8]),
    img_bev_encoder_neck=dict(
        type='FPN_LSS',
        in_channels=numC_Trans * 8 + numC_Trans * 2,
        out_channels=256),
    occ_head=dict(
        type='BEVOCCHead2DJN',
        train_od=train_od,
        in_dim=256,
        out_dim=256 * 2,    # out_dim=128 for M0!!!
        Dz=16,
        use_mask=True,
        num_classes=18,
        use_predicter=True,
        class_balance=False,
        loss_occ=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            ignore_index=255,
            loss_weight=1.0
        ),
    ),
    pts_bbox_head = dict(
        type='CenterHead',
        in_channels=256,
        tasks=[
            dict(num_class=10, class_names=['car', 'truck',
                                            'construction_vehicle',
                                            'bus', 'trailer',
                                            'barrier',
                                            'motorcycle', 'bicycle',
                                            'pedestrian', 'traffic_cone']),
        ],
        common_heads=dict(
            reg=(2, 2), height=(1, 2), dim=(3, 2), rot=(2, 2), vel=(2, 2)),
        share_conv_channel=64,
        bbox_coder=dict(
            type='CenterPointBBoxCoder',
            pc_range=point_cloud_range[:2],
            post_center_range=[-50.0, -50.0, -10.0, 50.0, 50.0, 10.0],
            max_num=500,
            score_threshold=0.1,
            out_size_factor=8,
            voxel_size=voxel_size[:2],
            code_size=9),
        separate_head=dict(
            type='SeparateHead', init_bias=-2.19, final_kernel=3),
        loss_cls=dict(type='GaussianFocalLoss', reduction='mean'),
        loss_bbox=dict(type='L1Loss', reduction='mean', loss_weight=0.25),
        norm_bbox=True),
    train_cfg=dict(
            pts=dict(
                point_cloud_range=point_cloud_range,
                grid_size=[1600, 1600, 40],
                voxel_size=voxel_size,
                out_size_factor=8,
                dense_reg=1,
                gaussian_overlap=0.1,
                max_objs=500,
                min_radius=2,
                code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2])),
        test_cfg=dict(
            pts=dict(
                pc_range=point_cloud_range[:2],
                post_center_limit_range=[-50.0, -50.0, -10.0, 50.0, 50.0, 10.0],
                max_per_img=500,
                max_pool_nms=False,
                min_radius=[4, 12, 10, 1, 0.85, 0.175],
                score_threshold=0.1,
                out_size_factor=8,
                voxel_size=voxel_size[:2],
                pre_max_size=1000,
                post_max_size=500,

                # Scale-NMS
                nms_type=['rotate'],
                nms_thr=[0.2],
                nms_rescale_factor=[[1.0, 0.7, 0.7, 0.4, 0.55,
                                     1.1, 1.0, 1.0, 1.5, 3.5]]
            )
        )
)

# Data
dataset_type = 'NuScenesDatasetOccpancy'
data_root = '/defaultShare/SHFP12/dataset/nuscenes/'
# data_root = 'data/nuscenes/'
file_client_args = dict(backend='disk')

bda_aug_conf = dict(
    rot_lim=(-0., 0.),
    scale_lim=(1., 1.),
    flip_dx_ratio=0.5,
    flip_dy_ratio=0.5
)

train_pipeline = [
    dict(
        type='PrepareImageInputs',
        is_train=True,
        data_config=data_config,
        sequential=False),
    dict(type='LoadAnnotations'),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=bda_aug_conf,
        classes=class_names,
        is_train=True),
    dict(type='LoadOccGTFromFile'),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=file_client_args),
    dict(type='PointToMultiViewDepth', downsample=1, grid_config=grid_config),
    dict(type='PointToMultiViewHeight', downsample=1, grid_config=grid_config),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(
        type='Collect3D', keys=['img_inputs', 'gt_depth', 'voxel_semantics', 'gt_bboxes_3d', 'gt_labels_3d',
                                'mask_lidar', 'mask_camera'])
]

test_pipeline = [
    dict(type='PrepareImageInputs', data_config=data_config, sequential=False),
    dict(
        type='LoadAnnotationsBEVDepth',
        bda_aug_conf=bda_aug_conf,
        classes=class_names,
        is_train=False),
    dict(
        type='LoadPointsFromFile',
        coord_type='LIDAR',
        load_dim=5,
        use_dim=5,
        file_client_args=file_client_args),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(
                type='DefaultFormatBundle3D',
                class_names=class_names,
                with_label=False),
            dict(type='Collect3D', keys=['points', 'img_inputs'])
        ])
]


input_modality = dict(
    use_lidar=False,
    use_camera=True,
    use_radar=False,
    use_map=False,
    use_external=False)

share_data_config = dict(
    type=dataset_type,
    data_root=data_root,
    classes=class_names,
    modality=input_modality,
    stereo=False,
    filter_empty_gt=False,
    img_info_prototype='bevdet',
)

test_data_config = dict(
    pipeline=test_pipeline,
    ann_file=data_root + 'bevdetv2-nuscenes-cj_infos_val.pkl')

data = dict(
    samples_per_gpu=4,
    workers_per_gpu=4,
    # samples_per_gpu=2,
    # workers_per_gpu=2,
    train=dict(
        data_root=data_root,
        ann_file=data_root + 'bevdetv2-nuscenes-cj_infos_train.pkl',
        pipeline=train_pipeline,
        classes=class_names,
        test_mode=False,
        use_valid_flag=True,
        # we use box_type_3d='LiDAR' in kitti and nuscenes dataset
        # and box_type_3d='Depth' in sunrgbd and scannet dataset.
        box_type_3d='LiDAR'),
    val=test_data_config,
    test=test_data_config)

for key in ['val', 'train', 'test']:
    data[key].update(share_data_config)

# Optimizer
optimizer = dict(type='AdamW', lr=1e-4, weight_decay=1e-2)
optimizer_config = dict(grad_clip=dict(max_norm=5, norm_type=2))
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=200,
    warmup_ratio=0.001,
    step=[24, ])
runner = dict(type='EpochBasedRunner', max_epochs=24)

custom_hooks = [
    dict(
        type='MEGVIIEMAHook',
        init_updates=10560,
        priority='NORMAL',
    ),
]

load_from = "/defaultShare/tmpnfs/jianing.wang/Flashocc/FlashOCC/ckpts/bevdet-r50-cbgs.pth"
# fp16 = dict(loss_scale='dynamic')
evaluation = dict(interval=1, start=20, pipeline=test_pipeline)
checkpoint_config = dict(interval=1, max_keep_ckpts=5)


# TODO by jn separate height
# Starting Evaluation...
# 100%|██████████████████████████████████████| 6019/6019 [00:49<00:00, 122.28it/s]
# ===> per class IoU of 6019 samples:
# ===> others - IoU = 6.59
# ===> barrier - IoU = 38.84
# ===> bicycle - IoU = 14.22
# ===> bus - IoU = 37.2
# ===> car - IoU = 44.46
# ===> construction_vehicle - IoU = 17.34
# ===> motorcycle - IoU = 15.06
# ===> pedestrian - IoU = 17.17
# ===> traffic_cone - IoU = 16.96
# ===> trailer - IoU = 27.77
# ===> truck - IoU = 31.28
# ===> driveable_surface - IoU = 78.3
# ===> other_flat - IoU = 37.13
# ===> sidewalk - IoU = 47.58
# ===> terrain - IoU = 51.6
# ===> manmade - IoU = 37.04
# ===> vegetation - IoU = 31.71
# ===> mIoU of 6019 samples: 32.37
# {'mIoU': array([0.066, 0.388, 0.142, 0.372, 0.445, 0.173, 0.151, 0.172, 0.17 ,
#        0.278, 0.313, 0.783, 0.371, 0.476, 0.516, 0.37 , 0.317, 0.88 ])}

# TODO by jn seperate height + explicit voxel
# Starting Evaluation...
# 100%|███████████████████████████████████████| 6019/6019 [01:57<00:00, 51.29it/s]
# ===> per class IoU of 6019 samples:
# ===> others - IoU = 7.34
# ===> barrier - IoU = 39.7
# ===> bicycle - IoU = 12.94
# ===> bus - IoU = 38.29
# ===> car - IoU = 43.99
# ===> construction_vehicle - IoU = 18.33
# ===> motorcycle - IoU = 13.81
# ===> pedestrian - IoU = 16.62
# ===> traffic_cone - IoU = 16.15
# ===> trailer - IoU = 30.18
# ===> truck - IoU = 31.13
# ===> driveable_surface - IoU = 78.16
# ===> other_flat - IoU = 37.2
# ===> sidewalk - IoU = 47.44
# ===> terrain - IoU = 51.46
# ===> manmade - IoU = 37.25
# ===> vegetation - IoU = 31.76
# ===> mIoU of 6019 samples: 32.46
# {'mIoU': array([0.073, 0.397, 0.129, 0.383, 0.44 , 0.183, 0.138, 0.166, 0.161,
#        0.302, 0.311, 0.782, 0.372, 0.474, 0.515, 0.373, 0.318, 0.879])}
#python -m torch.distributed.launch --nproc_per_node=2 --master_port=25644 /defaultShare/tmpnfs/jianing.wang/Flashocc/FlashOCC/tools/train.py "/defaultShare/tmpnfs/jianing.wang/Flashocc/FlashOCC/projects/configs/flashocc/flashocc-r50_rhwang_240819.py"
#CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.launch --nproc_per_node=4 --master_port=25644 /defaultShare/tmpnfs/jianing.wang/Flashocc/FlashOCC/tools/train.py "/defaultShare/tmpnfs/jianing.wang/Flashocc/FlashOCC/projects/configs/flashocc/flashocc-r50_rhwang_240824.py" --seed 0 --launcher pytorch
# ./dist_test.sh /defaultShare/tmpnfs/jianing.wang/Flashocc/FlashOCC/projects/configs/flashocc/flashocc-r50_rhwang_240819.py /defaultShare/newnfs/ruihao.wang/models/flashocc/240819/epoch_25_ema.pth 4 --eval mAP
