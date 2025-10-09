 # 加上10倍Grid Sample Loss。这个loss好像对结果没有作用
===> per class IoU of 6019 samples:                                                                                                                                  
===> others - IoU = 8.92                                                                                                                                             
===> barrier - IoU = 43.66                                                                                                                                           
===> bicycle - IoU = 12.97                                                                                                                                           
===> bus - IoU = 39.55                                                                                                                                               
===> car - IoU = 47.6                                                                                                                                                
===> construction_vehicle - IoU = 17.22                                                                                                                              
===> motorcycle - IoU = 15.78                                                                                                                                        
===> pedestrian - IoU = 18.15                                                                                                                                        
===> traffic_cone - IoU = 17.97                                                                                                                                      
===> trailer - IoU = 30.72                                                                                                                                           
===> truck - IoU = 33.82                                                                                                                                             
===> driveable_surface - IoU = 80.91                                                                                                                                 
===> other_flat - IoU = 41.01                                                                                                                                        
===> sidewalk - IoU = 51.38
===> terrain - IoU = 54.74
===> manmade - IoU = 41.41
===> vegetation - IoU = 35.53
===> mIoU of 6019 samples: 34.79
{'mIoU': array([0.089, 0.437, 0.13 , 0.396, 0.476, 0.172, 0.158, 0.181, 0.18 ,
       0.307, 0.338, 0.809, 0.41 , 0.514, 0.547, 0.414, 0.355, 0.888])}

# L1 grid sample loss on grid with objects, grid sample loss weight = 5
===> per class IoU of 6019 samples:
===> others - IoU = 8.23
===> barrier - IoU = 40.7
===> bicycle - IoU = 9.17
===> bus - IoU = 36.22
===> car - IoU = 44.42
===> construction_vehicle - IoU = 13.51
===> motorcycle - IoU = 11.99
===> pedestrian - IoU = 14.98
===> traffic_cone - IoU = 15.17
===> trailer - IoU = 24.21
===> truck - IoU = 27.64
===> driveable_surface - IoU = 80.31
===> other_flat - IoU = 40.95
===> sidewalk - IoU = 50.24
===> terrain - IoU = 54.08
===> manmade - IoU = 40.18
===> vegetation - IoU = 33.87
===> mIoU of 6019 samples: 32.11

# L2 grid sample on grid with objects. grid_sample_loss_weight=1
===> per class IoU of 6019 samples:
===> others - IoU = 8.63
===> barrier - IoU = 43.64
===> bicycle - IoU = 12.4
===> bus - IoU = 38.75
===> car - IoU = 47.81
===> construction_vehicle - IoU = 16.99
===> motorcycle - IoU = 14.3
===> pedestrian - IoU = 18.33
===> traffic_cone - IoU = 18.39
===> trailer - IoU = 29.52
===> truck - IoU = 33.33
===> driveable_surface - IoU = 80.75
===> other_flat - IoU = 41.07
===> sidewalk - IoU = 51.81
===> terrain - IoU = 54.6
===> manmade - IoU = 41.59
===> vegetation - IoU = 35.67
===> mIoU of 6019 samples: 34.56
{'mIoU': array([0.086, 0.436, 0.124, 0.387, 0.478, 0.17 , 0.143, 0.183, 0.184,
       0.295, 0.333, 0.807, 0.411, 0.518, 0.546, 0.416, 0.357, 0.889])}

# L2 grid sample on grid with objects. grid_sample_loss_weight=1, SE module added to basic block
===> per class IoU of 6019 samples:
===> others - IoU = 8.87  + 0.2
===> barrier - IoU = 43.81  + 0.2
===> bicycle - IoU = 14.61   + 2.2
===> bus - IoU = 39.51   + 0.7
===> car - IoU = 48.35   + 0.5
===> construction_vehicle - IoU = 17.74   + 0.75
===> motorcycle - IoU = 15.68    + 1.3
===> pedestrian - IoU = 18.68   + 0.3
===> traffic_cone - IoU = 18.38
===> trailer - IoU = 29.53
===> truck - IoU = 33.02   - 0.3
===> driveable_surface - IoU = 81.42  + 0.7
===> other_flat - IoU = 41.33
===> sidewalk - IoU = 52.53  + 0.7
===> terrain - IoU = 55.87  + 1.3
===> manmade - IoU = 42.72  + 1.1
===> vegetation - IoU = 36.48  + 0.9
===> mIoU of 6019 samples: 35.21
{'mIoU': array([0.089, 0.438, 0.146, 0.395, 0.484, 0.177, 0.157, 0.187, 0.184,
       0.295, 0.33 , 0.814, 0.413, 0.525, 0.559, 0.427, 0.365, 0.892])}

# 没有深度监督，有senet在basic block里
===> per class IoU of 6019 samples:
===> others - IoU = 9.02
===> barrier - IoU = 44.44
===> bicycle - IoU = 14.26
===> bus - IoU = 39.44
===> car - IoU = 48.71
===> construction_vehicle - IoU = 18.96
===> motorcycle - IoU = 16.08
===> pedestrian - IoU = 19.25
===> traffic_cone - IoU = 18.04
===> trailer - IoU = 30.53
===> truck - IoU = 33.68
===> driveable_surface - IoU = 81.41
===> other_flat - IoU = 41.74
===> sidewalk - IoU = 52.12
===> terrain - IoU = 55.34
===> manmade - IoU = 42.85
===> vegetation - IoU = 36.7
===> mIoU of 6019 samples: 35.45
{'mIoU': array([0.09 , 0.444, 0.143, 0.394, 0.487, 0.19 , 0.161, 0.193, 0.18 ,
       0.305, 0.337, 0.814, 0.417, 0.521, 0.553, 0.429, 0.367, 0.892])}

# gt_depth one-hot F.grid_sample as grid_sample ground truth
===> per class IoU of 6019 samples:
===> others - IoU = 9.17
===> barrier - IoU = 44.05
===> bicycle - IoU = 13.89
===> bus - IoU = 40.16
===> car - IoU = 47.84
===> construction_vehicle - IoU = 18.75
===> motorcycle - IoU = 16.06
===> pedestrian - IoU = 18.33
===> traffic_cone - IoU = 17.32
===> trailer - IoU = 28.27
===> truck - IoU = 32.45
===> driveable_surface - IoU = 81.24
===> other_flat - IoU = 41.29
===> sidewalk - IoU = 52.15
===> terrain - IoU = 55.88
===> manmade - IoU = 42.73
===> vegetation - IoU = 36.49
===> mIoU of 6019 samples: 35.06
{'mIoU': array([0.092, 0.44 , 0.139, 0.402, 0.478, 0.187, 0.161, 0.183, 0.173,
       0.283, 0.324, 0.812, 0.413, 0.521, 0.559, 0.427, 0.365, 0.894])}

# no depth loss. Use a exponential decay loss rate from the bottom to the top. The decay rate is 0.3. Loss weight is set to 10 * 8.
===> per class IoU of 6019 samples:
===> others - IoU = 9.5
===> barrier - IoU = 45.12
===> bicycle - IoU = 15.25
===> bus - IoU = 38.8
===> car - IoU = 48.86
===> construction_vehicle - IoU = 19.29
===> motorcycle - IoU = 17.04
===> pedestrian - IoU = 19.3
===> traffic_cone - IoU = 19.57
===> trailer - IoU = 30.13
===> truck - IoU = 32.88
===> driveable_surface - IoU = 81.54
===> other_flat - IoU = 42.41
===> sidewalk - IoU = 52.67
===> terrain - IoU = 55.45
===> manmade - IoU = 41.0
===> vegetation - IoU = 33.91
===> mIoU of 6019 samples: 35.45
{'mIoU': array([0.095, 0.451, 0.153, 0.388, 0.489, 0.193, 0.17 , 0.193, 0.196,
       0.301, 0.329, 0.815, 0.424, 0.527, 0.555, 0.41 , 0.339, 0.887])}

# Use sigmoid weight, no depth loss    self.z_weight_scale=2.0     
z_indices = torch.arange(Dz, dtype=torch.float32, device=voxel_semantics.device)
# 方案1: 线性sigmoid递减权重 (从底部到顶部线性sigmoid递减)
z_weights = (Dz - z_indices) / Dz * self.z_weight_scale + (1 - self.z_weight_scale)
z_weights = torch.sigmoid(z_weights)

Compare to 34.54 senet result:

===> per class IoU of 6019 samples:
===> others - IoU = 9.34  +0.32
===> barrier - IoU = 44.98   +0.93
===> bicycle - IoU = 13.56   -0.7
===> bus - IoU = 40.6  +1.2
===> car - IoU = 48.86  +0.15
===> construction_vehicle - IoU = 19.04  +0.08
===> motorcycle - IoU = 16.98   +0.92
===> pedestrian - IoU = 19.83   +1.5
===> traffic_cone - IoU = 18.74   +1.4
===> trailer - IoU = 30.93   +0.43
===> truck - IoU = 33.78   +1.33
===> driveable_surface - IoU = 81.52  +0.11
===> other_flat - IoU = 41.79   +0.05
===> sidewalk - IoU = 52.76  +0.64
===> terrain - IoU = 55.81  +0.47
===> manmade - IoU = 42.67  -0.18
===> vegetation - IoU = 36.41   -0.29
===> mIoU of 6019 samples: 35.74  +0.29
{'mIoU': array([0.093, 0.45 , 0.136, 0.406, 0.489, 0.19 , 0.17 , 0.198, 0.187,
       0.309, 0.338, 0.815, 0.418, 0.528, 0.558, 0.427, 0.364, 0.892])}


# Step weight. 3 at the bottom 30%, 1 afterwards
===> per class IoU of 6019 samples:
===> others - IoU = 9.62
===> barrier - IoU = 45.03
===> bicycle - IoU = 15.7
===> bus - IoU = 38.51
===> car - IoU = 48.86
===> construction_vehicle - IoU = 18.38
===> motorcycle - IoU = 17.03
===> pedestrian - IoU = 19.45
===> traffic_cone - IoU = 19.26
===> trailer - IoU = 29.24
===> truck - IoU = 33.13
===> driveable_surface - IoU = 81.61
===> other_flat - IoU = 42.38
===> sidewalk - IoU = 52.36
===> terrain - IoU = 55.13
===> manmade - IoU = 41.63
===> vegetation - IoU = 35.14
===> mIoU of 6019 samples: 35.44
{'mIoU': array([0.096, 0.45 , 0.157, 0.385, 0.489, 0.184, 0.17 , 0.195, 0.193,
       0.292, 0.331, 0.816, 0.424, 0.524, 0.551, 0.416, 0.351, 0.889])}


# True depth with sigma=1.0. true_depth_net_blurry_depth
===> per class IoU of 6019 samples:
===> others - IoU = 10.07
===> barrier - IoU = 44.02
===> bicycle - IoU = 13.68
===> bus - IoU = 40.7
===> car - IoU = 49.01
===> construction_vehicle - IoU = 19.79
===> motorcycle - IoU = 15.74
===> pedestrian - IoU = 20.66
===> traffic_cone - IoU = 17.77
===> trailer - IoU = 29.79
===> truck - IoU = 33.84
===> driveable_surface - IoU = 81.32
===> other_flat - IoU = 41.34
===> sidewalk - IoU = 52.45
===> terrain - IoU = 56.42
===> manmade - IoU = 43.65
===> vegetation - IoU = 37.47
===> mIoU of 6019 samples: 35.75
{'mIoU': array([0.101, 0.44 , 0.137, 0.407, 0.49 , 0.198, 0.157, 0.207, 0.178,
       0.298, 0.338, 0.813, 0.413, 0.524, 0.564, 0.436, 0.375, 0.896])}

# Without using any depth supervision with the true lssbevdepth. true_depth_net_blurry_depth_no_supervision
===> per class IoU of 6019 samples:
===> others - IoU = 9.41
===> barrier - IoU = 44.48
===> bicycle - IoU = 16.24
===> bus - IoU = 40.9
===> car - IoU = 48.97
===> construction_vehicle - IoU = 20.13
===> motorcycle - IoU = 16.71
===> pedestrian - IoU = 19.58
===> traffic_cone - IoU = 19.67
===> trailer - IoU = 30.9
===> truck - IoU = 33.33
===> driveable_surface - IoU = 81.3
===> other_flat - IoU = 42.56
===> sidewalk - IoU = 52.29
===> terrain - IoU = 55.7
===> manmade - IoU = 42.54
===> vegetation - IoU = 37.0
===> mIoU of 6019 samples: 35.98
{'mIoU': array([0.094, 0.445, 0.162, 0.409, 0.49 , 0.201, 0.167, 0.196, 0.197,
       0.309, 0.333, 0.813, 0.426, 0.523, 0.557, 0.425, 0.37 , 0.893])}

# Gaussian depth distribution. sigma=1.5. gaussian_depth_sigma150_push0
===> per class IoU of 6019 samples:
===> others - IoU = 9.37
===> barrier - IoU = 44.21
===> bicycle - IoU = 14.16
===> bus - IoU = 40.85
===> car - IoU = 48.96
===> construction_vehicle - IoU = 19.26
===> motorcycle - IoU = 16.51
===> pedestrian - IoU = 20.79
===> traffic_cone - IoU = 18.18
===> trailer - IoU = 30.44
===> truck - IoU = 33.99
===> driveable_surface - IoU = 81.42
===> other_flat - IoU = 40.75
===> sidewalk - IoU = 52.24
===> terrain - IoU = 56.22
===> manmade - IoU = 43.81
===> vegetation - IoU = 37.66
===> mIoU of 6019 samples: 35.81
{'mIoU': array([0.094, 0.442, 0.142, 0.409, 0.49 , 0.193, 0.165, 0.208, 0.182,
       0.304, 0.34 , 0.814, 0.407, 0.522, 0.562, 0.438, 0.377, 0.896])}

# Gaussian depth distribution. sigma=0.5. gaussian_depth_sigma050_push0
===> others - IoU = 9.69
===> barrier - IoU = 43.22
===> bicycle - IoU = 12.87
===> bus - IoU = 40.08
===> car - IoU = 48.18
===> construction_vehicle - IoU = 18.82
===> motorcycle - IoU = 15.54
===> pedestrian - IoU = 20.92
===> traffic_cone - IoU = 18.47
===> trailer - IoU = 28.76
===> truck - IoU = 32.65
===> driveable_surface - IoU = 81.24
===> other_flat - IoU = 41.54
===> sidewalk - IoU = 52.1
===> terrain - IoU = 55.9
===> manmade - IoU = 43.79
===> vegetation - IoU = 37.42
===> mIoU of 6019 samples: 35.36
{'mIoU': array([0.097, 0.432, 0.129, 0.401, 0.482, 0.188, 0.155, 0.209, 0.185,
       0.288, 0.327, 0.812, 0.415, 0.521, 0.559, 0.438, 0.374, 0.897])}


# original bce depth loss. true_depth_net_bce_depth_supervision
===> per class IoU of 6019 samples:
===> others - IoU = 9.14
===> barrier - IoU = 42.58
===> bicycle - IoU = 13.16
===> bus - IoU = 40.0
===> car - IoU = 47.49
===> construction_vehicle - IoU = 17.47
===> motorcycle - IoU = 14.79
===> pedestrian - IoU = 19.38
===> traffic_cone - IoU = 17.05
===> trailer - IoU = 28.74
===> truck - IoU = 32.36
===> driveable_surface - IoU = 80.98
===> other_flat - IoU = 41.75
===> sidewalk - IoU = 51.84
===> terrain - IoU = 55.66
===> manmade - IoU = 43.17
===> vegetation - IoU = 36.87
===> mIoU of 6019 samples: 34.85
{'mIoU': array([0.091, 0.426, 0.132, 0.4  , 0.475, 0.175, 0.148, 0.194, 0.17 ,
       0.287, 0.324, 0.81 , 0.417, 0.518, 0.557, 0.432, 0.369, 0.896])}

# Replace flashocc ckpt to bevdet-r50-depth ckpt. Use bce loss. test/bce_loss_depth_ckpt
===> others - IoU = 8.44
===> barrier - IoU = 44.45
===> bicycle - IoU = 15.38
===> bus - IoU = 41.38
===> car - IoU = 49.02
===> construction_vehicle - IoU = 20.09
===> motorcycle - IoU = 16.52
===> pedestrian - IoU = 20.8
===> traffic_cone - IoU = 19.06
===> trailer - IoU = 31.15
===> truck - IoU = 32.76
===> driveable_surface - IoU = 81.32
===> other_flat - IoU = 41.91
===> sidewalk - IoU = 51.31
===> terrain - IoU = 56.23
===> manmade - IoU = 44.36
===> vegetation - IoU = 37.23
===> mIoU of 6019 samples: 35.96
{'mIoU': array([0.084, 0.445, 0.154, 0.414, 0.49 , 0.201, 0.165, 0.208, 0.191,
       0.311, 0.328, 0.813, 0.419, 0.513, 0.562, 0.444, 0.372, 0.903])}

# Replace flashocc ckpt to bevdet-r50-depth ckpt. No depth supervision. test/no_loss_depth_ckpt
===> others - IoU = 9.24
===> barrier - IoU = 46.48
===> bicycle - IoU = 15.76
===> bus - IoU = 42.2
===> car - IoU = 50.01
===> construction_vehicle - IoU = 20.05
===> motorcycle - IoU = 18.1
===> pedestrian - IoU = 21.68
===> traffic_cone - IoU = 21.47
===> trailer - IoU = 31.32
===> truck - IoU = 34.92
===> driveable_surface - IoU = 81.97
===> other_flat - IoU = 42.38
===> sidewalk - IoU = 52.85
===> terrain - IoU = 57.01
===> manmade - IoU = 44.22
===> vegetation - IoU = 37.95
===> mIoU of 6019 samples: 36.92
{'mIoU': array([0.092, 0.465, 0.158, 0.422, 0.5  , 0.2  , 0.181, 0.217, 0.215,
       0.313, 0.349, 0.82 , 0.424, 0.529, 0.57 , 0.442, 0.38 , 0.9  ])}


# Replace flashocc ckpt to bevdet-r50-depth ckpt. Gaussian sigma 1.5 depth supervision.
===> per class IoU of 6019 samples:
===> others - IoU = 9.46
===> barrier - IoU = 45.46
===> bicycle - IoU = 16.34
===> bus - IoU = 43.12
===> car - IoU = 50.16
===> construction_vehicle - IoU = 19.96
===> motorcycle - IoU = 18.71
===> pedestrian - IoU = 21.58
===> traffic_cone - IoU = 20.14
===> trailer - IoU = 29.94
===> truck - IoU = 34.92
===> driveable_surface - IoU = 81.88
===> other_flat - IoU = 43.08
===> sidewalk - IoU = 52.33
===> terrain - IoU = 56.33
===> manmade - IoU = 45.42
===> vegetation - IoU = 38.37
===> mIoU of 6019 samples: 36.89
{'mIoU': array([0.095, 0.455, 0.163, 0.431, 0.502, 0.2  , 0.187, 0.216, 0.201,
       0.299, 0.349, 0.819, 0.431, 0.523, 0.563, 0.454, 0.384, 0.903])}

# Gaussian sigma 1.5 depth supervision epoch 23 ema
===> per class IoU of 6019 samples:
===> others - IoU = 9.56
===> barrier - IoU = 45.36
===> bicycle - IoU = 16.09
===> bus - IoU = 43.31
===> car - IoU = 50.22
===> construction_vehicle - IoU = 19.96
===> motorcycle - IoU = 18.56
===> pedestrian - IoU = 21.55
===> traffic_cone - IoU = 20.2
===> trailer - IoU = 31.17
===> truck - IoU = 35.14
===> driveable_surface - IoU = 81.91
===> other_flat - IoU = 43.18
===> sidewalk - IoU = 52.32
===> terrain - IoU = 56.12
===> manmade - IoU = 45.15
===> vegetation - IoU = 38.12
===> mIoU of 6019 samples: 36.94
{'mIoU': array([0.096, 0.454, 0.161, 0.433, 0.502, 0.2  , 0.186, 0.215, 0.202,
       0.312, 0.351, 0.819, 0.432, 0.523, 0.561, 0.452, 0.381, 0.903])}

# Gaussian sigma 1.5 depth supervision epoch 22 ema
===> per class IoU of 6019 samples:
===> others - IoU = 9.23
===> barrier - IoU = 45.28
===> bicycle - IoU = 16.57
===> bus - IoU = 43.23
===> car - IoU = 50.13
===> construction_vehicle - IoU = 20.21
===> motorcycle - IoU = 18.88
===> pedestrian - IoU = 21.7
===> traffic_cone - IoU = 19.83
===> trailer - IoU = 31.16
===> truck - IoU = 35.27
===> driveable_surface - IoU = 81.83
===> other_flat - IoU = 42.79
===> sidewalk - IoU = 52.35
===> terrain - IoU = 56.03
===> manmade - IoU = 45.09
===> vegetation - IoU = 38.17
===> mIoU of 6019 samples: 36.93
{'mIoU': array([0.092, 0.453, 0.166, 0.432, 0.501, 0.202, 0.189, 0.217, 0.198,
       0.312, 0.353, 0.818, 0.428, 0.523, 0.56 , 0.451, 0.382, 0.903])}

# no depth loss epoch 23 ema
===> per class IoU of 6019 samples:
===> others - IoU = 9.2
===> barrier - IoU = 46.51
===> bicycle - IoU = 15.91
===> bus - IoU = 42.33
===> car - IoU = 49.95
===> construction_vehicle - IoU = 19.99
===> motorcycle - IoU = 18.38
===> pedestrian - IoU = 21.64
===> traffic_cone - IoU = 21.49
===> trailer - IoU = 31.34
===> truck - IoU = 34.79
===> driveable_surface - IoU = 81.92
===> other_flat - IoU = 42.74
===> sidewalk - IoU = 52.82
===> terrain - IoU = 57.01
===> manmade - IoU = 44.21
===> vegetation - IoU = 37.79
===> mIoU of 6019 samples: 36.94
{'mIoU': array([0.092, 0.465, 0.159, 0.423, 0.499, 0.2  , 0.184, 0.216, 0.215,
       0.313, 0.348, 0.819, 0.427, 0.528, 0.57 , 0.442, 0.378, 0.9  ])}

# no depth loss epoch 22 ema
===> per class IoU of 6019 samples:
===> others - IoU = 9.33
===> barrier - IoU = 46.61
===> bicycle - IoU = 16.09
===> bus - IoU = 42.45
===> car - IoU = 49.68
===> construction_vehicle - IoU = 19.87
===> motorcycle - IoU = 18.01
===> pedestrian - IoU = 21.42
===> traffic_cone - IoU = 21.27
===> trailer - IoU = 31.38
===> truck - IoU = 34.86
===> driveable_surface - IoU = 81.89
===> other_flat - IoU = 42.87
===> sidewalk - IoU = 52.86
===> terrain - IoU = 56.9
===> manmade - IoU = 43.93
===> vegetation - IoU = 37.62
===> mIoU of 6019 samples: 36.88
{'mIoU': array([0.093, 0.466, 0.161, 0.424, 0.497, 0.199, 0.18 , 0.214, 0.213,
       0.314, 0.349, 0.819, 0.429, 0.529, 0.569, 0.439, 0.376, 0.899])}

# no depth loss epoch 27 ema
===> per class IoU of 6019 samples:
===> others - IoU = 9.21
===> barrier - IoU = 46.53
===> bicycle - IoU = 14.79
===> bus - IoU = 42.63
===> car - IoU = 49.85
===> construction_vehicle - IoU = 19.45
===> motorcycle - IoU = 18.37
===> pedestrian - IoU = 21.54
===> traffic_cone - IoU = 21.31
===> trailer - IoU = 32.21
===> truck - IoU = 34.94
===> driveable_surface - IoU = 82.17
===> other_flat - IoU = 42.84
===> sidewalk - IoU = 53.11
===> terrain - IoU = 57.27
===> manmade - IoU = 44.47
===> vegetation - IoU = 38.11
===> mIoU of 6019 samples: 36.99
{'mIoU': array([0.092, 0.465, 0.148, 0.426, 0.499, 0.195, 0.184, 0.215, 0.213,
       0.322, 0.349, 0.822, 0.428, 0.531, 0.573, 0.445, 0.381, 0.899])}

# Epoch 34 gaussian sigma 1.5
===> per class IoU of 6019 samples:
===> others - IoU = 9.53
===> barrier - IoU = 45.02
===> bicycle - IoU = 15.63
===> bus - IoU = 42.38
===> car - IoU = 50.39
===> construction_vehicle - IoU = 20.77
===> motorcycle - IoU = 18.42
===> pedestrian - IoU = 21.64
===> traffic_cone - IoU = 20.41
===> trailer - IoU = 30.37
===> truck - IoU = 34.5
===> driveable_surface - IoU = 82.15
===> other_flat - IoU = 43.05
===> sidewalk - IoU = 52.9
===> terrain - IoU = 56.56
===> manmade - IoU = 45.95
===> vegetation - IoU = 38.73
===> mIoU of 6019 samples: 36.97
{'mIoU': array([0.095, 0.45 , 0.156, 0.424, 0.504, 0.208, 0.184, 0.216, 0.204,
       0.304, 0.345, 0.821, 0.431, 0.529, 0.566, 0.46 , 0.387, 0.902])}

# Epoch 29 sigma 1.5
===> per class IoU of 6019 samples:
===> others - IoU = 9.32
===> barrier - IoU = 45.51
===> bicycle - IoU = 16.03
===> bus - IoU = 42.8
===> car - IoU = 50.27
===> construction_vehicle - IoU = 20.6
===> motorcycle - IoU = 18.26
===> pedestrian - IoU = 21.76
===> traffic_cone - IoU = 20.38
===> trailer - IoU = 31.14
===> truck - IoU = 34.81
===> driveable_surface - IoU = 82.05
===> other_flat - IoU = 42.99
===> sidewalk - IoU = 52.67
===> terrain - IoU = 56.56
===> manmade - IoU = 45.8
===> vegetation - IoU = 38.63
===> mIoU of 6019 samples: 37.03
{'mIoU': array([0.093, 0.455, 0.16 , 0.428, 0.503, 0.206, 0.183, 0.218, 0.204,
       0.311, 0.348, 0.821, 0.43 , 0.527, 0.566, 0.458, 0.386, 0.903])}


# Epoch 24, sigma 2.0
===> per class IoU of 6019 samples:
===> others - IoU = 9.31
===> barrier - IoU = 46.3
===> bicycle - IoU = 16.83
===> bus - IoU = 40.71
===> car - IoU = 49.74
===> construction_vehicle - IoU = 21.74
===> motorcycle - IoU = 18.99
===> pedestrian - IoU = 21.18
===> traffic_cone - IoU = 20.62
===> trailer - IoU = 32.24
===> truck - IoU = 35.07
===> driveable_surface - IoU = 82.04
===> other_flat - IoU = 42.57
===> sidewalk - IoU = 52.98
===> terrain - IoU = 57.05
===> manmade - IoU = 44.05
===> vegetation - IoU = 37.85
===> mIoU of 6019 samples: 37.02
{'mIoU': array([0.093, 0.463, 0.168, 0.407, 0.497, 0.217, 0.19 , 0.212, 0.206,
       0.322, 0.351, 0.82 , 0.426, 0.53 , 0.571, 0.44 , 0.379, 0.899])}


# Epoch 24, sigma 2.5
===> per class IoU of 6019 samples:
===> others - IoU = 9.32
===> barrier - IoU = 46.67
===> bicycle - IoU = 17.5
===> bus - IoU = 42.21
===> car - IoU = 50.06
===> construction_vehicle - IoU = 21.28
===> motorcycle - IoU = 17.26
===> pedestrian - IoU = 21.14
===> traffic_cone - IoU = 20.69
===> trailer - IoU = 32.45
===> truck - IoU = 34.72
===> driveable_surface - IoU = 82.06
===> other_flat - IoU = 42.92
===> sidewalk - IoU = 53.08
===> terrain - IoU = 56.9
===> manmade - IoU = 44.03les:
  (use "git add <file>..." to include in what will
===> vegetation - IoU = 37.88
===> mIoU of 6019 samples: 37.07
{'mIoU': array([0.093, 0.467, 0.175, 0.422, 0.501, 0.213, 0.173, 0.211, 0.207,
       0.325, 0.347, 0.821, 0.429, 0.531, 0.569, 0.44 , 0.379, 0.899])}


# 37.37 ckpt:
===> per class IoU of 6019 samples:
===> others - IoU = 9.51
===> barrier - IoU = 47.01
===> bicycle - IoU = 19.82
===> bus - IoU = 42.54
===> car - IoU = 50.32
===> construction_vehicle - IoU = 21.13
===> motorcycle - IoU = 19.58
===> pedestrian - IoU = 23.4
===> traffic_cone - IoU = 22.93
===> trailer - IoU = 31.54
===> truck - IoU = 34.81
===> driveable_surface - IoU = 81.84
===> other_flat - IoU = 42.8
===> sidewalk - IoU = 52.42
===> terrain - IoU = 56.51
===> manmade - IoU = 42.91
===> vegetation - IoU = 36.15
===> mIoU of 6019 samples: 37.37
{'mIoU': array([0.095, 0.47 , 0.198, 0.425, 0.503, 0.211, 0.196, 0.234, 0.229,
       0.315, 0.348, 0.818, 0.428, 0.524, 0.565, 0.429, 0.362, 0.896])}
