# 总结：在现有的学习参数配置下，depth net是提点的，但加入深度监督后反而会掉。魔改的heightnet比depth net效果要好

# 4卡FlashOcc baseline
===> per class IoU of 6019 samples:
===> others - IoU = 7.34
===> barrier - IoU = 39.7
===> bicycle - IoU = 12.94
===> bus - IoU = 38.29
===> car - IoU = 43.99
===> construction_vehicle - IoU = 18.33
===> motorcycle - IoU = 13.81
===> pedestrian - IoU = 16.62
===> traffic_cone - IoU = 16.15
===> trailer - IoU = 30.18
===> truck - IoU = 31.13
===> driveable_surface - IoU = 78.16
===> other_flat - IoU = 37.2
===> sidewalk - IoU = 47.44
===> terrain - IoU = 51.46
 ===> manmade - IoU = 37.25
===> vegetation - IoU = 31.76
===> mIoU of 6019 samples: 32.46

Overall
fps: 56.42 img / s
inference time: 17.72 ms

# 8卡，flashocc没有深度监督
===> per class IoU of 6019 samples:
===> others - IoU = 7.61
===> barrier - IoU = 39.7
===> bicycle - IoU = 12.44
===> bus - IoU = 39.16
===> car - IoU = 44.83
===> construction_vehicle - IoU = 14.64
===> motorcycle - IoU = 14.99
===> pedestrian - IoU = 17.57
===> traffic_cone - IoU = 17.24
===> trailer - IoU = 28.53
===> truck - IoU = 32.19
===> driveable_surface - IoU = 78.82
===> other_flat - IoU = 38.5
===> sidewalk - IoU = 48.87
===> terrain - IoU = 52.52
===> manmade - IoU = 38.58
===> vegetation - IoU = 33.13
===> mIoU of 6019 samples: 32.9
{'mIoU': array([0.076, 0.397, 0.124, 0.392, 0.448, 0.146, 0.15 , 0.176, 0.172,
       0.285, 0.322, 0.788, 0.385, 0.489, 0.525, 0.386, 0.331, 0.877])}
       
# FlashOcc bevdepth depth loss baseline
===> per class IoU of 6019 samples:
===> others - IoU = 7.3
===> barrier - IoU = 39.29
===> bicycle - IoU = 10.72
===> bus - IoU = 38.12
===> car - IoU = 44.01
===> construction_vehicle - IoU = 17.36
===> motorcycle - IoU = 12.57
===> pedestrian - IoU = 17.52
===> traffic_cone - IoU = 13.78
===> trailer - IoU = 26.35
===> truck - IoU = 30.93
===> driveable_surface - IoU = 78.73
===> other_flat - IoU = 37.82
===> sidewalk - IoU = 48.82
===> terrain - IoU = 52.64
===> manmade - IoU = 39.92
===> vegetation - IoU = 33.65
===> mIoU of 6019 samples: 32.33
{'mIoU': array([0.073, 0.393, 0.107, 0.381, 0.44 , 0.174, 0.126, 0.175, 0.138,
       0.263, 0.309, 0.787, 0.378, 0.488, 0.526, 0.399, 0.337, 0.886])}


# 8卡dual channel把34.84的网络中魔改的heightnet换成depth net。
===> per class IoU of 6019 samples:
===> others - IoU = 8.79
===> barrier - IoU = 41.13
===> bicycle - IoU = 15.33
===> bus - IoU = 39.73
===> car - IoU = 46.32
===> construction_vehicle - IoU = 18.47
===> motorcycle - IoU = 15.18
===> pedestrian - IoU = 17.63
===> traffic_cone - IoU = 17.77
===> trailer - IoU = 29.17
===> truck - IoU = 33.04
===> driveable_surface - IoU = 79.74
===> other_flat - IoU = 39.99
===> sidewalk - IoU = 50.76
===> terrain - IoU = 53.43
===> manmade - IoU = 39.37
===> vegetation - IoU = 33.95
===> mIoU of 6019 samples: 34.11

# 240906. 没有组卷积，只有bevencoder.只有双通道
===> per class IoU of 6019 samples:
===> others - IoU = 8.31
===> barrier - IoU = 41.86
===> bicycle - IoU = 14.43
===> bus - IoU = 39.95
===> car - IoU = 47.53
===> construction_vehicle - IoU = 18.4
===> motorcycle - IoU = 15.33
===> pedestrian - IoU = 18.31
===> traffic_cone - IoU = 17.42
===> trailer - IoU = 29.63
===> truck - IoU = 32.61
===> driveable_surface - IoU = 80.75
===> other_flat - IoU = 41.0
===> sidewalk - IoU = 51.0
===> terrain - IoU = 54.48
===> manmade - IoU = 39.87
===> vegetation - IoU = 33.96
===> mIoU of 6019 samples: 34.4

# 240907,加了组卷积，准度低。双通道+组卷积
===> per class IoU of 6019 samples:
===> others - IoU = 8.59
===> barrier - IoU = 41.43
===> bicycle - IoU = 13.84
===> bus - IoU = 39.94
===> car - IoU = 47.14
===> construction_vehicle - IoU = 17.48
===> motorcycle - IoU = 13.58
===> pedestrian - IoU = 17.75
===> traffic_cone - IoU = 17.83
===> trailer - IoU = 28.57
===> truck - IoU = 32.56
===> driveable_surface - IoU = 80.42
===> other_flat - IoU = 39.88
===> sidewalk - IoU = 50.4
===> terrain - IoU = 53.98
===> manmade - IoU = 39.87
===> vegetation - IoU = 34.05
===> mIoU of 6019 samples: 33.96


# ##############################################
# 8 GPU server result
# 240906, 24_ema
===> per class IoU of 6019 samples:
===> others - IoU = 9.61
===> barrier - IoU = 42.71
===> bicycle - IoU = 13.38
===> bus - IoU = 39.32
===> car - IoU = 47.1
===> construction_vehicle - IoU = 18.51
===> motorcycle - IoU = 15.23
===> pedestrian - IoU = 18.1
===> traffic_cone - IoU = 17.37
===> trailer - IoU = 30.45
===> truck - IoU = 32.21
===> driveable_surface - IoU = 80.52
===> other_flat - IoU = 40.44
===> sidewalk - IoU = 51.37
===> terrain - IoU = 54.47
===> manmade - IoU = 39.74
===> vegetation - IoU = 34.02
===> mIoU of 6019 samples: 34.39

Overall
fps: 23.14 img / s
inference time: 43.21 ms

# 240907, 24_ema
===> per class IoU of 6019 samples:
===> others - IoU = 7.83
===> barrier - IoU = 40.72
===> bicycle - IoU = 12.72
===> bus - IoU = 40.36
===> car - IoU = 46.52
===> construction_vehicle - IoU = 15.67
===> motorcycle - IoU = 15.17
===> pedestrian - IoU = 17.4
===> traffic_cone - IoU = 16.79
===> trailer - IoU = 29.27
===> truck - IoU = 32.34
===> driveable_surface - IoU = 80.16
===> other_flat - IoU = 38.71
===> sidewalk - IoU = 50.51
===> terrain - IoU = 53.96
===> manmade - IoU = 39.29
===> vegetation - IoU = 33.76
===> mIoU of 6019 samples: 33.6

Overall
fps: 22.92 img / s
inference time: 43.63 ms

# lhq group conv, 24_ema
===> per class IoU of 6019 samples:
===> others - IoU = 7.75
===> barrier - IoU = 41.05
===> bicycle - IoU = 13.29
===> bus - IoU = 40.41
===> car - IoU = 46.31
===> construction_vehicle - IoU = 17.99
===> motorcycle - IoU = 14.36
===> pedestrian - IoU = 17.61
===> traffic_cone - IoU = 17.18
===> trailer - IoU = 29.08
===> truck - IoU = 32.52
===> driveable_surface - IoU = 80.1
===> other_flat - IoU = 40.03
===> sidewalk - IoU = 50.74
===> terrain - IoU = 53.55
===> manmade - IoU = 38.94
===> vegetation - IoU = 33.15
===> mIoU of 6019 samples: 33.77
{'mIoU': array([0.078, 0.411, 0.133, 0.404, 0.463, 0.18 , 0.144, 0.176, 0.172,
       0.291, 0.325, 0.801, 0.4  , 0.507, 0.535, 0.389, 0.331, 0.879])}
# 接上面结果用5e-5继续训练24个回合
===> per class IoU of 6019 samples: 
===> others - IoU = 8.15     
===> barrier - IoU = 41.63      
===> bicycle - IoU = 14.16                                                                                                                   
===> bus - IoU = 40.18                                                                                                                       
===> car - IoU = 46.27                                                                                                                       ===> construction_vehicle - IoU = 16.93                                                                                                      
===> motorcycle - IoU = 14.39                                                                                                                ===> pedestrian - IoU = 18.4                                                                                                                 
===> traffic_cone - IoU = 18.04                                       
===> trailer - IoU = 28.91                                            
===> truck - IoU = 32.53     
===> driveable_surface - IoU = 80.29
===> other_flat - IoU = 39.77
===> sidewalk - IoU = 51.01
===> terrain - IoU = 53.5    
===> manmade - IoU = 38.61      
===> vegetation - IoU = 32.92                                                                                                                
===> mIoU of 6019 samples: 33.86                                                                                                             
{'mIoU': array([0.081, 0.416, 0.142, 0.402, 0.463, 0.169, 0.144, 0.184, 0.18 ,                                                               
       0.289, 0.325, 0.803, 0.398, 0.51 , 0.535, 0.386, 0.329, 0.872])}


# 隐式senet
100%|█████████████████████████████████████████████████████████████████████████████████| 6019/6019 [00:42<00:00, 140.34it/s]
===> per class IoU of 6019 samples:
===> others - IoU = 7.89
===> barrier - IoU = 41.23
===> bicycle - IoU = 14.01
===> bus - IoU = 40.66
===> car - IoU = 46.74
===> construction_vehicle - IoU = 17.67
===> motorcycle - IoU = 15.47
===> pedestrian - IoU = 17.68
===> traffic_cone - IoU = 17.62
===> trailer - IoU = 29.91
===> truck - IoU = 32.57
===> driveable_surface - IoU = 79.97
===> other_flat - IoU = 39.21
===> sidewalk - IoU = 50.45
===> terrain - IoU = 53.85
===> manmade - IoU = 38.88
===> vegetation - IoU = 33.6
===> mIoU of 6019 samples: 33.97
{'mIoU': array([0.079, 0.412, 0.14 , 0.407, 0.467, 0.177, 0.155, 0.177, 0.176,
       0.299, 0.326, 0.8  , 0.392, 0.505, 0.538, 0.389, 0.336, 0.881])}

# 显式senet
===> per class IoU of 6019 samples:                       
===> others - IoU = 8.04                                  
===> barrier - IoU = 41.15                                
===> bicycle - IoU = 14.78                                
===> bus - IoU = 40.02                                    
===> car - IoU = 46.39                                    
===> construction_vehicle - IoU = 16.62
===> motorcycle - IoU = 15.47                             
===> pedestrian - IoU = 18.39  
===> traffic_cone - IoU = 19.55                           
===> trailer - IoU = 29.02                                
===> truck - IoU = 32.57                                  
===> driveable_surface - IoU = 80.04                                        
===> other_flat - IoU = 39.31                                                                                        
===> sidewalk - IoU = 50.4             
===> terrain - IoU = 53.48         
===> manmade - IoU = 39.47                                                                                           
===> vegetation - IoU = 33.98       
===> mIoU of 6019 samples: 34.04        
{'mIoU': array([0.08 , 0.412, 0.148, 0.4  , 0.464, 0.166, 0.155, 0.184, 0.196,                                       
       0.29 , 0.326, 0.8  , 0.393, 0.504, 0.535, 0.395, 0.34 , 0.883])}


# cj_height_attn_v1 （3d卷积）
===> per class IoU of 6019 samples:
===> others - IoU = 7.87
===> barrier - IoU = 40.72
===> bicycle - IoU = 11.83
===> bus - IoU = 40.2
===> car - IoU = 46.57
===> construction_vehicle - IoU = 17.0
===> motorcycle - IoU = 14.59
===> pedestrian - IoU = 17.27
===> traffic_cone - IoU = 17.15
===> trailer - IoU = 28.73
===> truck - IoU = 32.17
===> driveable_surface - IoU = 80.12
===> other_flat - IoU = 39.62
===> sidewalk - IoU = 50.39
===> terrain - IoU = 53.48
===> manmade - IoU = 39.18
===> vegetation - IoU = 33.68
===> mIoU of 6019 samples: 33.56
{'mIoU': array([0.079, 0.407, 0.118, 0.402, 0.466, 0.17 , 0.146, 0.173, 0.172,
       0.287, 0.322, 0.801, 0.396, 0.504, 0.535, 0.392, 0.337, 0.884])}


# 无se，240906 ddr的降采样只到25
===> per class IoU of 6019 samples:
===> others - IoU = 9.35
===> barrier - IoU = 42.54
===> bicycle - IoU = 14.93
===> bus - IoU = 39.32
===> car - IoU = 47.69
===> construction_vehicle - IoU = 18.96
===> motorcycle - IoU = 16.58
===> pedestrian - IoU = 18.34
===> traffic_cone - IoU = 18.03
===> trailer - IoU = 29.46
===> truck - IoU = 32.53
===> driveable_surface - IoU = 80.3
===> other_flat - IoU = 40.65
===> sidewalk - IoU = 51.34
===> terrain - IoU = 54.08
===> manmade - IoU = 39.96
===> vegetation - IoU = 34.33
===> mIoU of 6019 samples: 34.61
{'mIoU': array([0.093, 0.425, 0.149, 0.393, 0.477, 0.19 , 0.166, 0.183, 0.18 ,
       0.295, 0.325, 0.803, 0.407, 0.513, 0.541, 0.4  , 0.343, 0.88 ])}

Overall
fps: 23.05 img / s
inference time: 43.38 ms


# 无se，240906 ddr降到50x50
===> per class IoU of 6019 samples:
===> others - IoU = 8.61
===> barrier - IoU = 41.62
===> bicycle - IoU = 16.2
===> bus - IoU = 40.34
===> car - IoU = 47.09
===> construction_vehicle - IoU = 18.44
===> motorcycle - IoU = 15.93
===> pedestrian - IoU = 18.54
===> traffic_cone - IoU = 18.46
===> trailer - IoU = 29.68
===> truck - IoU = 33.25
===> driveable_surface - IoU = 79.69
===> other_flat - IoU = 39.5
===> sidewalk - IoU = 50.32
===> terrain - IoU = 53.43
===> manmade - IoU = 38.59
===> vegetation - IoU = 33.41
===> mIoU of 6019 samples: 34.3
{'mIoU': array([0.086, 0.416, 0.162, 0.403, 0.471, 0.184, 0.159, 0.185, 0.185,
       0.297, 0.332, 0.797, 0.395, 0.503, 0.534, 0.386, 0.334, 0.879])}

# 无se，240906 ddr降到50x50，删除了DAPPM最后一层.用了heightnet,没有深度监督
===> others - IoU = 9.24
===> barrier - IoU = 42.67
===> bicycle - IoU = 15.46
===> bus - IoU = 39.82
===> car - IoU = 47.64
===> construction_vehicle - IoU = 18.25
===> motorcycle - IoU = 17.14
===> pedestrian - IoU = 18.31
===> traffic_cone - IoU = 18.1
===> trailer - IoU = 30.84
===> truck - IoU = 33.2
===> driveable_surface - IoU = 80.29
===> other_flat - IoU = 40.84
===> sidewalk - IoU = 51.35
===> terrain - IoU = 54.15
===> manmade - IoU = 40.4
===> vegetation - IoU = 34.61
===> mIoU of 6019 samples: 34.84
{'mIoU': array([0.092, 0.427, 0.155, 0.398, 0.476, 0.182, 0.171, 0.183, 0.181,
       0.308, 0.332, 0.803, 0.408, 0.514, 0.541, 0.404, 0.346, 0.882])}


# 接34.84 LSS变成320x320，不作主要比较
===> others - IoU = 9.23
===> barrier - IoU = 42.81
===> bicycle - IoU = 17.31
===> bus - IoU = 40.3
===> car - IoU = 47.66
===> construction_vehicle - IoU = 18.82
===> motorcycle - IoU = 16.95
===> pedestrian - IoU = 18.63
===> traffic_cone - IoU = 18.88
===> trailer - IoU = 30.12
===> truck - IoU = 33.54
===> driveable_surface - IoU = 80.2
===> other_flat - IoU = 40.35
===> sidewalk - IoU = 51.07
===> terrain - IoU = 54.09
===> manmade - IoU = 39.34
===> vegetation - IoU = 34.0
===> mIoU of 6019 samples: 34.9


# 34.84全部换成组卷积，没有semodule
===> per class IoU of 6019 samples:
===> others - IoU = 7.09
===> barrier - IoU = 39.18
===> bicycle - IoU = 10.8
===> bus - IoU = 39.44
===> car - IoU = 45.35
===> construction_vehicle - IoU = 16.11
===> motorcycle - IoU = 13.82
===> pedestrian - IoU = 17.36
===> traffic_cone - IoU = 15.74
===> trailer - IoU = 27.95
===> truck - IoU = 31.36
===> driveable_surface - IoU = 79.43
===> other_flat - IoU = 38.09
===> sidewalk - IoU = 49.34
===> terrain - IoU = 51.96
===> manmade - IoU = 36.99
===> vegetation - IoU = 32.11
===> mIoU of 6019 samples: 32.48
{'mIoU': array([0.071, 0.392, 0.108, 0.394, 0.454, 0.161, 0.138, 0.174, 0.157,
       0.279, 0.314, 0.794, 0.381, 0.493, 0.52 , 0.37 , 0.321, 0.876])}


# 用上原本的bevdepth depthnet， 加上中间binary监督，depth监督
===> per class IoU of 6019 samples:
===> others - IoU = 9.05
===> barrier - IoU = 42.21
===> bicycle - IoU = 13.69
===> bus - IoU = 40.45
===> car - IoU = 46.8
===> construction_vehicle - IoU = 19.31
===> motorcycle - IoU = 14.85
===> pedestrian - IoU = 18.67
===> traffic_cone - IoU = 16.78
===> trailer - IoU = 28.98
===> truck - IoU = 33.15
===> driveable_surface - IoU = 79.25
===> other_flat - IoU = 38.92
===> sidewalk - IoU = 50.62
===> terrain - IoU = 54.38
===> manmade - IoU = 41.17
===> vegetation - IoU = 35.11
===> mIoU of 6019 samples: 34.32
{'mIoU': array([0.091, 0.422, 0.137, 0.404, 0.468, 0.193, 0.148, 0.187, 0.168,
       0.29 , 0.332, 0.792, 0.389, 0.506, 0.544, 0.412, 0.351, 0.888])}

# bevdepth+depth loss
===> per class IoU of 6019 samples:
===> others - IoU = 9.0
===> barrier - IoU = 42.12
===> bicycle - IoU = 14.04
===> bus - IoU = 40.24
===> car - IoU = 46.93
===> construction_vehicle - IoU = 17.62
===> motorcycle - IoU = 15.47
===> pedestrian - IoU = 18.71
===> traffic_cone - IoU = 17.12
===> trailer - IoU = 28.78
===> truck - IoU = 33.53
===> driveable_surface - IoU = 79.98
===> other_flat - IoU = 39.61
===> sidewalk - IoU = 50.7
===> terrain - IoU = 54.21
===> manmade - IoU = 41.78
===> vegetation - IoU = 35.14
===> mIoU of 6019 samples: 34.41
{'mIoU': array([0.09 , 0.421, 0.14 , 0.402, 0.469, 0.176, 0.155, 0.187, 0.171,
       0.288, 0.335, 0.8  , 0.396, 0.507, 0.542, 0.418, 0.351, 0.889])}

# bevdepth，无深度监督，有binary监督
===> per class IoU of 6019 samples:
===> others - IoU = 8.53
===> barrier - IoU = 42.08
===> bicycle - IoU = 15.93
===> bus - IoU = 40.38
===> car - IoU = 47.06
===> construction_vehicle - IoU = 18.39
===> motorcycle - IoU = 16.51
===> pedestrian - IoU = 18.67
===> traffic_cone - IoU = 18.85
===> trailer - IoU = 29.3
===> truck - IoU = 32.83
===> driveable_surface - IoU = 79.64
===> other_flat - IoU = 40.06
===> sidewalk - IoU = 50.71
===> terrain - IoU = 53.34
===> manmade - IoU = 39.84
===> vegetation - IoU = 34.08
===> mIoU of 6019 samples: 34.48


# 34.84的架构加上lss的结果c2h后和dual channel的结果concat再进预测头
===> per class IoU of 6019 samples:
===> others - IoU = 9.3
===> barrier - IoU = 42.33
===> bicycle - IoU = 14.97
===> bus - IoU = 39.99
===> car - IoU = 47.63
===> construction_vehicle - IoU = 18.77
===> motorcycle - IoU = 16.23
===> pedestrian - IoU = 18.4
===> traffic_cone - IoU = 18.64
===> trailer - IoU = 29.42
===> truck - IoU = 33.12
===> driveable_surface - IoU = 80.37
===> other_flat - IoU = 40.67
===> sidewalk - IoU = 51.57
===> terrain - IoU = 54.26
===> manmade - IoU = 40.41
===> vegetation - IoU = 34.5
===> mIoU of 6019 samples: 34.74


# 34.84的结果加上了lss 3d结果的合并之后过预测头。更改了部分网络channel的大小来适应GPU显存问题
# 最好 34.93
===> per class IoU of 6019 samples:
===> others - IoU = 9.14
===> barrier - IoU = 43.06
===> bicycle - IoU = 15.99
===> bus - IoU = 39.95
===> car - IoU = 47.51
===> construction_vehicle - IoU = 19.01
===> motorcycle - IoU = 16.91
===> pedestrian - IoU = 19.13
===> traffic_cone - IoU = 19.07
===> trailer - IoU = 30.46
===> truck - IoU = 33.58
===> driveable_surface - IoU = 80.32
===> other_flat - IoU = 40.24
===> sidewalk - IoU = 51.18
===> terrain - IoU = 54.05
===> manmade - IoU = 40.1
===> vegetation - IoU = 34.1
===> mIoU of 6019 samples: 34.93
{'mIoU': array([0.091, 0.431, 0.16 , 0.4  , 0.475, 0.19 , 0.169, 0.191, 0.191,
       0.305, 0.336, 0.803, 0.402, 0.512, 0.541, 0.401, 0.341, 0.88 ])}



# 纯净版+grid sample loss
===> per class IoU of 6019 samples:
===> others - IoU = 9.1
===> barrier - IoU = 43.46
===> bicycle - IoU = 15.02
===> bus - IoU = 40.02
===> car - IoU = 47.58
===> construction_vehicle - IoU = 18.43
===> motorcycle - IoU = 16.76
===> pedestrian - IoU = 18.77
===> traffic_cone - IoU = 18.79
===> trailer - IoU = 30.29
===> truck - IoU = 33.17
===> driveable_surface - IoU = 80.29
===> other_flat - IoU = 39.95
===> sidewalk - IoU = 51.01
===> terrain - IoU = 54.12
===> manmade - IoU = 40.32
===> vegetation - IoU = 34.37
===> mIoU of 6019 samples: 34.79
{'mIoU': array([0.091, 0.435, 0.15 , 0.4  , 0.476, 0.184, 0.168, 0.188, 0.188,
       0.303, 0.332, 0.803, 0.399, 0.51 , 0.541, 0.403, 0.344, 0.881])}


# baseline + focal grid sample loss
===> per class IoU of 6019 samples:
===> others - IoU = 9.04
===> barrier - IoU = 43.36
===> bicycle - IoU = 14.23
===> bus - IoU = 39.94
===> car - IoU = 47.72
===> construction_vehicle - IoU = 16.78
===> motorcycle - IoU = 15.36
===> pedestrian - IoU = 18.78
===> traffic_cone - IoU = 18.3
===> trailer - IoU = 29.72
===> truck - IoU = 33.1
===> driveable_surface - IoU = 80.52
===> other_flat - IoU = 40.83
===> sidewalk - IoU = 51.58
===> terrain - IoU = 54.82
===> manmade - IoU = 41.03
===> vegetation - IoU = 35.08
===> mIoU of 6019 samples: 34.72
{'mIoU': array([0.09 , 0.434, 0.142, 0.399, 0.477, 0.168, 0.154, 0.188, 0.183,
       0.297, 0.331, 0.805, 0.408, 0.516, 0.548, 0.41 , 0.351, 0.885])}


# baseline + with object mask + mse loss on depth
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
