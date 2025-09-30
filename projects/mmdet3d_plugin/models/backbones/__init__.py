from mmdet.models.backbones import ResNet
from .resnet import CustomResNet
from .swin import SwinTransformer
from .resnet_group import CustomResNet_group
from .ddrnet_23_occ import DualResNet_23_occ
from .ddrnet_23_occ_group import DualResNet_23_occ_group
from .ddrnet_23_occ_group_v2 import DualResNet_23_occ_group_v2
from .ddrnet_23_occ_group_v3 import DualResNet_23_occ_group_v3
from .ddrnet_23_occ_group_debug import DualResNet_23_occ_group_debug
from .ddrnet_23_occ_group_lhq import DualResNet_23_occ_group_lhq
from .ddrnet_23_occ_group_se_parallel_lhq import DualResNet_23_occ_group_se_parallel_lhq
from .ddrnet_23_occ_group_se_big_parallel_lhq import DualResNet_23_occ_group_se_big_parallel_lhq
# from .ddrnet_23_occ_high_sampling_ddr import DualResNet_23_occ_high_sampling
# from .ddrnet_23_occ_50_50_ddr import DualResNet_23_occ_50_50_ddr
from .ddrnet_23_occ_high_sampling_ddr_2spp import DualResNet_23_occ_high_sampling_2spp
# from .ddrnet_23_occ_group_v4_lhq import DualResNet_23_occ_group_v4_lhq

__all__ = ['ResNet', 'CustomResNet', 'SwinTransformer','CustomResNet_group','DualResNet_23_occ','DualResNet_23_occ_group','DualResNet_23_occ_group_debug',
           'DualResNet_23_occ_group_v2','DualResNet_23_occ_group_v3', 'DualResNet_23_occ_group_lhq', 'DualResNet_23_occ_group_se_parallel_lhq',
           'DualResNet_23_occ_group_se_big_parallel_lhq', 'DualResNet_23_occ_high_sampling_2spp']
