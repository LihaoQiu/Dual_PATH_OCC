from mmdet.models.backbones import ResNet
from .resnet import CustomResNet
from .swin import SwinTransformer
from .resnet_group import CustomResNet_group
from .ddrnet_23_occ import DualResNet_23_occ
from .ddrnet_23_occ_group import DualResNet_23_occ_group
from .ddrnet_23_occ_group_v2 import DualResNet_23_occ_group_v2
from .ddrnet_23_occ_group_v3 import DualResNet_23_occ_group_v3
from .ddrnet_23_occ_group_debug import DualResNet_23_occ_group_debug

__all__ = ['ResNet', 'CustomResNet', 'SwinTransformer','CustomResNet_group','DualResNet_23_occ','DualResNet_23_occ_group','DualResNet_23_occ_group_debug',
           'DualResNet_23_occ_group_v2','DualResNet_23_occ_group_v3']
