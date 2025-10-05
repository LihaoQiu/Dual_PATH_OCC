import math
import torch
import numpy as np 
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
from collections import OrderedDict
from mmdet3d.models import BACKBONES

BatchNorm2d = nn.BatchNorm2d
bn_mom = 0.1

class Hswish(nn.Module):
    def __init__(self, inplace=True):
        super(Hswish, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        return x * F.relu6(x + 3., inplace=self.inplace) / 6.


class Hsigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(Hsigmoid, self).__init__()
        self.inplace = inplace

    def forward(self, x):
        return F.relu6(x + 3., inplace=self.inplace) / 6.



class SEModule(nn.Module):
    def __init__(self, channel, reduction=4):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            Hsigmoid()
            # nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)
    
    
#################3
# --- ECA kernel size helper (paper formula) ---
def _eca_kernel(C, gamma=2, b=1):
    # k = int(abs((math.log2(C) / gamma) + b))
    k = int(abs((math.log2(C) + b) / gamma))
    return k if k % 2 == 1 else k + 1

# --- ECA for 2D features (B,C,H,W) ---  Paper formula
class ECA2d(nn.Module):
    def __init__(self, channels, k=None, gamma=2, b=1):
        super().__init__()
        if k is None:
            k = _eca_kernel(channels, gamma, b)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding= int(k/2), bias=False)
        self.act = nn.Sigmoid()
    def forward(self, x):                     # x: [B,C,H,W]
        y = self.gap(x)                       # [B,C,1,1]
        y = self.conv(y.squeeze(-1).transpose(-1, -2))
        y = y.transpose(-1, -2).unsqueeze(-1)
        y = self.act(y)
        return x * y.expand_as(x)
    
class SE_ECA_ParallelGate2d(nn.Module):
    """
    Parallel fusion: g = sigmoid(alpha*z_se + (1-alpha)*z_eca).
    alpha is learnable (scalar); you can switch to per-channel if needed.
    """
    def __init__(self, C, r=4, k=None, alpha_init=0.5, learn_alpha=True):
        super().__init__()
        self.se  = SEModule(C, r)
        self.eca = ECA2d(C, k)
        if learn_alpha:
            # parameterize alpha in (0,1) via sigmoid
            init_logit = math.log(alpha_init/(1 - alpha_init))
            self.alpha_p = nn.Parameter(torch.tensor(init_logit, dtype=torch.float32))
        else:
            self.register_buffer('alpha_p', torch.tensor(0.0))  # -> alpha=0.5
        self.act = Hsigmoid()
    def forward(self, x):
        alpha = torch.sigmoid(self.alpha_p)  # scalar in (0,1)
        z = alpha * self.se(x) + (1 - alpha) * self.eca(x)       # [B,C,1,1]
        g = self.act(z)
        return x * g.expand_as(x)
    
# def conv3x3(in_planes, out_planes, stride=1, dilation=1):
#     """3x3 convolution with padding"""
#     res = nn.Sequential(
#             nn.Conv2d(in_planes, in_planes, 3, stride, padding=1, bias=False),
#             BatchNorm2d(in_planes),
#             SEModule(in_planes),
#             Hswish(inplace=True),
#             # pw-linear
#             nn.Conv2d(in_planes, out_planes, 1, 1, 0, bias=False),
#             )
#     return res
#     # return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
#     #                  padding=1, bias=False)

# --- conv3x3 with selectable gate: 'se' | 'eca' | 'se+eca' | None ---
def conv3x3(in_planes, out_planes, stride=1, dilation=1, gate='se', eca_k=None, alpha_init=0.5, learn_alpha=True):
    conv = nn.Conv2d(in_planes, in_planes, kernel_size=3, stride=stride, padding=1, bias=False)
    bn   = nn.BatchNorm2d(in_planes)

    if gate is None:
        gate_block = nn.Identity()
    elif gate == 'se':
        gate_block = SEModule(in_planes)
    elif gate == 'eca':
        gate_block = ECA2d(in_planes, k=eca_k)
    elif gate == 'sequential':  # sequential multiply: x * g_se * g_eca   # Sequential does not work. Doesn't reach 35.
        gate_block = nn.Sequential(
            ECA2d(in_planes, k=eca_k),
            SEModule(in_planes),
        )
    elif gate == 'parallel':
        gate_block = SE_ECA_ParallelGate2d(in_planes, r=4, k=eca_k, alpha_init=alpha_init, learn_alpha=learn_alpha)
    else:
        raise ValueError(f"Unknown gate mode: {gate}")

    act  = Hswish(inplace=True)
    pw   = nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=1, padding=0, bias=False)

    return nn.Sequential(conv, bn, gate_block, act, pw)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=False):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = BatchNorm2d(planes, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = BatchNorm2d(planes, momentum=bn_mom)
        self.downsample = downsample
        self.stride = stride
        self.no_relu = no_relu

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual

        if self.no_relu:
            return out
        else:
            return self.relu(out)

class Bottleneck(nn.Module):
    expansion = 2

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=True):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = BatchNorm2d(planes, momentum=bn_mom)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn2 = BatchNorm2d(planes, momentum=bn_mom)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1,
                               bias=False)
        self.bn3 = BatchNorm2d(planes * self.expansion, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.no_relu = no_relu

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        if self.no_relu:
            return out
        else:
            return self.relu(out)

class DAPPM(nn.Module):
    def __init__(self, inplanes, branch_planes, outplanes):
        super(DAPPM, self).__init__()
        self.scale1 = nn.Sequential(nn.AvgPool2d(kernel_size=5, stride=2, padding=2),
                                    BatchNorm2d(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        self.scale2 = nn.Sequential(nn.AvgPool2d(kernel_size=9, stride=4, padding=4),
                                    BatchNorm2d(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        self.scale3 = nn.Sequential(nn.AvgPool2d(kernel_size=17, stride=8, padding=8),
                                    BatchNorm2d(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        # self.scale4 = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)),
        #                             BatchNorm2d(inplanes, momentum=bn_mom),
        #                             nn.ReLU(inplace=True),
        #                             nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
        #                             )
        self.scale0 = nn.Sequential(
                                    BatchNorm2d(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, branch_planes, kernel_size=1, bias=False),
                                    )
        self.process1 = nn.Sequential(
                                    BatchNorm2d(branch_planes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
                                    )
        self.process2 = nn.Sequential(
                                    BatchNorm2d(branch_planes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
                                    )
        self.process3 = nn.Sequential(
                                    BatchNorm2d(branch_planes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
                                    )
        # self.process4 = nn.Sequential(
        #                             BatchNorm2d(branch_planes, momentum=bn_mom),
        #                             nn.ReLU(inplace=True),
        #                             nn.Conv2d(branch_planes, branch_planes, kernel_size=3, padding=1, bias=False),
        #                             )        
        # self.compression = nn.Sequential(
        #                             BatchNorm2d(branch_planes * 4, momentum=bn_mom),
        #                             nn.ReLU(inplace=True),
        #                             nn.Conv2d(branch_planes * 4, outplanes, kernel_size=1, bias=False),
        #                             )
        self.compression = nn.Sequential(
                                    BatchNorm2d(384, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(384, outplanes, kernel_size=1, bias=False),
                                    )
        self.shortcut = nn.Sequential(
                                    BatchNorm2d(inplanes, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(inplanes, outplanes, kernel_size=1, bias=False),
                                    )

    def forward(self, x):

        #x = self.downsample(x)
        width = x.shape[-1]
        height = x.shape[-2]        
        x_list = []

        x_list.append(self.scale0(x))
        x_list.append(self.process1((F.interpolate(self.scale1(x),
                        size=[height, width],
                        mode='bilinear')+x_list[0])))
        x_list.append((self.process2((F.interpolate(self.scale2(x),
                        size=[height, width],
                        mode='bilinear')+x_list[1]))))
        # x_list.append(self.process3((F.interpolate(self.scale3(x),
        #                 size=[height, width],
        #                 mode='bilinear')+x_list[2])))
        # x_list.append(self.process4((F.interpolate(self.scale4(x),
        #                 size=[height, width],
        #                 mode='bilinear')+x_list[3])))
       
        out = self.compression(torch.cat(x_list, 1)) + self.shortcut(x)
        return out 

class segmenthead(nn.Module):

    def __init__(self, inplanes, outplanes, scale_factor=None):
        super(segmenthead, self).__init__()
        self.bn1 = BatchNorm2d(inplanes, momentum=bn_mom)
        self.conv1 = nn.Conv2d(inplanes, outplanes, kernel_size=3, padding=1, bias=False)
        # self.bn2 = BatchNorm2d(interplanes, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)
        # self.conv2 = nn.Conv2d(interplanes, outplanes, kernel_size=1, padding=0, bias=True)
        self.scale_factor = scale_factor

    def forward(self, x):
        
        x = self.conv1(self.relu(self.bn1(x)))
        # out = self.conv2(self.relu(self.bn2(x)))

        if self.scale_factor is not None:
            height = int(x.shape[-2] * self.scale_factor)
            width = int(x.shape[-1] * self.scale_factor)
            out = F.interpolate(x,
                        size=[height, width],
                        mode='bilinear')

        return out

@BACKBONES.register_module()
class DualResNet_23_occ_high_sampling_2spp(nn.Module):
    def __init__(self, layers, initial_planes, planes=64, spp_planes=128, head_planes=128, augment=False):
        super(DualResNet_23_occ_high_sampling_2spp, self).__init__()

        block = BasicBlock
        highres_planes = planes * 2
        self.augment = augment

        # self.conv1 =  nn.Sequential(
        #                   nn.Conv2d(3,planes,kernel_size=3, stride=2, padding=1),
        #                   BatchNorm2d(planes, momentum=bn_mom),
        #                   nn.ReLU(inplace=True),
        #                   nn.Conv2d(planes,planes,kernel_size=3, stride=1, padding=1),
        #                   BatchNorm2d(planes, momentum=bn_mom),
        #                   nn.ReLU(inplace=True),
        #               )

        self.relu = nn.ReLU(inplace=False)
        self.layer1 = self._make_layer(block, initial_planes, planes, layers[0])
        self.layer2 = self._make_layer(block, planes, planes * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, planes * 2, planes * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(block, planes * 4, planes * 8, layers[3], stride=2)

        self.compression3 = nn.Sequential(
                                          nn.Conv2d(planes * 4, highres_planes, kernel_size=1, bias=False),
                                          BatchNorm2d(highres_planes, momentum=bn_mom),
                                          )

        self.compression4 = nn.Sequential(
                                          nn.Conv2d(planes * 8, highres_planes, kernel_size=1, bias=False),
                                          BatchNorm2d(highres_planes, momentum=bn_mom),
                                          )

        self.down3 = nn.Sequential(
                                   nn.Conv2d(highres_planes, planes * 4, kernel_size=3, stride=2, padding=1, bias=False),
                                   BatchNorm2d(planes * 4, momentum=bn_mom),
                                   )

        self.down4 = nn.Sequential(
                                   nn.Conv2d(highres_planes, planes * 4, kernel_size=3, stride=2, padding=1, bias=False),
                                   BatchNorm2d(planes * 4, momentum=bn_mom),
                                   nn.ReLU(inplace=True),
                                   nn.Conv2d(planes * 4, planes * 8, kernel_size=3, stride=2, padding=1, bias=False),
                                   BatchNorm2d(planes * 8, momentum=bn_mom),
                                   )

        self.layer3_ = self._make_layer(block, planes * 2, highres_planes, 2)

        self.layer4_ = self._make_layer(block, highres_planes, highres_planes, 2)

        self.layer5_ = self._make_layer(Bottleneck, highres_planes, highres_planes, 1)

        self.layer5 =  self._make_layer(Bottleneck, planes * 8, planes * 8, 1, stride=2)

        self.spp_high_sampling = DAPPM(planes * 8, spp_planes, planes * 4)

        self.spp = DAPPM(planes * 16, spp_planes, planes * 4)

        if self.augment:
            self.seghead_extra = segmenthead(highres_planes, head_planes, scale_factor=2.0)            

        self.final_layer = segmenthead(planes * 4, head_planes,scale_factor=2.0)


        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


    def _make_layer(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=bn_mom),
            )

        layers = []
        layers.append(block(inplanes, planes, stride, downsample))
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            if i == (blocks-1):
                layers.append(block(inplanes, planes, stride=1, no_relu=True))
            else:
                layers.append(block(inplanes, planes, stride=1, no_relu=False))

        return nn.Sequential(*layers)


    def forward(self, x):

        width_output = x.shape[-1] // 2
        height_output = x.shape[-2] // 2
        layers = []
        # import pdb;pdb.set_trace()
        # x = self.conv1(x)

        x = self.layer1(x) #torch.Size([1, 64, 200, 200])
        layers.append(x)

        x = self.layer2(self.relu(x)) #torch.Size([1, 128, 100, 100]) 上1
        layers.append(x)
        # 从这里之后所有的x_都是上，x是下
        x = self.layer3(self.relu(x)) # torch.Size([1, 256, 50, 50]) 下1
        layers.append(x)
        x_ = self.layer3_(self.relu(layers[1])) # torch.Size([1, 128, 100, 100]) 上2

        x = x + self.down3(self.relu(x_)) # torch.Size([1, 256, 50, 50]) 下1 变体
        x_ = x_ + F.interpolate(
                        self.compression3(self.relu(layers[2])),
                        size=[height_output, width_output],
                        mode='bilinear') # torch.Size([1, 128, 100, 100]) 上3
        
        if self.augment:
            temp = self.seghead_extra(x_)

        x = self.layer4(self.relu(x)) # torch.Size([1, 512, 25, 25]) 下2
        layers.append(x)
        x_ = self.layer4_(self.relu(x_))

        x = x + self.down4(self.relu(x_)) # torch.Size([1, 512, 25, 25])
        x_ = x_ + F.interpolate(
                        self.compression4(self.relu(layers[3])),
                        size=[height_output, width_output],
                        mode='bilinear') # torch.Size([1, 128, 100, 100])

        x_ = self.layer5_(self.relu(x_))

        x = F.interpolate(
            self.spp_high_sampling(x), # torch.Size([1, 256, 100, 100]) 
            size=[height_output, width_output],
            mode='bilinear')
    
        # x = F.interpolate(
        #                 self.spp(self.layer5(self.relu(x))), # torch.Size([1, 1024, 13, 13]) 下3
        #                 size=[height_output, width_output],
        #                 mode='bilinear')

        x_ = self.final_layer(x + x_)
        
        shape = x_.shape[-1]
        if shape != 200:
            x_ = F.interpolate(x_, size=[200, 200], mode='bilinear')
            temp = F.interpolate(temp, size=[200, 200], mode='bilinear')

        if self.augment:
            return torch.cat([x_,temp],dim=1)
        
        return x_

        # if self.augment: 
        #     x_extra = self.seghead_extra(temp)
        #     return [x_, x_extra]
        # else:
        #     return x_      

@BACKBONES.register_module()
class DualResNet_23_occ_high_sampling_2spp_dilation(nn.Module):
    def __init__(self, layers, initial_planes, planes=64, spp_planes=128, head_planes=128, augment=False):
        super(DualResNet_23_occ_high_sampling_2spp_dilation, self).__init__()

        block = BasicBlock
        highres_planes = planes * 2
        self.augment = augment

        # self.conv1 =  nn.Sequential(
        #                   nn.Conv2d(3,planes,kernel_size=3, stride=2, padding=1),
        #                   BatchNorm2d(planes, momentum=bn_mom),
        #                   nn.ReLU(inplace=True),
        #                   nn.Conv2d(planes,planes,kernel_size=3, stride=1, padding=1),
        #                   BatchNorm2d(planes, momentum=bn_mom),
        #                   nn.ReLU(inplace=True),
        #               )

        self.relu = nn.ReLU(inplace=False)
        self.layer1 = self._make_layer(block, initial_planes, planes, layers[0])
        self.layer2 = self._make_layer(block, planes, planes * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, planes * 2, planes * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(block, planes * 4, planes * 8, layers[3], stride=2)

        self.compression3 = nn.Sequential(
                                          nn.Conv2d(planes * 4, highres_planes, kernel_size=1, bias=False),
                                          BatchNorm2d(highres_planes, momentum=bn_mom),
                                          )

        self.compression4 = nn.Sequential(
                                          nn.Conv2d(planes * 8, highres_planes, kernel_size=1, bias=False),
                                          BatchNorm2d(highres_planes, momentum=bn_mom),
                                          )

        self.down3 = nn.Sequential(
                                   nn.Conv2d(highres_planes, planes * 4, kernel_size=3, stride=2, padding=1, bias=False),
                                   BatchNorm2d(planes * 4, momentum=bn_mom),
                                   )

        self.down4 = nn.Sequential(
                                   nn.Conv2d(highres_planes, planes * 4, kernel_size=3, stride=2, padding=1, bias=False),
                                   BatchNorm2d(planes * 4, momentum=bn_mom),
                                   nn.ReLU(inplace=True),
                                   nn.Conv2d(planes * 4, planes * 8, kernel_size=3, stride=2, padding=1, bias=False),
                                   BatchNorm2d(planes * 8, momentum=bn_mom),
                                   )

        self.layer3_ = self._make_layer(block, planes * 2, highres_planes, 2)

        self.layer4_ = self._make_layer(block, highres_planes, highres_planes, 2)

        self.layer5_ = self._make_layer(Bottleneck, highres_planes, highres_planes, 1)

        self.layer5 =  self._make_layer(Bottleneck, planes * 8, planes * 8, 1, stride=2)

        self.spp_high_sampling = DAPPM(planes * 8, spp_planes, planes * 4)

        self.spp = DAPPM(planes * 16, spp_planes, planes * 4)

        if self.augment:
            self.seghead_extra = segmenthead(highres_planes, head_planes, scale_factor=2.0)            

        self.final_layer = segmenthead(planes * 4, head_planes,scale_factor=2.0)


        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


    def _make_layer(self, block, inplanes, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=bn_mom),
            )

        layers = []
        layers.append(block(inplanes, planes, stride, downsample))
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            if i == (blocks-1):
                layers.append(block(inplanes, planes, stride=1, no_relu=True))
            else:
                layers.append(block(inplanes, planes, stride=1, no_relu=False))

        return nn.Sequential(*layers)


    def forward(self, x):

        width_output = x.shape[-1] // 2
        height_output = x.shape[-2] // 2
        layers = []
        # import pdb;pdb.set_trace()
        # x = self.conv1(x)

        x = self.layer1(x) #torch.Size([1, 64, 200, 200])
        layers.append(x)

        x = self.layer2(self.relu(x)) #torch.Size([1, 128, 100, 100]) 上1
        layers.append(x)
        # 从这里之后所有的x_都是上，x是下
        x = self.layer3(self.relu(x)) # torch.Size([1, 256, 50, 50]) 下1
        layers.append(x)
        x_ = self.layer3_(self.relu(layers[1])) # torch.Size([1, 128, 100, 100]) 上2

        x = x + self.down3(self.relu(x_)) # torch.Size([1, 256, 50, 50]) 下1 变体
        x_ = x_ + F.interpolate(
                        self.compression3(self.relu(layers[2])),
                        size=[height_output, width_output],
                        mode='bilinear') # torch.Size([1, 128, 100, 100]) 上3
        
        if self.augment:
            temp = self.seghead_extra(x_)

        x = self.layer4(self.relu(x)) # torch.Size([1, 512, 25, 25]) 下2
        layers.append(x)
        x_ = self.layer4_(self.relu(x_))

        x = x + self.down4(self.relu(x_)) # torch.Size([1, 512, 25, 25])
        x_ = x_ + F.interpolate(
                        self.compression4(self.relu(layers[3])),
                        size=[height_output, width_output],
                        mode='bilinear') # torch.Size([1, 128, 100, 100])

        x_ = self.layer5_(self.relu(x_))  # torch.Size([1, 128, 100, 100])

        x = F.interpolate(
            self.spp_high_sampling(x), # torch.Size([1, 256, 100, 100]) 
            size=[height_output, width_output],
            mode='bilinear')
    
        # x = F.interpolate(
        #                 self.spp(self.layer5(self.relu(x))), # torch.Size([1, 1024, 13, 13]) 下3
        #                 size=[height_output, width_output],
        #                 mode='bilinear')

        x_ = self.final_layer(x + x_)
        
        shape = x_.shape[-1]
        if shape != 200:
            x_ = F.interpolate(x_, size=[200, 200], mode='bilinear')
            temp = F.interpolate(temp, size=[200, 200], mode='bilinear')

        if self.augment:
            return torch.cat([x_,temp],dim=1)
        
        return x_

        # if self.augment: 
        #     x_extra = self.seghead_extra(temp)
        #     return [x_, x_extra]
        # else:
        #     return x_      
        
    
def DualResNet_imagenet(pretrained=False):
    model = DualResNet_23_occ(layers=[2, 2, 2, 2], planes=128, spp_planes=128, head_planes=256, augment=False)
    # if pretrained:
    #     checkpoint = torch.load('/home/user1/hyd/HRNet/' + "DDRNet23_imagenet.pth", map_location='cpu') 
    #     '''      
    #     new_state_dict = OrderedDict()
    #     for k, v in checkpoint['state_dict'].items():
    #         name = k[7:]  
    #         new_state_dict[name] = v
    #     #model_dict.update(new_state_dict)
    #     #model.load_state_dict(model_dict)
    #     '''
    #     model.load_state_dict(new_state_dict, strict = False)
    
    return model

def get_seg_model():

    model = DualResNet_imagenet(pretrained=False)
    return model


if __name__ == '__main__':
    # from thop import profile
    inputs = torch.zeros(1,128,200,200)
    model = get_seg_model()
    res = model(inputs)
    print(res.shape)
    # flops, params = profile(model, inputs=(inputs,))
    # print(flops,params)
