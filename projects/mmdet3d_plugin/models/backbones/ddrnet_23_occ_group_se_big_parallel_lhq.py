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


class SEModule_channel(nn.Module):
    def __init__(self, channel, reduction=4, groups=4):
        super(SEModule_channel, self).__init__()
        self.groups = groups
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # 全局池化
        self.fc = nn.Sequential(
            nn.Linear(channel // groups * 2, (channel // groups) // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear((channel // groups) // reduction, channel // groups * 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()  # (4, 256, 200, 200)

        # Step 1: 将通道拆分为 groups，形成 (b, groups, c_per_group, h, w)
        x_split = x.view(b, self.groups, c // self.groups, h, w)  # (4, 4, 64, 200, 200)

        # Step 2: 对每个 group 单独做 global avg pool + fc
        # 合并 batch 和 group 维度，方便统一操作
        x_split = x_split.view(b * self.groups, c // self.groups, h, w)  # (16, 64, 200, 200)

        # Squeeze
        y = self.avg_pool(x_split)  # (16, 64, 1, 1)
        y = y.view(b * self.groups, c // self.groups)  # (16, 64)

        # Excitation
        weights = self.fc(y)  # (16, 64)

        # Reshape 回到 (b, groups, c_per_group, 1, 1)
        weights = weights.view(b, self.groups, c // self.groups, 1, 1)

        # Step 3: Expand 到与原始 x 形状一致
        weights = weights.expand(-1, -1, -1, h, w).contiguous().view(b, c, h, w)

        return weights
    
class HeightAttention(nn.Module):
    def __init__(self, in_channels, hidden_dim=16):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv3d(in_channels, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_dim, 1, kernel_size=1)  # 输出 (B, 1, H, W, Z)
        )
    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        # Step 1: 获取 attention logits
        x = x.view(B, C, H, W, 1)
        attn_logits = self.attn(x)  # (B, 1, H, W, Z)
        # Step 2: 在 Z 维度做 softmax
        attn_weights = F.softmax(attn_logits, dim=-1)  # (B, 1, H, W, Z)
        # Step 3: 融合原始特征（广播乘法后对 Z 聚合）
        fused = x * attn_weights  # (B, C, H, W)
        return fused, attn_weights


    
class Identity(nn.Module):
    def __init__(self, channel):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


class MobileBottleneck(nn.Module):
    def __init__(self, inp, oup, kernel, stride, exp, se=False, nl='RE'):
        super(MobileBottleneck, self).__init__()
        assert stride in [1, 2]
        assert kernel in [3, 5]
        padding = (kernel - 1) // 2
        self.use_res_connect = stride == 1 and inp == oup

        conv_layer = nn.Conv2d
        norm_layer = nn.BatchNorm2d
        if nl == 'RE':
            nlin_layer = nn.ReLU # or ReLU6
        elif nl == 'HS':
            nlin_layer = Hswish
        else:
            raise NotImplementedError
        if se:
            SELayer = SEModule
        else:
            SELayer = Identity

        self.conv = nn.Sequential(
            # pw
            # conv_layer(inp, exp, 1, 1, 0, bias=False),
            # norm_layer(exp),
            # nlin_layer(inplace=True),
            # dw
            
            # conv_layer(exp, exp, kernel, stride, padding, groups=exp, bias=False),
            # norm_layer(exp),
            # SELayer(exp),
            # nlin_layer(inplace=True),
            # # pw-linear
            # conv_layer(exp, oup, 1, 1, 0, bias=False),
            # norm_layer(oup),
            # channel
            nn.Conv2d(exp, exp, kernel, stride, padding, groups=exp, bias=False),
            BatchNorm2d(exp),
            # SELayer(exp),
            nlin_layer(inplace=True),
            # pw-linear
            nn.Conv2d(exp, oup, 1, 1, 0, bias=False),
            BatchNorm2d(oup),            
            )
        
        self.parallel_se = SELayer(exp)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

def conv3x3(in_planes, out_planes, stride=1,height_classes=1):
    """3x3 convolution with padding"""
    res = nn.Sequential(
            nn.Conv2d(in_planes, in_planes, 3, stride, padding=1, groups=height_classes, bias=False),
            BatchNorm2d(in_planes),
            SEModule(in_planes),
            Hswish(inplace=True),
            # pw-linear
            nn.Conv2d(in_planes, out_planes, 1, 1, 0, bias=False),
            )
    return res
    # return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
    #                  padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=False,height_classes=1):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride,height_classes=height_classes)
        self.bn1 = BatchNorm2d(planes, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes,height_classes=height_classes)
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

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=True,height_classes= 1):
        super(Bottleneck, self).__init__()
        # self.conv2 = nn.Conv2d(in_planes, in_planes, 3, stride, padding=1, groups=height_classes, bias=False)
            # SEModule(in_planes),
            # Hswish(inplace=True),
            # # pw-linear
            # nn.Conv2d(in_planes, out_planes, 1, 1, 0, bias=False),
        
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = BatchNorm2d(planes, momentum=bn_mom)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, groups=height_classes,bias=False)
        self.semodule = SEModule(planes)
        self.hswish = Hswish(inplace=True)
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
        self.compression = nn.Sequential(
                                    BatchNorm2d(branch_planes * 4, momentum=bn_mom),
                                    nn.ReLU(inplace=True),
                                    nn.Conv2d(branch_planes * 4, outplanes, kernel_size=1, bias=False),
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
        x_list.append(self.process3((F.interpolate(self.scale3(x),
                        size=[height, width],
                        mode='bilinear')+x_list[2])))
        # x_list.append(self.process4((F.interpolate(self.scale4(x),
        #                 size=[height, width],
        #                 mode='bilinear')+x_list[3])))
       
        out = self.compression(torch.cat(x_list, 1)) + self.shortcut(x)
        return out 

class segmenthead(nn.Module):

    def __init__(self, inplanes, outplanes, scale_factor=None,height_classes=1):
        super(segmenthead, self).__init__()
        self.bn1 = BatchNorm2d(inplanes, momentum=bn_mom)
        self.conv1 = nn.Conv2d(inplanes, outplanes, kernel_size=3, padding=1,groups=height_classes, bias=False)
        # self.bn2 = BatchNorm2d(interplanes, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)
        # self.conv2 = nn.Conv2d(interplanes, outplanes, kernel_size=1, padding=0, bias=True)
        self.scale_factor = scale_factor
        self.semodule = SEModule(outplanes)
        self.hswish = Hswish(inplace=True)
        self.bn2 = BatchNorm2d(outplanes, momentum=bn_mom)
        self.conv2 = nn.Conv2d(outplanes, outplanes, kernel_size=1,
                               bias=False)
        # self.bn3 = BatchNorm2d(planes * self.expansion, momentum=bn_mom)

    def forward(self, x):
        
        x = self.conv1(self.relu(self.bn1(x)))
        x = self.hswish(self.semodule(self.bn2(x)))
        x = self.conv2(x)
        # out = self.conv2(self.relu(self.bn2(x)))

        if self.scale_factor is not None:
            height = int(x.shape[-2] * self.scale_factor)
            width = int(x.shape[-1] * self.scale_factor)
            out = F.interpolate(x,
                        size=[height, width],
                        mode='bilinear')

        return out

@BACKBONES.register_module()
class DualResNet_23_occ_group_se_big_parallel_lhq(nn.Module):
    def __init__(self, layers, inplanes=64, spp_planes=128, head_planes=128,height_classes=1, augment=False,input_down = 1):
        super(DualResNet_23_occ_group_se_big_parallel_lhq, self).__init__()
        block = BasicBlock
        planes = inplanes // input_down
        highres_planes = planes * 2
        self.augment = augment
        self.height_classes = height_classes
        self.down_conv = nn.Sequential(
                                          nn.Conv2d(inplanes,int(inplanes*0.75),kernel_size=3, stride=1, padding=1),
                                          BatchNorm2d(int(inplanes*0.75), momentum=bn_mom),
                                          nn.ReLU(inplace=True),
                                          nn.Conv2d(int(inplanes*0.75), planes, kernel_size=1, bias=False),
                                          BatchNorm2d(planes, momentum=bn_mom),
                                          nn.ReLU(inplace=True)
                                          )

        self.relu = nn.ReLU(inplace=False)
        self.layer1 = self._make_layer(block, planes, planes, layers[0])
        self.layer2 = self._make_layer(block, planes, planes * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, planes * 2, planes * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(block, planes * 4, planes * 8, layers[3], stride=2)

        self.compression3 = nn.Sequential(
                                          nn.Conv2d(planes * 4, highres_planes, kernel_size=1, bias=False),
                                          BatchNorm2d(highres_planes, momentum=bn_mom),
                                          nn.ReLU(inplace=True),
                                          )

        self.compression4 = nn.Sequential(
                                          nn.Conv2d(planes * 8, highres_planes, kernel_size=1, bias=False),
                                          BatchNorm2d(highres_planes, momentum=bn_mom),
                                          )

        self.down3 = nn.Sequential(
                                   nn.Conv2d(highres_planes, planes * 4, kernel_size=3, stride=2, padding=1,groups=self.height_classes, bias=False),
                                #    BatchNorm2d(planes * 4, momentum=bn_mom),
                                #    SEModule(planes * 4),
                                #    nn.ReLU(inplace=True),
                                #    nn.Conv2d(planes * 4, planes * 4, 1, 1, 0, bias=False),
                                   BatchNorm2d(planes * 4, momentum=bn_mom),
                                   )

        self.down4 = nn.Sequential(
                                   nn.Conv2d(highres_planes, planes * 4, kernel_size=3, stride=2, padding=1, groups=self.height_classes,bias=False),
                                #    BatchNorm2d(planes * 4, momentum=bn_mom),
                                #    SEModule(planes * 4),
                                #    nn.ReLU(inplace=True),
                                #    nn.Conv2d(planes * 4, planes * 4, 1, 1, 0, bias=False),
                                   BatchNorm2d(planes * 4, momentum=bn_mom),
                                   nn.ReLU(inplace=True),

                                   nn.Conv2d(planes * 4, planes * 8, kernel_size=3, stride=2, padding=1, groups=self.height_classes,bias=False),
                                #    BatchNorm2d(planes * 8, momentum=bn_mom),
                                #    SEModule(planes * 8),
                                #    nn.ReLU(inplace=True),
                                #    nn.Conv2d(planes * 8, planes * 8, 1, 1, 0, bias=False),
                                   BatchNorm2d(planes * 8, momentum=bn_mom),
                                   )

        self.layer3_ = self._make_layer(block, planes * 2, highres_planes, 2)

        self.layer4_ = self._make_layer(block, highres_planes, highres_planes, 2)

        self.layer5_ = self._make_layer(Bottleneck, highres_planes, highres_planes, 1)

        self.layer5 =  self._make_layer(Bottleneck, planes * 8, planes * 8, 1, stride=2)

        self.spp = DAPPM(planes * 16, spp_planes, planes * 4)

        self.big_parallel_se = nn.Sequential(
                                        BatchNorm2d(planes, momentum=bn_mom),
                                        SEModule(planes),
                                        nn.ReLU(inplace=True),
                                        nn.Conv2d(planes, planes * 2, kernel_size=1, bias=False),  # 升维到 256
                                        nn.BatchNorm2d(planes * 2, momentum=bn_mom),
                                        nn.ReLU(inplace=True)
                                    )
        
        self.channel_parallel_se = SEModule_channel(planes)
        
        self.height_attention = HeightAttention(planes * 2)

        
        # 后面的可选的u-net形式的paralle se
        self.parallel_se1 = nn.Sequential(
                                    BatchNorm2d(planes * 8, momentum=bn_mom),
                                    SEModule(planes * 8),
                                    nn.ReLU(inplace=True),
                                    )
        
        self.parallel_se3 = nn.Sequential(
                                    BatchNorm2d(planes * 8, momentum=bn_mom),
                                    SEModule(planes * 8),
                                    nn.ReLU(inplace=True),
                                    )

        if self.augment:
            self.seghead_extra = segmenthead(highres_planes, head_planes, scale_factor=2.0, height_classes=self.height_classes)            

        self.final_layer = segmenthead(planes * 4, head_planes,scale_factor=2.0, height_classes=self.height_classes)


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
        layers.append(block(inplanes, planes, stride, downsample, height_classes=self.height_classes))
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            if i == (blocks-1):
                layers.append(block(inplanes, planes, stride=1, no_relu=True, height_classes=self.height_classes))
            else:
                layers.append(block(inplanes, planes, stride=1, no_relu=False, height_classes=self.height_classes))

        return nn.Sequential(*layers)


    def forward(self, x):

        width_output = x.shape[-1] // 2
        height_output = x.shape[-2] // 2
        layers = []

        # _, height_attn_weights = self.height_attention(x)
        separate_parallel_weights = self.channel_parallel_se(x)

        x = self.down_conv(x) # 4, 128, 200, 200
        # x = self.conv1(x)

        # big_parallel_x = self.big_parallel_se(x)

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
                        self.spp(self.layer5(self.relu(x))), # torch.Size([1, 1024, 13, 13]) 下3
                        size=[height_output, width_output],
                        mode='bilinear')

        x_ = self.final_layer(x + x_)
        
        # x_ = x_ + big_parallel_x

        # x_ = x_ * height_attn_weights.squeeze(-1)

        x_ = x_ * separate_parallel_weights

        if self.augment:
            return torch.cat([x_,temp],dim=1)
        
        return x_

        # if self.augment: 
        #     x_extra = self.seghead_extra(temp)
        #     return [x_, x_extra]
        # else:
        #     return x_      

def DualResNet_imagenet(pretrained=False):
    model = DualResNet_23_occ_group_se_big_parallel_lhq([2, 2, 2, 2], inplanes=256, spp_planes=128, head_planes=256,height_classes=4, augment=True,input_down=2)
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
    from thop import profile
    inputs = torch.zeros(1,256,200,200)
    model = get_seg_model()
    res= model(inputs)
    print(res.shape)
    flops, params = profile(model, inputs=(inputs,))
    print(flops/1e9,params)
