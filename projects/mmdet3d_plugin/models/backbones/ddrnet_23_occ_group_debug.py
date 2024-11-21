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

    
class Identity(nn.Module):
    def __init__(self, channel=1):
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
            SELayer(exp),
            nlin_layer(inplace=True),
            # pw-linear
            nn.Conv2d(exp, oup, 1, 1, 0, bias=False),
            BatchNorm2d(oup),
            
            )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)
        


def conv3x3(in_planes, out_planes, stride=1,height_classes=1,senet=True,nl='RE'):
    """3x3 convolution with padding"""
    if nl == 'RE':
        nlin_layer = nn.ReLU # or ReLU6
    elif nl == 'HS':
        nlin_layer = Hswish
    else:
        raise NotImplementedError
    if senet:
        SELayer = SEModule
    else:
        SELayer = Identity 
    res = nn.Sequential(
            nn.Conv2d(in_planes, in_planes, 3, stride, padding=1, groups=height_classes, bias=False),
            BatchNorm2d(in_planes),
            SELayer(in_planes),
            nlin_layer(inplace=True),
            # pw-linear
            # nn.Conv2d(in_planes, out_planes, 1, 1, 0, bias=False),
            )
    return res
    # return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
    #                  padding=1, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=False,height_classes=1,senet=True,nl='RE'):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride,height_classes=height_classes,senet=senet,nl=nl)
        self.bn1 = BatchNorm2d(planes, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes,height_classes=height_classes,senet=senet,nl=nl)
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

    def __init__(self, inplanes, planes, stride=1, downsample=None, no_relu=True,height_classes= 1,senet='True',nl='RE'):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = BatchNorm2d(planes, momentum=bn_mom)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, groups=height_classes,bias=False)
        if nl == 'RE':
            self.nlin_layer = nn.ReLU() # or ReLU6
        elif nl == 'HS':
            self.nlin_layer = Hswish(inplace=True)
        else:
            raise NotImplementedError
        if senet:
            self.semodule = SEModule(planes)
        else:
            self.semodule = Identity(planes)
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
        out = self.semodule(out)
        out = self.nlin_layer(out)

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

    def __init__(self, inplanes, outplanes, scale_factor=None,height_classes=1,senet=True,nl='RE'):
        super(segmenthead, self).__init__()
        self.bn1 = BatchNorm2d(inplanes, momentum=bn_mom)
        self.conv1 = nn.Conv2d(inplanes, outplanes, kernel_size=3, padding=1,groups=height_classes, bias=False)
        # self.bn2 = BatchNorm2d(interplanes, momentum=bn_mom)
        self.relu = nn.ReLU(inplace=True)
        # self.conv2 = nn.Conv2d(interplanes, outplanes, kernel_size=1, padding=0, bias=True)
        self.scale_factor = scale_factor
        if nl == 'RE':
            self.nlin_layer = nn.ReLU() # or ReLU6
        elif nl == 'HS':
            self.nlin_layer = Hswish(inplace=True)
        else:
            raise NotImplementedError
        if senet:
            self.semodule = SEModule(outplanes)
        else:
            self.semodule = Identity(outplanes)
        
        # self.semodule = SEModule(outplanes)
        # self.hswish = Hswish(inplace=True)
        self.bn2 = BatchNorm2d(outplanes, momentum=bn_mom)
        self.conv2 = nn.Conv2d(outplanes, outplanes, kernel_size=1,
                               bias=False)
        # self.bn3 = BatchNorm2d(planes * self.expansion, momentum=bn_mom)

    def forward(self, x):
        
        x = self.conv1(self.relu(self.bn1(x)))
        x = self.nlin_layer(self.semodule(self.bn2(x)))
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
class DualResNet_23_occ_group_debug(nn.Module):
    def __init__(self, layers, planes=64, spp_planes=128, head_planes=128,height_classes=1, augment=False,senet=True,nl='RE'):
        super(DualResNet_23_occ_group_debug, self).__init__()
        block = BasicBlock
        highres_planes = planes * 2
        self.augment = augment
        self.height_classes = height_classes
        
        # if nl == 'RE':
        #     self.nlin_layer = nn.ReLU() # or ReLU6
        # elif nl == 'HS':
        #     self.nlin_layer = Hswish(inplace=True)
        # else:
        #     raise NotImplementedError
        if senet:
            self.semodule = SEModule
        else:
            self.semodule = Identity

        self.relu = nn.ReLU(inplace=False)
        self.layer1 = self._make_layer(block, planes, planes, layers[0],senet=senet,nl=nl)
        self.layer2 = self._make_layer(block, planes, planes * 2, layers[1], stride=2,senet=senet,nl=nl)
        self.layer3 = self._make_layer(block, planes * 2, planes * 4, layers[2], stride=2,senet=senet,nl=nl)
        self.layer4 = self._make_layer(block, planes * 4, planes * 8, layers[3], stride=2,senet=senet,nl=nl)

        self.compression3 = nn.Sequential(
                                          nn.Conv2d(planes * 4, highres_planes, kernel_size=1, bias=False),
                                          BatchNorm2d(highres_planes, momentum=bn_mom),
                                          )

        self.compression4 = nn.Sequential(
                                          nn.Conv2d(planes * 8, highres_planes, kernel_size=1, bias=False),
                                          BatchNorm2d(highres_planes, momentum=bn_mom),
                                          )

        self.down3 = nn.Sequential(
                                   nn.Conv2d(highres_planes, planes * 4, kernel_size=3, stride=2, padding=1,groups=self.height_classes, bias=False),
                                   BatchNorm2d(planes * 4, momentum=bn_mom),
                                   self.semodule(planes * 4),
                                   nn.ReLU(inplace=True),
                                   nn.Conv2d(planes * 4, planes * 4, 1, 1, 0, bias=False),
                                   BatchNorm2d(planes * 4, momentum=bn_mom),
                                   )

        self.down4 = nn.Sequential(
                                   nn.Conv2d(highres_planes, planes * 4, kernel_size=3, stride=2, padding=1, groups=self.height_classes,bias=False),
                                   BatchNorm2d(planes * 4, momentum=bn_mom),
                                   self.semodule(planes * 4),
                                   nn.ReLU(inplace=True),
                                   nn.Conv2d(planes * 4, planes * 4, 1, 1, 0, bias=False),
                                   BatchNorm2d(planes * 4, momentum=bn_mom),
                                   nn.ReLU(inplace=True),
                                   
                                   nn.Conv2d(planes * 4, planes * 8, kernel_size=3, stride=2, padding=1, groups=self.height_classes,bias=False),
                                   BatchNorm2d(planes * 8, momentum=bn_mom),
                                   self.semodule(planes * 8),
                                   nn.ReLU(inplace=True),
                                   nn.Conv2d(planes * 8, planes * 8, 1, 1, 0, bias=False),
                                   BatchNorm2d(planes * 8, momentum=bn_mom),
                                   )

        self.layer3_ = self._make_layer(block, planes * 2, highres_planes, 2,senet=senet,nl=nl)

        self.layer4_ = self._make_layer(block, highres_planes, highres_planes, 2,senet=senet,nl=nl)

        self.layer5_ = self._make_layer(Bottleneck, highres_planes, highres_planes, 1,senet=senet,nl=nl)

        self.layer5 =  self._make_layer(Bottleneck, planes * 8, planes * 8, 1, stride=2,senet=senet,nl=nl)

        self.spp = DAPPM(planes * 16, spp_planes, planes * 4)

        if self.augment:
            self.seghead_extra = segmenthead(highres_planes, head_planes, scale_factor=2.0,height_classes=self.height_classes,senet=senet,nl=nl)            

        self.final_layer = segmenthead(planes * 4, head_planes,scale_factor=2.0,height_classes=self.height_classes,senet=senet,nl=nl)


        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


    def _make_layer(self, block, inplanes, planes, blocks, stride=1,senet=True,nl='RE'):
        downsample = None
        if stride != 1 or inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion, momentum=bn_mom),
            )

        layers = []
        layers.append(block(inplanes, planes, stride, downsample, height_classes=self.height_classes,senet=senet,nl=nl))
        inplanes = planes * block.expansion
        for i in range(1, blocks):
            if i == (blocks-1):
                layers.append(block(inplanes, planes, stride=1, no_relu=True, height_classes=self.height_classes,senet=senet,nl=nl))
            else:
                layers.append(block(inplanes, planes, stride=1, no_relu=False, height_classes=self.height_classes,senet=senet,nl=nl))

        return nn.Sequential(*layers)


    def forward(self, x):

        width_output = x.shape[-1] // 2
        height_output = x.shape[-2] // 2
        layers = []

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
            temp = x_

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
        
        return x_

        # if self.augment: 
        #     x_extra = self.seghead_extra(temp)
        #     return [x_, x_extra]
        # else:
        #     return x_      

def DualResNet_imagenet(pretrained=False):
    model = DualResNet_23_occ_group_debug([2, 2, 2, 2], planes=128, spp_planes=128, head_planes=256,height_classes=4, augment=False,senet=True,nl='RE')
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
    planes = 128
    inputs = torch.zeros(1,planes,200,200)
    height_class = 4
    model = DualResNet_23_occ_group_debug([2, 2, 2, 2], planes=planes, spp_planes=128, head_planes=256,height_classes=height_class, augment=False,senet=True,nl='RE')
    # model = get_seg_model()
    res = model(inputs)
    print(res.shape)
    flops, params = profile(model, inputs=(inputs,))
    print(flops/1e9,params)
