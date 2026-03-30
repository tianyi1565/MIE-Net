import argparse
import math
import torch
import torch.nn as nn
from torch.nn import init
from torchvision import models
from torch.autograd import Variable
from torch.nn import functional as F
import numpy as np
import timm
import cv2
import matplotlib.pyplot as plt
import torch.nn.functional as F
#from sklearn.cluster import KMeans
from torch.nn.functional import cosine_similarity
import itertools

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    # print(classname)
    if classname.find('Conv') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in') # For old pytorch, you may use kaiming_normal.
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_out')
        init.constant_(m.bias.data, 0.0)
    elif classname.find('BatchNorm1d') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)

def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        init.normal_(m.weight.data, std=0.001)
        init.constant_(m.bias.data, 0.0)

def fix_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace=True

class LinearBlock(nn.Module):
    def __init__(self, input_dim, num_bottleneck=512):
        super(LinearBlock, self).__init__()
        self.Linear = nn.Linear(input_dim, num_bottleneck)
        init.kaiming_normal_(self.Linear.weight.data, a=0, mode='fan_out')
        init.constant_(self.Linear.bias.data, 0.0) 

    def forward(self, x):
        x = self.Linear(x)
        return x

class ClassBlock(nn.Module):
    def __init__(self, input_dim, class_num, droprate, relu=False, bnorm=True, num_bottleneck=1024, linear=True, mid_dim=256):
        super(ClassBlock, self).__init__()
        add_block = []
        if linear:
           add_block += [nn.Linear(input_dim, num_bottleneck)]
        else:
           num_bottleneck = input_dim
        if bnorm:
            add_block += [nn.BatchNorm1d(num_bottleneck)]
        if relu:
            add_block += [nn.LeakyReLU(0.1)]
        # if droprate > 0:
        #     add_block += [nn.Dropout(p=droprate)]
        add_block = nn.Sequential(*add_block)
        add_block.apply(weights_init_kaiming)

        classifier = []
        if droprate>0:
           classifier += [nn.Dropout(p=droprate)]
        classifier += [nn.Linear(num_bottleneck, class_num)]
        # if droprate>0:
        #     classifier += [nn.Dropout(0.5)]
        classifier = nn.Sequential(*classifier)
        classifier.apply(weights_init_classifier)

        self.add_block = add_block
        self.classifier = classifier
    def forward(self, x):
        part = []
        x = self.add_block(x)
        if self.training:
           x1 = self.classifier(x)
           part.append(x1)
           part.append(x)
        else:
            part = x
        return part

class fuse_Block(nn.Module):
    def __init__(self, input_dim,  num_bottleneck):
        super(fuse_Block, self).__init__()
        add_block = []
        add_block += [nn.Linear(2048, 1024)]
        add_block += [nn.BatchNorm1d(1024)]
        # add_block += [nn.Dropout(0.5)]
        add_block = nn.Sequential(*add_block)
        add_block.apply(weights_init_kaiming)

        self.add_block = add_block

    def forward(self, x):
        x = self.add_block(x)
        return x

def kernel_size(in_channel):
    """Compute kernel size for one dimension convolution in eca-net"""
    k = int((math.log2(in_channel) + 1) // 2)  # parameters from ECA-net
    if k % 2 == 0:
        return k + 1
    else:
        return k
class TFAM(nn.Module):
    """Fuse two feature into one feature."""
 
    def __init__(self, in_channel):
        super().__init__()
 
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.k = kernel_size(in_channel)
        self.channel_conv1 = nn.Conv1d(4, 1, kernel_size=self.k, padding=self.k // 2)
        self.channel_conv2 = nn.Conv1d(4, 1, kernel_size=self.k, padding=self.k // 2)
        self.spatial_conv1 = nn.Conv2d(4, 1, kernel_size=7, padding=3)
        self.spatial_conv2 = nn.Conv2d(4, 1, kernel_size=7, padding=3)
        self.softmax = nn.Softmax(0)
 
    def forward(self, t1, t2, log=None, module_name=None,
                img_name=None):
        # channel part
        t1_channel_avg_pool = self.avg_pool(t1)  # b,c,1,1
        t1_channel_max_pool = self.max_pool(t1)  # b,c,1,1
        t2_channel_avg_pool = self.avg_pool(t2)  # b,c,1,1
        t2_channel_max_pool = self.max_pool(t2)  # b,c,1,1
 
        channel_pool = torch.cat([t1_channel_avg_pool, t1_channel_max_pool,
                                  t2_channel_avg_pool, t2_channel_max_pool],
                                 dim=2).squeeze(-1).transpose(1, 2)  # b,4,c
        t1_channel_attention = self.channel_conv1(channel_pool)  # b,1,c
        t2_channel_attention = self.channel_conv2(channel_pool)  # b,1,c
        channel_stack = torch.stack([t1_channel_attention, t2_channel_attention],
                                    dim=0)  # 2,b,1,c
        channel_stack = self.softmax(channel_stack).transpose(-1, -2).unsqueeze(-1)  # 2,b,c,1,1
 
        # spatial part
        t1_spatial_avg_pool = torch.mean(t1, dim=1, keepdim=True)  # b,1,h,w
        t1_spatial_max_pool = torch.max(t1, dim=1, keepdim=True)[0]  # b,1,h,w
        t2_spatial_avg_pool = torch.mean(t2, dim=1, keepdim=True)  # b,1,h,w
        t2_spatial_max_pool = torch.max(t2, dim=1, keepdim=True)[0]  # b,1,h,w
        spatial_pool = torch.cat([t1_spatial_avg_pool, t1_spatial_max_pool,
                                  t2_spatial_avg_pool, t2_spatial_max_pool], dim=1)  # b,4,h,w
        t1_spatial_attention = self.spatial_conv1(spatial_pool)  # b,1,h,w
        t2_spatial_attention = self.spatial_conv2(spatial_pool)  # b,1,h,w
        spatial_stack = torch.stack([t1_spatial_attention, t2_spatial_attention], dim=0)  # 2,b,1,h,w
        spatial_stack = self.softmax(spatial_stack)  # 2,b,1,h,w
 
        # fusion part, add 1 means residual add
        stack_attention = channel_stack + spatial_stack + 1  # 2,b,c,h,w
        fuse = stack_attention[0] * t1 + stack_attention[1] * t2  # b,c,h,w
 
        return fuse

class fuse_module(nn.Module):
    def __init__(self, input_dim):
        super(fuse_module, self).__init__()
        add_block = []
        add_block += [nn.Conv2d(input_dim, 768, 1, 1, padding=0, bias=True)]
        add_block += [nn.BatchNorm2d(768, momentum=0.1)]
        add_block += [nn.ReLU(inplace=True)]
        add_block += [nn.Conv2d(768, input_dim, 2, 2, padding=0, bias=True)]
        add_block += [nn.Dropout(0.5)]
        add_block += [nn.ReLU(inplace=True)]
        cross_model = TFAM(in_channel=6)
        #add_block += [nn.Linear(2048, 1024)]
        #add_block += [nn.BatchNorm1d(1024)]
        # add_block += [nn.Dropout(0.5)]
        add_block = nn.Sequential(*add_block)
        add_block.apply(weights_init_kaiming)

        self.add_block = add_block
        self.cross_model = cross_model

    def forward(self, x1, x2):
        new_x1 = self.add_block(x1)
        new_x2 = self.add_block(x2)
        fuse_x = self.cross_model(new_x1, new_x2)
        return fuse_x 

# resnet50 backbone
class ft_net_cvusa_LPN(nn.Module):

    def __init__(self, class_num, droprate=0.5, stride=2, init_model=None, pool='avg', block=6, row=True, decouple=False):
        super(ft_net_cvusa_LPN, self).__init__()
        model_ft = models.resnet50(pretrained=True)
        # avg pooling to global pooling
        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1,1)
            model_ft.layer4[0].conv2.stride = (1,1)

        self.pool = pool
        self.model = model_ft
        self.block = block
        self.decouple = decouple
        self.bn = nn.BatchNorm1d(2048, affine=False)
        self.avg = nn.AdaptiveMaxPool2d((1, 1))
        self.avgpool = nn.AdaptiveAvgPool2d((1,block))
        self.maxpool = nn.AdaptiveMaxPool2d((1,block))
        if row:
            self.avgpool = nn.AdaptiveAvgPool2d((block,1))
            self.maxpool = nn.AdaptiveMaxPool2d((block,1))
        if init_model!=None:
            self.model = init_model.model
            self.pool = init_model.pool
            #self.classifier.add_block = init_model.classifier.add_block

    def forward(self, x):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        # print(x.size())
        if self.decouple:
            xf = self.avg(x)
            xf = xf.view(xf.size(0), xf.size(1))
            xf = self.bn(xf)
        if self.pool == 'avg+max':
            x1 = self.avgpool(x)
            x2 = self.maxpool(x)
            x = torch.cat((x1,x2), dim = 1)
            x = x.view(x.size(0), x.size(1), -1)
        elif self.pool == 'avg':
            x = self.avgpool(x)
            # print(x.size())
            x = x.view(x.size(0), x.size(1), -1)
            # print(x)
        elif self.pool == 'max':
            x = self.maxpool(x, pool='max')
            x = x.view(x.size(0), x.size(1), -1)
        #x = self.classifier(x)
        if self.decouple:
            return [x, xf]
        else:
            return x

class ft_net_cvusa_LPN_R(nn.Module):

    def __init__(self, class_num, droprate=0.5, stride=2, init_model=None, pool='avg', block=6, decouple=False):
        super(ft_net_cvusa_LPN_R, self).__init__()
        model_ft = models.resnet50(pretrained=True)
        # avg pooling to global pooling
        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1,1)
            model_ft.layer4[0].conv2.stride = (1,1)

        self.pool = pool
        self.model = model_ft
        self.block = block
        self.decouple = decouple
        self.bn = nn.BatchNorm1d(2048, affine=False)
        self.avg = nn.AdaptiveMaxPool2d((1, 1))
        if init_model!=None:
            self.model = init_model.model
            self.pool = init_model.pool
            #self.classifier.add_block = init_model.classifier.add_block

    def forward(self, x):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        # print(x.size())
        if self.decouple:
            xf = self.avg(x)
            xf = xf.view(xf.size(0), xf.size(1))
            xf = self.bn(xf)
        if self.pool == 'avg+max':
            x1 = self.get_part_pool(x, pool='avg')
            x2 = self.get_part_pool(x, pool='max')
            x = torch.cat((x1,x2), dim = 1)
            x = x.view(x.size(0), x.size(1), -1)
        elif self.pool == 'avg':
            x = self.get_part_pool(x)
            # print(x.size())
            x = x.view(x.size(0), x.size(1), -1)
            # print(x)
        elif self.pool == 'max':
            x = self.get_part_pool(x, pool='max')
            x = x.view(x.size(0), x.size(1), -1)
        #x = self.classifier(x)
        if self.decouple:
            return [x, xf]
        else:
            return x

    def get_part_pool(self, x, pool='avg', no_overlap=True):
        result = []
        if pool == 'avg':
            pooling = torch.nn.AdaptiveAvgPool2d((1,1))
        elif pool == 'max':
            pooling = torch.nn.AdaptiveMaxPool2d((1,1)) 
        H, W = x.size(2), x.size(3)
        c_h, c_w = int(H/2), int(W/2)
        per_h, per_w = H/(2*self.block),W/(2*self.block)
        if per_h < 1 and per_w < 1:
            new_H, new_W = H+(self.block-c_h)*2, W+(self.block-c_w)*2
            x = nn.functional.interpolate(x, size=[new_H,new_W], mode='bilinear')
            H, W = x.size(2), x.size(3)
            c_h, c_w = int(H/2), int(W/2)
            per_h, per_w = H/(2*self.block),W/(2*self.block)
        per_h, per_w = math.floor(per_h), math.floor(per_w)
        for i in range(self.block):
            i = i + 1
            if i < self.block:
                x_curr = x[:,:,(c_h-i*per_h):(c_h+i*per_h),(c_w-i*per_w):(c_w+i*per_w)]
                if no_overlap and i > 1:
                    x_pre = x[:,:,(c_h-(i-1)*per_h):(c_h+(i-1)*per_h),(c_w-(i-1)*per_w):(c_w+(i-1)*per_w)] 
                    x_pad = F.pad(x_pre,(per_h,per_h,per_w,per_w),"constant",0)
                    x_curr = x_curr - x_pad
                avgpool = pooling(x_curr)
                result.insert(0, avgpool)
            else:
                if no_overlap and i > 1:
                    x_pre = x[:,:,(c_h-(i-1)*per_h):(c_h+(i-1)*per_h),(c_w-(i-1)*per_w):(c_w+(i-1)*per_w)]
                    pad_h = c_h-(i-1)*per_h
                    pad_w = c_w-(i-1)*per_w
                    # x_pad = F.pad(x_pre,(pad_h,pad_h,pad_w,pad_w),"constant",0)
                    if x_pre.size(2)+2*pad_h == H:
                        x_pad = F.pad(x_pre,(pad_h,pad_h,pad_w,pad_w),"constant",0)
                    else:
                        ep = H - (x_pre.size(2)+2*pad_h)
                        x_pad = F.pad(x_pre,(pad_h+ep,pad_h,pad_w+ep,pad_w),"constant",0)
                    x = x - x_pad
                avgpool = pooling(x)
                result.insert(0, avgpool)
        return torch.cat(result, dim=2)

# Define the ResNet50-based Model
class ft_net(nn.Module):

    def __init__(self, class_num, droprate=0.75, stride=2, init_model=None, pool='avg', decouple=False, block=8):
        super(ft_net, self).__init__()
        model_ft = models.resnet50(pretrained=True)
        # avg pooling to global pooling
        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1,1)
            model_ft.layer4[0].conv2.stride = (1,1)

        self.pool = pool
        self.decouple = decouple
        self.bn = nn.BatchNorm1d(2048, affine=False)
        if pool =='avg+max':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1,1))
            model_ft.maxpool2 = nn.AdaptiveMaxPool2d((1,1))
            self.model = model_ft
            #self.classifier = ClassBlock(4096, class_num, droprate)
        elif pool=='avg':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1,1))
            self.model = model_ft
            self.classifier = ClassBlock(2048, class_num, droprate=droprate, num_bottleneck=512)
        elif pool=='max':
            model_ft.maxpool2 = nn.AdaptiveMaxPool2d((1,1))
            self.model = model_ft
        elif pool=='lpn':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1,1))
            model_ft.avgpool3 = nn.AdaptiveAvgPool2d((1,block))
            self.model = model_ft
        if init_model!=None:
            self.model = init_model.model
            self.pool = init_model.pool
            #self.classifier.add_block = init_model.classifier.add_block

    def forward(self, x):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        if self.pool == 'avg+max':
            x1 = self.model.avgpool2(x)
            x2 = self.model.maxpool2(x)
            x = torch.cat((x1,x2), dim = 1)
            x = x.view(x.size(0), x.size(1))
        elif self.pool == 'avg':
            x = self.model.avgpool2(x)
            x = x.view(x.size(0), x.size(1))
            if self.decouple:
                xf = self.bn(x)
                # xf = x
        elif self.pool == 'max':
            x = self.model.maxpool2(x)
            x = x.view(x.size(0), x.size(1))
        elif self.pool == 'lpn':
            if self.decouple:
                xf = self.model.avgpool2(x)
                xf = xf.view(xf.size(0), xf.size(1))
                xf = self.bn(xf)
            x = self.model.avgpool3(x)
            x = x.view(x.size(0), x.size(1), -1)
            if self.decouple:
                return [x, xf]
            else:
                return x
        x = self.classifier(x)
        if self.decouple:
            return [x, xf]
        else:
            return x


class ZPool(nn.Module):
    def forward(self, x):
        return torch.cat( (torch.max(x,1)[0].unsqueeze(1), torch.mean(x,1).unsqueeze(1)), dim=1)

class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes,eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class triplet_fuse(nn.Module):
    """Fuse three feature into one feature."""
 
    def __init__(self, in_channel):
        super().__init__()
 
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.k = kernel_size(in_channel)
        self.channel_conv1 = nn.Conv1d(6, 1, kernel_size=self.k, padding=self.k // 2)
        self.channel_conv2 = nn.Conv1d(6, 1, kernel_size=self.k, padding=self.k // 2)
        self.channel_conv3 = nn.Conv1d(6, 1, kernel_size=self.k, padding=self.k // 2)
        self.spatial_conv1 = nn.Conv2d(6, 1, kernel_size=7, padding=3)
        self.spatial_conv2 = nn.Conv2d(6, 1, kernel_size=7, padding=3)
        self.spatial_conv3 = nn.Conv2d(6, 1, kernel_size=7, padding=3)
        self.softmax = nn.Softmax(0)
 
    def forward(self, t1, t2, t3, log=None, module_name=None,
                img_name=None):
        # channel part
        t1_channel_avg_pool = self.avg_pool(t1)  # b,c,1,1
        t1_channel_max_pool = self.max_pool(t1)  # b,c,1,1
        t2_channel_avg_pool = self.avg_pool(t2)  # b,c,1,1
        t2_channel_max_pool = self.max_pool(t2)  # b,c,1,1
        t3_channel_avg_pool = self.avg_pool(t3)  # b,c,1,1
        t3_channel_max_pool = self.max_pool(t3)  # b,c,1,1
 
        channel_pool = torch.cat([t1_channel_avg_pool, t1_channel_max_pool,
                                  t2_channel_avg_pool, t2_channel_max_pool, 
                                  t3_channel_avg_pool, t3_channel_max_pool,],
                                 dim=2).squeeze(-1).transpose(1, 2)  # b,4,c
        t1_channel_attention = self.channel_conv1(channel_pool)  # b,1,c
        t2_channel_attention = self.channel_conv2(channel_pool)  # b,1,c
        t3_channel_attention = self.channel_conv3(channel_pool)  # b,1,c
        channel_stack = torch.stack([t1_channel_attention, t2_channel_attention, t3_channel_attention],
                                    dim=0)  # 2,b,1,c
        channel_stack = self.softmax(channel_stack).transpose(-1, -2).unsqueeze(-1)  # 2,b,c,1,1
 
        # spatial part
        t1_spatial_avg_pool = torch.mean(t1, dim=1, keepdim=True)  # b,1,h,w
        t1_spatial_max_pool = torch.max(t1, dim=1, keepdim=True)[0]  # b,1,h,w
        t2_spatial_avg_pool = torch.mean(t2, dim=1, keepdim=True)  # b,1,h,w
        t2_spatial_max_pool = torch.max(t2, dim=1, keepdim=True)[0]  # b,1,h,w
        t3_spatial_avg_pool = torch.mean(t3, dim=1, keepdim=True)  # b,1,h,w
        t3_spatial_max_pool = torch.max(t3, dim=1, keepdim=True)[0]  # b,1,h,w
        spatial_pool = torch.cat([t1_spatial_avg_pool, t1_spatial_max_pool,
                                  t2_spatial_avg_pool, t2_spatial_max_pool,
                                  t3_spatial_avg_pool, t3_spatial_max_pool,], dim=1)  # b,4,h,w
        t1_spatial_attention = self.spatial_conv1(spatial_pool)  # b,1,h,w
        t2_spatial_attention = self.spatial_conv2(spatial_pool)  # b,1,h,w
        t3_spatial_attention = self.spatial_conv3(spatial_pool)  # b,1,h,w
        spatial_stack = torch.stack([t1_spatial_attention, t2_spatial_attention, t3_spatial_attention], dim=0)  # 2,b,1,h,w
        spatial_stack = self.softmax(spatial_stack)  # 2,b,1,h,w
 
        # fusion part, add 1 means residual add
        stack_attention = channel_stack + spatial_stack + 1  # 2,b,c,h,w
        fuse = stack_attention[0] * t1 + stack_attention[1] * t2  + stack_attention[2] * t3# b,c,h,w
 
        return fuse

class AVGTFAM(nn.Module):
    """Fuse two feature into one feature."""
 
    def __init__(self, in_channel):
        super().__init__()
 
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.k = kernel_size(in_channel)
        self.channel_conv1 = nn.Conv1d(2, 1, kernel_size=self.k, padding=self.k // 2)
        self.channel_conv2 = nn.Conv1d(2, 1, kernel_size=self.k, padding=self.k // 2)
        self.spatial_conv1 = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.spatial_conv2 = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.softmax = nn.Softmax(0)
 
    def forward(self, t1, t2, log=None, module_name=None,
                img_name=None):
        # channel part
        t1_channel_avg_pool = self.avg_pool(t1)  # b,c,1,1
        #t1_channel_max_pool = self.max_pool(t1)  # b,c,1,1
        t2_channel_avg_pool = self.avg_pool(t2)  # b,c,1,1
        #t2_channel_max_pool = self.max_pool(t2)  # b,c,1,1
 
        channel_pool = torch.cat([t1_channel_avg_pool,
                                  t2_channel_avg_pool],
                                 dim=2).squeeze(-1).transpose(1, 2)  # b,4,c
        t1_channel_attention = self.channel_conv1(channel_pool)  # b,1,c
        t2_channel_attention = self.channel_conv2(channel_pool)  # b,1,c
        channel_stack = torch.stack([t1_channel_attention, t2_channel_attention],
                                    dim=0)  # 2,b,1,c
        channel_stack = self.softmax(channel_stack).transpose(-1, -2).unsqueeze(-1)  # 2,b,c,1,1
 
        # spatial part
        t1_spatial_avg_pool = torch.mean(t1, dim=1, keepdim=True)  # b,1,h,w
        #t1_spatial_max_pool = torch.max(t1, dim=1, keepdim=True)[0]  # b,1,h,w
        t2_spatial_avg_pool = torch.mean(t2, dim=1, keepdim=True)  # b,1,h,w
        #t2_spatial_max_pool = torch.max(t2, dim=1, keepdim=True)[0]  # b,1,h,w
        spatial_pool = torch.cat([t1_spatial_avg_pool,
                                  t2_spatial_avg_pool], dim=1)  # b,4,h,w
        t1_spatial_attention = self.spatial_conv1(spatial_pool)  # b,1,h,w
        t2_spatial_attention = self.spatial_conv2(spatial_pool)  # b,1,h,w
        spatial_stack = torch.stack([t1_spatial_attention, t2_spatial_attention], dim=0)  # 2,b,1,h,w
        spatial_stack = self.softmax(spatial_stack)  # 2,b,1,h,w
 
        # fusion part, add 1 means residual add
        stack_attention = channel_stack + spatial_stack + 1  # 2,b,c,h,w
        fuse = stack_attention[0] * t1 + stack_attention[1] * t2  # b,c,h,w
 
        return fuse

class MAXTFAM(nn.Module):
    """Fuse two feature into one feature."""
 
    def __init__(self, in_channel):
        super().__init__()
 
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.k = kernel_size(in_channel)
        self.channel_conv1 = nn.Conv1d(2, 1, kernel_size=self.k, padding=self.k // 2)
        self.channel_conv2 = nn.Conv1d(2, 1, kernel_size=self.k, padding=self.k // 2)
        self.spatial_conv1 = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.spatial_conv2 = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.softmax = nn.Softmax(0)
 
    def forward(self, t1, t2, log=None, module_name=None,
                img_name=None):
        # channel part
        t1_channel_avg_pool = self.avg_pool(t1)  # b,c,1,1
        t1_channel_max_pool = self.max_pool(t1)  # b,c,1,1
        t2_channel_avg_pool = self.avg_pool(t2)  # b,c,1,1
        t2_channel_max_pool = self.max_pool(t2)  # b,c,1,1
 
        channel_pool = torch.cat([t1_channel_max_pool,
                                  t2_channel_max_pool],
                                 dim=2).squeeze(-1).transpose(1, 2)  # b,4,c
        t1_channel_attention = self.channel_conv1(channel_pool)  # b,1,c
        t2_channel_attention = self.channel_conv2(channel_pool)  # b,1,c
        channel_stack = torch.stack([t1_channel_attention, t2_channel_attention],
                                    dim=0)  # 2,b,1,c
        channel_stack = self.softmax(channel_stack).transpose(-1, -2).unsqueeze(-1)  # 2,b,c,1,1
 
        # spatial part
        #t1_spatial_avg_pool = torch.mean(t1, dim=1, keepdim=True)  # b,1,h,w
        t1_spatial_max_pool = torch.max(t1, dim=1, keepdim=True)[0]  # b,1,h,w
        #t2_spatial_avg_pool = torch.mean(t2, dim=1, keepdim=True)  # b,1,h,w
        t2_spatial_max_pool = torch.max(t2, dim=1, keepdim=True)[0]  # b,1,h,w
        spatial_pool = torch.cat([t1_spatial_max_pool,
                                  t2_spatial_max_pool], dim=1)  # b,4,h,w
        t1_spatial_attention = self.spatial_conv1(spatial_pool)  # b,1,h,w
        t2_spatial_attention = self.spatial_conv2(spatial_pool)  # b,1,h,w
        spatial_stack = torch.stack([t1_spatial_attention, t2_spatial_attention], dim=0)  # 2,b,1,h,w
        spatial_stack = self.softmax(spatial_stack)  # 2,b,1,h,w
 
        # fusion part, add 1 means residual add
        stack_attention = channel_stack + spatial_stack + 1  # 2,b,c,h,w
        fuse = stack_attention[0] * t1 + stack_attention[1] * t2  # b,c,h,w
 
        return fuse

class new_ft_net(nn.Module):

    def __init__(self, class_num, droprate=0.75, stride=2, init_model=None, pool='avg', decouple=False, block=8, part=4):
        super(new_ft_net, self).__init__()
        # model_ft1 = models.resnet50(pretrained=True)
        # model_names = timm.list_models(pretrained=True)
        # print(model_names)
        # model_ft = timm.create_model('convnext_base_in22k', pretrained=True)
        #model_ft = timm.create_model('convnext_base_384_in22ft1k', pretrained=True, pretrained_cfg_overlay=dict(file="/mnt/sda/gefawei/CODE/Seven/jizhun/pretrained/convnext_base_384_in22ft1k.pth"))
        model_ft = timm.create_model('convnext_base_in22ft1k', pretrained=True, pretrained_cfg_overlay=dict(file="/mnt/sda/gefawei/CODE/Seven/jizhun/pretrained/convnext256_base_in22ft1k.pth"))
        # model_ft = timm.create_model('vit_base_r50_s16_224_in21k', pretrained=True)
        #model_ft = timm.create_model('vit_base_r50_s16_384', pretrained=True)
        #model_ft = timm.create_model('swin_base_patch4_window7_224_in22k', pretrained=True)
        # avg pooling to global pooling  
        model_ft.head = nn.Sequential()
        # if stride == 1:
        #     model_ft.layer4[0].downsample[0].stride = (1,1)
        #     model_ft.layer4[0].conv2.stride = (1,1)
        pool = 'avg+max'
        #pool = 'max'
        # pool = 'avg'
        self.pool = pool
        self.block = block
        self.part = part
        self.decouple = decouple
        self.CBAMnet = CBAM(1024)
        self.fuse = fuse_Block(2048, 1024)
        self.fuse_module = fuse_module(1024)
        self.cross_model = TFAM(in_channel=1024)
        self.maxcross_model = MAXTFAM(in_channel=1024)
        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        #self.bn = nn.BatchNorm1d(2048, affine=False)
        #self.convgol = nn.Sequential(
            #nn.Conv2d(1024, 1024, 2, 2, padding=0, bias=True),
            #nn.BatchNorm2d(1024, momentum=0.1),
            #nn.ReLU(inplace=True),
        #)
        #self.conv_cat = nn.Sequential(
           # nn.Conv2d(2048 * 2, 2048, 1, 1, padding=0, bias=True),
           # nn.BatchNorm2d(2048, momentum=0.1),
           # nn.ReLU(inplace=True),
        #)
        self.AFF = AFF(channels=1024)
        self.iAFF = iAFF(channels=1024)
        self.Mlp_row = Mlp(1024, 1024)
        self.Mlp_line = Mlp(1024, 1024)
        self.Mlp_cross = Mlp(1024, 1024)
        self.tricross_model = triplet_fuse(in_channel=12)
        self.k = kernel_size(12)
        self.softmax = nn.Softmax(0)
        self.channel_conv = nn.Conv1d(2, 1, kernel_size=self.k, padding=self.k // 2)
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        # self.Mlp_row_fuse = Mlp(3072, 3072)
        # self.transformer_block = TransformerBlock(input_channels=1024, output_channels=1024)
        #
        # self.add_block = fuse_Block(3072, 1024)
        # self.tri_layer = TripletAttention()
        # self.fuseblock = Featurefuse(1024, 1024)
        # self.Mlp_row1 = Mlp(1024*3, 1024*3)
        #self.pooling = nn.AdaptiveAvgPool2d(dim=1)
        if pool =='avg+max':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1,1))
            model_ft.maxpool2 = nn.AdaptiveMaxPool2d((1,1))
            self.model = model_ft
            #self.classifier = ClassBlock(4096, class_num, droprate)
        elif pool=='avg':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1,1))
            self.model = model_ft
            #self.classifier = ClassBlock(2048, class_num, droprate=droprate, num_bottleneck=512)
        elif pool=='max':
            model_ft.maxpool2 = nn.AdaptiveMaxPool2d((1,1))
            self.model = model_ft
        elif pool=='lpn':
            model_ft.avgpool2 = nn.AdaptiveAvgPool2d((1,1))
            model_ft.avgpool3 = nn.AdaptiveAvgPool2d((1,block))
            self.model = model_ft
        if init_model!=None:
            self.model = init_model.model
            self.pool = init_model.pool
            #self.classifier.add_block = init_model.classifier.add_block

    def forward(self, x):
        part = []
        #self.pool = 'avg+max'
        self.pool = 'max'
        #self.pool = 'avg'
        x = self.model.forward_features(x)
        n, c, h, w = x.size()

        if self.pool == 'avg+max':
            x_avg = self.model.avgpool2(x)
            x_max = self.model.maxpool2(x)

            

            x_avg = x_avg.view(x_avg.size(0), x_avg.size(1))
            x_max = x_max.view(x_max.size(0), x_max.size(1))
            x_com = (x_avg + x_max)
            part.append(x_com)

            n, c, h, w = x.size()
            new_row_feature = []
            new_line_feature = []

            #行分块
            row_split = torch.split(x, 1, dim=2)
            for i in range(len(row_split)):
                rwo_section = row_split[i]
                section = self.Mlp_row(rwo_section)
                new_row_feature.append(section)
            new_row = torch.stack(new_row_feature, dim=2)
            new_row = new_row.reshape(n, c, h, w)
            new_row_avg = self.model.avgpool2(new_row)
            new_row_avg = new_row_avg.view(new_row_avg.size(0), new_row_avg.size(1))
            new_row_max = self.model.maxpool2(new_row)
            new_row_max = new_row_max.view(new_row_max.size(0), new_row_max.size(1))
            new_row_com = (new_row_avg + new_row_max)
            part.append(new_row_com)

            #列分块
            line_split = torch.split(x, 1, dim=3)
            for i in range(len(line_split)):
                line_section = line_split[i]
                section = self.Mlp_line(line_section)
                new_line_feature.append(section)
            new_line = torch.stack(new_line_feature, dim=2)
            new_line = new_line.reshape(n, c, h, w)
            new_line_avg = self.model.avgpool2(new_line)
            new_line_avg = new_line_avg.view(new_line_avg.size(0), new_line_avg.size(1))
            new_line_max = self.model.maxpool2(new_line)
            new_line_max = new_line_max.view(new_line_max.size(0), new_line_max.size(1))
            new_line_com = (new_row_avg + new_row_max)
            part.append(new_line_com)

            section = x
            for i in range(len(line_split)):
                cur_row_feature = row_split[i]
                cur_line_feature = line_split[i]
                attation = cur_row_feature * cur_line_feature
                attation = self.CBAMnet(attation)
                section = section + attation
                new_row_section = new_row + attation
                new_line_section = new_line + attation


            cross_feature = self.cross_model(new_row_section ,new_line_section)
            cross_feature_avg = self.model.avgpool2(cross_feature)
            cross_feature_avg = cross_feature_avg.view(cross_feature_avg.size(0), cross_feature_avg.size(1))
            cross_feature_max = self.model.maxpool2(cross_feature)
            cross_feature_max = cross_feature_max.view(cross_feature_max.size(0), cross_feature_max.size(1))
            cross_feature_com = (cross_feature_avg + cross_feature_max)
            part.append(cross_feature_com)


        elif self.pool == 'avg':
            x_avg = self.model.avgpool2(x)
            x_avg = x_avg.view(x_avg.size(0), x_avg.size(1))
            part.append(x_avg)

            n, c, h, w = x.size()
            new_row_feature = []
            new_line_feature = []

            #行分块
            row_split = torch.split(x, 1, dim=2)
            for i in range(len(row_split)):
                rwo_section = row_split[i]
                section = self.Mlp_row(rwo_section)
                new_row_feature.append(section)
            new_row = torch.stack(new_row_feature, dim=2)
            new_row = new_row.reshape(n, c, h, w)
            new_row = self.CBAMnet(new_row)
            new_row_avg = self.model.avgpool2(new_row)
            new_row_avg = new_row_avg.view(new_row_avg.size(0), new_row_avg.size(1))
            part.append(new_row_avg)

            #列分块
            line_split = torch.split(x, 1, dim=3)
            for i in range(len(line_split)):
                line_section = line_split[i]
                section = self.Mlp_line(line_section)
                new_line_feature.append(section)
            new_line = torch.stack(new_line_feature, dim=2)
            new_line = new_line.reshape(n, c, h, w)
            new_line = self.CBAMnet(new_line)
            new_line_avg = self.model.avgpool2(new_line)
            new_line_avg = new_line_avg.view(new_line_avg.size(0), new_line_avg.size(1))
            part.append(new_line_avg)

            section = x
            new_row_section = new_row
            new_line_section = new_line
            attation = []
            for i in range(len(line_split)):
                cur_row_feature = row_split[i]
                cur_line_feature = line_split[i]
                attation_part = cur_row_feature * cur_line_feature
                attation_part = self.CBAMnet(attation_part)
                # fix_feature += attation_part
                attation.append(attation_part)
                # new_row_section +=  attation_part
                # new_line_section += attation_part
                # attation.append(attation_part)

            # 假设list_tensors是包含n个张量的列表
            list_tensors = [torch.tensor(i) for i in range(len(line_split))]  # 例子：生成一个包含5个张量的列表

            # 获取组合对
            index_pairs = [(list_tensors[i], list_tensors[-i - 1]) for i in range(len(list_tensors) // 2)]

            # 初始化结果张量列表
            result_feature = []

            # 循环遍历索引对并执行相加
            for pair in index_pairs:
                i, j = pair
                # result = attation[i] + attation[j]
                result = (attation[i] + attation[j]) / 2
                # result = self.Mlp_cross(result)
                # result = torch.max(attation[i], attation[j])
                result_feature.append(result)

            # section = self.CBAMnet(section)
            # cross_avg = self.model.avgpool2(section)
            # cross_avg = cross_avg.view(cross_avg.size(0), cross_avg.size(1))
            # part.append(cross_avg)

            new_row_section = (new_row + result_feature[2]) / 2
            new_line_section = (new_line + result_feature[2]) / 2

            cross_feature = self.cross_model(new_row_section, new_line_section)
            cross_feature_avg = self.model.avgpool2(cross_feature)
            cross_feature_avg = cross_feature_avg.view(cross_feature_avg.size(0), cross_feature_avg.size(1))
            part.append(cross_feature_avg)
            new_row_section_avg = self.model.avgpool2(new_row_section)
            new_row_section_avg = new_row_section_avg.view(new_row_section_avg.size(0), new_row_section_avg.size(1))
            part.append(new_row_section_avg)
            new_line_section_avg = self.model.avgpool2(new_line_section)
            new_line_section_avg = new_line_section_avg.view(new_line_section_avg.size(0), new_line_section_avg.size(1))
            part.append(new_row_section_avg)

            feature_part = []
            feature_part.append(new_row_section_avg)
            feature_part.append(new_line_section_avg)
            feature_part.append(cross_feature_avg)
            new_feature = torch.stack(feature_part, dim=1)
            heat_result = self.get_heartmap_pool(new_feature, len(feature_part))
            heat_result = torch.mean(heat_result, dim=2)
            part.append(heat_result)


        elif self.pool == 'max':
            x_max = self.model.maxpool2(x)
            #x_max = self.model.avgpool2(x)
            x_max = x_max.view(x_max.size(0), x_max.size(1))
            part.append(x_max)
            
            # center_feature, res_feature = self.expand_shink(x)
            # center_feature_max = self.model.maxpool2(center_feature)
            # center_feature_max = center_feature_max.view(center_feature_max.size(0), center_feature_max.size(1))
            # part.append(center_feature_max)
            # res_feature_max = self.model.maxpool2(res_feature)
            # res_feature_max = res_feature_max.view(res_feature_max.size(0), res_feature_max.size(1))
            # #part.append(res_feature_max)

            n, c, h, w = x.size()
            new_row_feature = []
            new_line_feature = []
            cross_feature = []

            #行分块
            row_split = torch.split(x, 1, dim=2)
            for i in range(len(row_split)):
                rwo_section = row_split[i]
                section = self.Mlp_row(rwo_section)
                new_row_feature.append(section)
            new_row = torch.stack(new_row_feature, dim=2)
            new_row = new_row.reshape(n, c, h, w)
            #new_row = self.CBAMnet(new_row)
            new_row_max = self.model.maxpool2(new_row)
            new_row_max = new_row_max.view(new_row_max.size(0), new_row_max.size(1))
            part.append(new_row_max)

            #列分块
            line_split = torch.split(x, 1, dim=3)
            for i in range(len(line_split)):
                line_section = line_split[i]
                section = self.Mlp_line(line_section)
                new_line_feature.append(section)
            new_line = torch.stack(new_line_feature, dim=2)
            new_line = new_line.reshape(n, c, h, w)
            #new_line = self.CBAMnet(new_line)
            new_line_max = self.model.maxpool2(new_line)
            new_line_max = new_line_max.view(new_line_max.size(0), new_line_max.size(1))
            part.append(new_line_max)

            section = x
            new_row_section = new_row
            new_line_section = new_line
            fix_feature = torch.zeros(n, c, h, w).cuda()
            attation = []

            for i in range(len(line_split)):
                cur_row_feature = row_split[i]
                cur_line_feature = line_split[i]
                attation_part = cur_row_feature * cur_line_feature
                attation_part = self.CBAMnet(attation_part)
                # fix_feature += attation_part
                attation.append(attation_part)
                # new_row_section +=  attation_part
                # new_line_section += attation_part
                # attation.append(attation_part)

            # 假设list_tensors是包含n个张量的列表
            list_tensors = [torch.tensor(i) for i in range(len(line_split))]  # 例子：生成一个包含5个张量的列表

            # 获取组合对
            index_pairs = [(list_tensors[i], list_tensors[-i-1]) for i in range(len(list_tensors)//2)]

            # 初始化结果张量列表
            result_feature = []

            # 循环遍历索引对并执行相加
            for pair in index_pairs:
                i, j = pair
                #result = attation[i] + attation[j]
                result = (attation[i] + attation[j])/2
                # result = self.Mlp_cross(result)
                # result = torch.max(attation[i], attation[j])
                result_feature.append(result)

            # new_row_section1 = new_row  
            # new_line_section1 = new_line
            # new_row_section2 = new_row  
            # new_line_section2 = new_line
            # new_row_section = new_row  
            # new_line_section = new_line
            # for i in range(len(result_feature)):
            #     new_row_section = torch.max(new_row_section, result_feature[i])
            #     new_line_section = torch.max(new_line_section, result_feature[i])
            #     # new_row_section = (new_row_section + result_feature[i])/2
            #     # new_line_section = (new_line_section + result_feature[i])/2
            #     cross_feature = self.maxcross_model(new_row_section ,new_line_section)
            #     #cross_feature = self.cross_model(new_row_section ,new_line_section)
            #     cross_feature_max = self.model.maxpool2(cross_feature)
            #     cross_feature_max = cross_feature_max.view(cross_feature_max.size(0), cross_feature_max.size(1))
            #     part.append(cross_feature_max)
                # if i // 2 == 0:
                #     new_row_section1 = (new_row_section1 + result_feature[i])/2
                #     new_line_section1 = (new_line_section1 + result_feature[i])/2
                # else:
                #     new_row_section2 = (new_row_section2 + result_feature[i])/2
                #     new_line_section2 = (new_line_section2 + result_feature[i])/2
            new_row1_section = (new_row + result_feature[0])/2
            new_line1_section = (new_line + result_feature[0])/2
            
            new_row2_section = (new_row + result_feature[2])/2
            new_line2_section = (new_line + result_feature[2])/2

            new_row3_section = (new_row + result_feature[4])/2
            new_line3_section = (new_line + result_feature[4])/2

            new_row_featre = []
            new_row_featre.append(new_row1_section)
            new_row_featre.append(new_row2_section)
            #new_row_featre.append(new_row3_section)
            new_line_featre = []
            new_line_featre.append(new_line1_section)
            new_line_featre.append(new_line2_section)
            #new_line_featre.append(new_line3_section)
            # 将它们堆叠到一起，生成一个新的 tensor，形状为 (3, 16, 1024, 12, 12)
            new_row_section = torch.stack(new_row_featre, dim=0)
            new_line_section = torch.stack(new_line_featre, dim=0)

            # 沿第0维度求平均
            # new_row_section, _ = torch.max(new_row_section, dim=0)
            # new_line_section, _ = torch.max(new_line_section, dim=0)
            new_row_section = torch.mean(new_row_section, dim=0)
            new_line_section = torch.mean(new_line_section, dim=0)


            new_row_section_max = self.model.maxpool2(new_row_section)
            new_row_section_max = new_row_section_max.view(new_row_section_max.size(0), new_row_section_max.size(1))
            part.append(new_row_section_max)

            new_line_section_max = self.model.maxpool2(new_line_section)
            new_line_section_max = new_line_section_max.view(new_line_section_max.size(0), new_line_section_max.size(1))
            part.append(new_line_section_max)

            cross_feature = self.maxcross_model(new_row_section ,new_line_section)
            #cross_feature = self.cross_model(new_row_section ,new_line_section)
            cross_feature_max = self.model.maxpool2(cross_feature)
            cross_feature_max = cross_feature_max.view(cross_feature_max.size(0), cross_feature_max.size(1))
            part.append(cross_feature_max)

            cross_feature = self.maxcross_model(new_row, new_line)
            # cross_feature = self.cross_model(new_row_section ,new_line_section)
            cross_feature_section_max = self.model.maxpool2(cross_feature)
            cross_feature_section_max = cross_feature_section_max.view(cross_feature_section_max.size(0), cross_feature_section_max.size(1))
            part.append(cross_feature_section_max)

            feature_part = []
            feature_part.append(new_row_section_max)
            feature_part.append(new_line_section_max)
            feature_part.append(cross_feature_max)
            feature_part.append(cross_feature_section_max)
            new_feature =  torch.stack(feature_part, dim=1)
            heat_result = self.get_heartmap_pool(new_feature, len(feature_part))
            heat_result = torch.mean(heat_result, dim=2)
            part.append(heat_result)

            # new_row_section1_max = self.model.maxpool2(new_row_section1)
            # new_row_section1_max = new_row_section1_max.view(new_row_section1_max.size(0), new_row_section1_max.size(1))
            # #part.append(new_row_section1_max)

            # new_line_section1_max = self.model.maxpool2(new_line_section1)
            # new_line_section1_max = new_line_section1_max.view(new_line_section1_max.size(0), new_line_section1_max.size(1))
            # #part.append(new_line_section1_max)

            # cross_feature1 = self.maxcross_model(new_row_section1 ,new_line_section1)
            # #cross_feature = self.cross_model(new_row_section ,new_line_section)
            # cross_feature1_max = self.model.maxpool2(cross_feature1)
            # cross_feature1_max = cross_feature_max.view(cross_feature1_max.size(0), cross_feature1_max.size(1))
            # #part.append(cross_feature1_max)

            # new_row_section2_max = self.model.maxpool2(new_row_section2)
            # new_row_section2_max = new_row_section2_max.view(new_row_section2_max.size(0), new_row_section2_max.size(1))
            # #part.append(new_row_section2_max)

            # new_line_section2_max = self.model.maxpool2(new_line_section2)
            # new_line_section2_max = new_line_section2_max.view(new_line_section2_max.size(0), new_line_section2_max.size(1))
            # #part.append(new_line_section2_max)

            # cross_feature2 = self.maxcross_model(new_row_section2 ,new_line_section2)
            # #cross_feature = self.cross_model(new_row_section ,new_line_section)
            # cross_feature2_max = self.model.maxpool2(cross_feature2)
            # cross_feature2_max = cross_feature2_max.view(cross_feature2_max.size(0), cross_feature2_max.size(1))
            # #part.append(cross_feature2_max)

            # x_part_total = []
            # for i in range(len(result_feature)):
            #     #cur_x = x + result_feature[i]
            #     cur_x = self.maxcross_model(x, result_feature[i])
            #     x_part_total.append(cur_x)
            #     attation_max = self.model.maxpool2(cur_x)
            #     attation_max = attation_max.view(attation_max.size(0), attation_max.size(1))
            #     part.append(attation_max)


            #fix_feature = self.CBAMnet(fix_feature)
            # attation_max = self.model.maxpool2(fix_feature)
            # attation_max = attation_max.view(attation_max.size(0), attation_max.size(1))
            #part.append(attation_max)

            # cross_feature = self.maxcross_model(x_part_total[0], x_part_total[3])
            # cross_feature_max = self.model.maxpool2(cross_feature)
            # cross_feature_max = cross_feature_max.view(cross_feature_max.size(0), cross_feature_max.size(1))
            # #part.append(cross_feature_max)

            # cross_feature = self.maxcross_model(x_part_total[1], x_part_total[2])
            # cross_feature_max = self.model.maxpool2(cross_feature)
            # cross_feature_max = cross_feature_max.view(cross_feature_max.size(0), cross_feature_max.size(1))
            #part.append(cross_feature_max)

            
            #attation = self.Mlp_cross(attation)
            # section = section + attation
            # new_row_section = new_row + x_part_total[0]
            # new_line_section = new_line + x_part_total[2]
            # new_row_section = new_row + x_part_total[0] + x_part_total[3]
            # new_line_section = new_line + x_part_total[1] + x_part_total[2]

            #section = self.CBAMnet(section)
            # edge_section = self.edge_enhancement(x)
            # section = self.maxcross_model(edge_section, x)
            # cross_max = self.model.maxpool2(section)
            # cross_max = cross_max.view(cross_max.size(0), cross_max.size(1))
            #part.append(cross_max)

            #row_line = self.iAFF()

            new_row_section_max = self.model.maxpool2(new_row_section)
            new_row_section_max = new_row_section_max.view(new_row_section_max.size(0), new_row_section_max.size(1))
            #part.append(new_row_section_max)

            new_line_section_max = self.model.maxpool2(new_line_section)
            new_line_section_max = new_line_section_max.view(new_line_section_max.size(0), new_line_section_max.size(1))
            #part.append(new_line_section_max)


            cross_feature = self.cross_model(new_row ,new_line)
            # cross_feature = self.maxcross_model(x, fix_feature)
            # cross_feature = self.maxcross_model(new_row_section ,new_line_section)
            #cross_feature = self.iAFF(new_row_section, new_line_section)
            #cross_feature = self.cross_model(new_row_section ,new_line_section)
            cross_feature_max = self.model.maxpool2(cross_feature)
            cross_feature_max = cross_feature_max.view(cross_feature_max.size(0), cross_feature_max.size(1))
            #part.append(cross_feature_max)

            cross_feature = self.cross_model(new_row ,new_line)
            #cross_feature = self.iAFF(new_row, new_line)
            cross_row_max = self.model.maxpool2(cross_feature)
            cross_row_max = cross_row_max.view(cross_row_max.size(0), cross_row_max.size(1))
            #part.append(cross_row_max)


            #cross_feature = self.cross_model(section, new_row)
            cross_feature = self.iAFF(x, new_row)
            cross_line_max = self.model.maxpool2(cross_feature)
            cross_line_max = cross_line_max.view(cross_line_max.size(0), cross_line_max.size(1))
            #part.append(cross_line_max)

            triplet_feature = self.tricross_model(new_row_section, new_row_section ,new_line_section)
            triplet_feature_max = self.model.maxpool2(triplet_feature)
            triplet_feature_max = triplet_feature_max.view(triplet_feature_max.size(0), triplet_feature_max.size(1))
            #part.append(triplet_feature_max)
     
        elif self.pool == 'lpn':
            if self.decouple:
                xf = self.model.avgpool2(x)
                xf = xf.view(xf.size(0), xf.size(1))
                xf = self.bn(xf)
            x = self.model.avgpool3(x)
            x = x.view(x.size(0), x.size(1), -1)
            if self.decouple:
                return [x, xf]
            else:
                return x

        if self.decouple:
            return [x, xf]
        else:
            return part

    def edge_enhancement(self, feature_map):
        # 拉普拉斯算子用于边缘检测
        laplacian_kernel = torch.tensor([[0,  1, 0],
                                        [1, -4, 1],
                                        [0,  1, 0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        laplacian_kernel = laplacian_kernel.repeat(feature_map.size(1), 1, 1, 1).cuda()
        
        # 对特征图应用卷积，增强边缘
        edge_map = F.conv2d(feature_map, laplacian_kernel, padding=1, groups=feature_map.size(1))
        
        # 将边缘信息叠加到原始特征图上
        enhanced_features = feature_map + edge_map
        return enhanced_features
    
    def get_heartmap_pool(self, part_features, blocks=3, add_global=False, otherbranch=False):
        heatmap = torch.mean(part_features, dim=-1)
        size = part_features.size(1)
        arg = torch.argsort(heatmap, dim=1, descending=True)
        x_sort = [part_features[i, arg[i], :] for i in range(part_features.size(0))]
        x_sort = torch.stack(x_sort, dim=0)

        # -- 按照地物自动聚类的类别数来将16*16的区域进行分类
        split_each = size / blocks
        split_list = [int(split_each) for i in range(blocks - 1)]
        split_list.append(size - sum(split_list))
        split_x = x_sort.split(split_list, dim=1)

        split_list = [torch.mean(split, dim=1) for split in split_x]
        part_featuers_ = torch.stack(split_list, dim=2)
        if add_global:
            global_feat = torch.mean(part_features, dim=1).view(part_features.size(0), -1, 1).expand(-1, -1, blocks)
            part_featuers_ = part_featuers_ + global_feat
        if otherbranch:
            otherbranch_ = torch.mean(torch.stack(split_list[1:], dim=2), dim=-1)
            return part_featuers_, otherbranch_
        return part_featuers_
                
class iAFF(nn.Module):
    '''
    多特征融合 iAFF
    '''

    def __init__(self, channels=64, r=4):
        super(iAFF, self).__init__()
        inter_channels = int(channels // r)

        # 本地注意力
        self.local_att = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        # 全局注意力
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        # 第二次本地注意力
        self.local_att2 = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )
        # 第二次全局注意力
        self.global_att2 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, residual):
        xa = x + residual
        xl = self.local_att(xa)
        xg = self.global_att(xa)
        xlg = xl + xg
        wei = self.sigmoid(xlg)
        xi = x * wei + residual * (1 - wei)

        xl2 = self.local_att2(xi)
        xg2 = self.global_att(xi)
        xlg2 = xl2 + xg2
        wei2 = self.sigmoid(xlg2)
        xo = x * wei2 + residual * (1 - wei2)
        return xo


class AFF(nn.Module):
    '''
    多特征融合 AFF
    '''

    def __init__(self, channels=64, r=4):
        super(AFF, self).__init__()
        inter_channels = int(channels // r)

        self.local_att = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, residual):
        xa = x + residual
        xl = self.local_att(xa)
        xg = self.global_att(xa)
        xlg = xl + xg
        wei = self.sigmoid(xlg)

        xo = 2 * x * wei + 2 * residual * (1 - wei)
        return xo


class MS_CAM(nn.Module):
    '''
    单特征 进行通道加权,作用类似SE模块
    '''

    def __init__(self, channels=64, r=4):
        super(MS_CAM, self).__init__()
        inter_channels = int(channels // r)

        self.local_att = nn.Sequential(
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, inter_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_channels, channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(channels),
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        xl = self.local_att(x)
        xg = self.global_att(x)
        xlg = xl + xg
        wei = self.sigmoid(xlg)
        return x * wei

class Featuredown(nn.Module):
    def __init__(self, input_size, hidden_size=None):
        super(Featuredown, self).__init__()

        self.fc1 = nn.Conv2d(input_size, hidden_size, 2, 2)
        self.act1 = nn.ReLU()
        self.ba = nn.BatchNorm2d(input_size)
        self.drop = nn.Dropout(0.5)

        init.kaiming_normal_(self.fc1.weight.data, a=0, mode='fan_in')
        init.constant_(self.fc1.bias.data, 0.0)

    def forward(self, x):
        x = self.fc1(x)
        x = self.ba(x)
        #x = self.fc2(x)
        #x = self.act2(x)
        x = self.drop(x)
        return x


    
class Featurefuse(nn.Module):
    def __init__(self, input_size, hidden_size=None):
        super(Featurefuse, self).__init__()

        self.fc1 = nn.Conv2d(input_size * 3, hidden_size, 1, 1)
        self.act1 = nn.ReLU()
        self.ba = nn.BatchNorm2d(input_size)
        self.fc2 = nn.Conv2d(hidden_size, hidden_size, 1, 1)
        self.act2 = nn.ReLU()
        self.fc3 = nn.Conv2d(hidden_size, hidden_size, 1, 1)
        self.act3 = nn.ReLU()
        self.drop = nn.Dropout(0.5)

        init.kaiming_normal_(self.fc1.weight.data, a=0, mode='fan_in')
        init.constant_(self.fc1.bias.data, 0.0)
        init.kaiming_normal_(self.fc2.weight.data, a=0, mode='fan_in')
        init.constant_(self.fc2.bias.data, 0.0)
        init.kaiming_normal_(self.fc3.weight.data, a=0, mode='fan_in')
        init.constant_(self.fc3.bias.data, 0.0)
        init.normal_(self.ba.weight.data, 1.0, 0.02)
        init.constant_(self.ba.bias.data, 0.0)


    def forward(self, x):
        x = self.fc1(x)
        x = self.ba(x)
        #x = self.fc2(x)
        #x = self.act2(x)
        x = self.drop(x)
        return x

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1).cuda()
        self.max_pool = nn.AdaptiveMaxPool2d(1).cuda()
        self.shared_MLP = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        ).cuda()
        # self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        # self.relu1 = nn.ReLU()
        # self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid().cuda()

    def forward(self, x):
        avg_out =self.shared_MLP(self.avg_pool(x))# self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out =self.shared_MLP(self.max_pool(x))# self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False).cuda()
        self.sigmoid = nn.Sigmoid().cuda()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class CBAM(nn.Module):
    def __init__(self, planes):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(planes)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = self.ca(x) * x
        x = self.sa(x) * x
        weight_x = self.ca(x) + self.sa(x)
        return weight_x

# Define the ResNet50-based part Model
class ft_net_LPN(nn.Module):

    def __init__(self, class_num, droprate=0.75, stride=2, init_model=None, pool='avg', block=8, decouple=False):
        super(ft_net_LPN, self).__init__()
        model_ft = models.resnet50(pretrained=True)
        # avg pooling to global pooling
        if stride == 1:
            model_ft.layer4[0].downsample[0].stride = (1,1)
            model_ft.layer4[0].conv2.stride = (1,1)
        self.pool = pool
        self.model = model_ft   
        self.block = block
        self.decouple = decouple
        self.bn = nn.BatchNorm1d(2048, affine=False)
        self.avg = nn.AdaptiveMaxPool2d((1,1))
        if init_model!=None:
            self.model = init_model.model
            self.pool = init_model.pool
        for i in range(self.block):
            clas = 'classifier'+str(i)
            setattr(self, clas, ClassBlock(2048, class_num, droprate=droprate))
    def forward(self, x):
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        if self.decouple:
            xf = self.avg(x)
            xf = xf.view(xf.size(0),xf.size(1))
            xf = self.bn(xf)
        # print(x.shape)
        if self.pool == 'avg+max':
            x1 = self.get_part_pool(x, pool='avg')
            x2 = self.get_part_pool(x, pool='max')
            x = torch.cat((x1,x2), dim = 1)
            x = x.view(x.size(0), x.size(1), -1)
            x = self.part_classifier(x)
        elif self.pool == 'avg':
            x = self.get_part_pool(x)
            x = x.view(x.size(0), x.size(1), -1)
            x = self.part_classifier(x)
        elif self.pool == 'max':
            x = self.get_part_pool(x, pool='max')
            x = x.view(x.size(0), x.size(1), -1)
            x = self.part_classifier(x)

        if self.decouple:
            return [x, xf]
        else:
            return x

    def get_part_pool(self, x, no_overlap=True):
        result = []
        H, W = x.size(2), x.size(3)
        c_h, c_w = int(H/2), int(W/2)
        per_h, per_w = H/(2*self.block),W/(2*self.block)
        if per_h < 1 and per_w < 1:
            new_H, new_W = H+(self.block-c_h)*2, W+(self.block-c_w)*2
            x = nn.functional.interpolate(x, size=[new_H,new_W], mode='bilinear', align_corners=True)
            H, W = x.size(2), x.size(3)
            c_h, c_w = int(H/2), int(W/2)
            per_h, per_w = H/(2*self.block),W/(2*self.block)
        per_h, per_w = math.floor(per_h), math.floor(per_w)
        for i in range(self.block):
            i = i + 1
            if i < self.block:
                x_curr = x[:,:,(c_h-i*per_h):(c_h+i*per_h),(c_w-i*per_w):(c_w+i*per_w)]
                x_pre = None
                if no_overlap and i > 1:
                    x_pre = x[:,:,(c_h-(i-1)*per_h):(c_h+(i-1)*per_h),(c_w-(i-1)*per_w):(c_w+(i-1)*per_w)] 
                    x_pad = F.pad(x_pre,(per_h,per_h,per_w,per_w),"constant",0)
                    x_curr = x_curr - x_pad
                avgpool = self.avg_pool(x_curr, x_pre)
                result.append(avgpool)

            else:
                if no_overlap and i > 1:
                    x_pre = x[:,:,(c_h-(i-1)*per_h):(c_h+(i-1)*per_h),(c_w-(i-1)*per_w):(c_w+(i-1)*per_w)]
                    pad_h = c_h-(i-1)*per_h
                    pad_w = c_w-(i-1)*per_w
                    # x_pad = F.pad(x_pre,(pad_h,pad_h,pad_w,pad_w),"constant",0)
                    if x_pre.size(2)+2*pad_h == H:
                        x_pad = F.pad(x_pre,(pad_h,pad_h,pad_w,pad_w),"constant",0)
                    else:
                        ep = H - (x_pre.size(2)+2*pad_h)
                        x_pad = F.pad(x_pre,(pad_h+ep,pad_h,pad_w+ep,pad_w),"constant",0)
                    x = x - x_pad
                avgpool = self.avg_pool(x, x_pre)
                result.append(avgpool)
        return torch.stack(result, dim=2)

    def avg_pool(self, x_curr, x_pre=None):
        h, w = x_curr.size(2), x_curr.size(3)
        if x_pre == None:
            h_pre = w_pre = 0.0
        else:
            h_pre, w_pre = x_pre.size(2), x_pre.size(3)
        pix_num = h*w - h_pre*w_pre
        avg = x_curr.flatten(start_dim=2).sum(dim=2).div_(pix_num)
        return avg

    def part_classifier(self, x):
        
        out_p = []
        for i in range(self.block):
            o_tmp = x[:,:,i].view(x.size(0),-1)
            name = 'classifier'+str(i)
            c = getattr(self, name)
            out_p.append(c(o_tmp))
        
        if not self.training:
            return torch.stack(out_p, dim=2)
        else:
            return out_p

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super(Mlp, self).__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1, 1)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1, 1)
        self.drop = nn.Dropout(drop)
        # init.kaiming_normal_(self.fc1.weight.data, a=0, mode='fan_in')
        # init.constant_(self.fc1.bias.data, 0.0)
        # init.kaiming_normal_(self.fc2.weight.data, a=0, mode='fan_in')
        # init.constant_(self.fc2.bias.data, 0.0)

    def forward(self, x):
            x = self.fc1(x)
            x = self.act(x)
            x = self.drop(x)
            x = self.fc2(x)
            x = self.drop(x)
            return x


class two_view_net(nn.Module):
    def __init__(self, class_num, droprate, stride = 1, pool = 'avg', share_weight = False, VGG16=False, LPN=False, block=4, decouple=False, swin=False, part=3):
        super(two_view_net, self).__init__()
        self.LPN = LPN
        self.block = block
        self.part = part
        self.decouple = decouple
        self.pool=pool
        self.sqr = True # if the satellite image is square ring partition and the ground image is row partition, self.sqr is True. Otherwise it is False.
        if LPN:
            self.model_1 = ft_net_cvusa_LPN_R(class_num, stride=stride, pool=pool, block=block, decouple=decouple)
            self.block = self.model_1.block
        else:
            self.model_1 = new_ft_net(class_num, stride=stride, pool=pool, decouple=decouple, block=block, part=part)
            self.model_1.classifier = nn.Sequential()
        if share_weight:
            self.model_2 = self.model_1
        else:
            if LPN:
                self.model_2 =  ft_net_cvusa_LPN(class_num, stride = stride, pool = pool, block=block, row = self.sqr, decouple=decouple)
            else:
                self.model_2 = new_ft_net(class_num, stride=stride, pool=pool, decouple=decouple, block=block, part=part)
                self.model_2.classifier = nn.Sequential()
        if LPN or self.pool=='lpn':
            if pool == 'avg+max':
                for i in range(self.block):
                    name = 'classifier'+str(i)
                    setattr(self, name, ClassBlock(4096, class_num, droprate))
            else:
                for i in range(self.block):
                    name = 'classifier'+str(i)
                    setattr(self, name, ClassBlock(2048, class_num, droprate))
        else:
            for i in range(self.block):
                name = 'classifier' + str(i)
                setattr(self, name, ClassBlock(1024, class_num, droprate))
            # self.classifier = ClassBlock(2048, class_num, droprate)
            if pool =='avg+max':
                self.classifier = ClassBlock(4096, class_num, droprate)
            if VGG16:
                self.classifier = ClassBlock(512, class_num, droprate)
                # self.classifier = ClassBlock(4096, class_num, droprate, num_bottleneck=512) #safa 情况下
                if pool =='avg+max':
                    self.classifier = ClassBlock(1024, class_num, droprate)

    def forward(self, x1, x2):
        if self.LPN or self.pool=='lpn':
            if x1 is None:
                y1 = None
            else:
                x1 = self.model_1(x1)
                if self.decouple:
                    y1 = self.part_classifier(x1[0])
                else:
                    y1 = self.part_classifier(x1)

            if x2 is None:
                y2 = None
            else:
                x2 = self.model_2(x2)
                if self.decouple:
                    y2 = self.part_classifier(x2[0])
                else:
                    y2 = self.part_classifier(x2)
        else:
            if x1 is None:
                y1 = None
            else:
                # x1 = self.vgg1.features(x1)
                x1 = self.model_1(x1)
                y1 = []
                for i in range(len(x1)):
                    name = 'classifier' + str(i)
                    c = getattr(self, name)
                    cun_x = c(x1[i])
                    # cun_x = self.classifier(x1[i])
                    y1.append(cun_x)

            if x2 is None:
                y2 = None
            else:
                # x2 = self.vgg2.features(x2)
                x2 = self.model_2(x2)
                y2 = []
                for i in range(len(x2)):
                    name = 'classifier' + str(i)
                    c = getattr(self, name)
                    cun_x = c(x2[i])
                    # cun_x = self.classifier(x2[i])
                    y2.append(cun_x)
        if self.decouple:
            return [y1, x1[1]], [y2, x2[1]]
        return y1, y2

    def part_classifier(self, x):
        part = {}
        predict = {}
        for i in range(self.block):
            # part[i] = torch.squeeze(x[:,:,i])
            part[i] = x[:,:,i].view(x.size(0),-1)
            name = 'classifier'+str(i)
            c = getattr(self, name)
            predict[i] = c(part[i])
        y = []
        for i in range(self.block):
            y.append(predict[i])
        if not self.training:
            return torch.stack(y, dim=2)
        return y

class three_view_net(nn.Module):
    def __init__(self, class_num, droprate, stride = 1, pool = 'avg', share_weight = False, VGG16=False, LPN=False, block=2, decouple=False, swin=False, part=3):
        super(three_view_net, self).__init__()
        self.LPN = LPN
        self.block = block
        self.decouple = decouple
        self.pool = pool
        self.swin = swin
        self.part = part
        self.sqr = True  # if the satellite image is square ring partition and the ground image is row partition, self.sqr is True. Otherwise it is False.
        # resnet50 LPN cvusa/cvact
        if LPN:
            self.model_1 = ft_net_cvusa_LPN_R(class_num, stride=stride, pool=pool, block=block, decouple=decouple)
            self.model_2 = ft_net_cvusa_LPN_R(class_num, stride=stride, pool=pool, block=block, decouple=decouple)
            self.block = self.model_1.block
        else:
            self.model_1 = new_ft_net(class_num, stride=stride, pool=pool, decouple=decouple, block=block, part=part)
            #self.model_1 = ft_net(class_num, stride=stride, pool=pool, decouple=decouple, block=block)
            self.model_2 = new_ft_net(class_num, stride=stride, pool=pool, decouple=decouple, block=block, part=part)
            #self.model_2 = ft_net(class_num, stride=stride, pool=pool, decouple=decouple, block=block)
            self.model_1.classifier = nn.Sequential()
            self.model_2.classifier = nn.Sequential()
        if share_weight:
            self.model_3 = self.model_1
        else:
            if LPN:
                self.model_3 = ft_net_cvusa_LPN(class_num, stride=stride, pool=pool, block=block, row=self.sqr,
                                                decouple=decouple)
            else:
                self.model_3 = new_ft_net(class_num, stride=stride, pool=pool, decouple=decouple, block=block, part=part)
                #self.model_3 = ft_net(class_num, stride=stride, pool=pool, decouple=decouple, block=block)
                self.model_3.classifier = nn.Sequential()
        if LPN or self.pool == 'lpn':
            if pool == 'avg+max':
                for i in range(self.block):
                    name = 'classifier' + str(i)
                    setattr(self, name, ClassBlock(4096, class_num, droprate))
            else:
                for i in range(self.block):
                    name = 'classifier' + str(i)
                    setattr(self, name, ClassBlock(2048, class_num, droprate))
            # self.classifier = ClassBlock(1024, class_num, droprate)
        else:
            for i in range(self.block):
                name = 'classifier' + str(i)
                setattr(self, name, ClassBlock(1024, class_num, droprate))
            #self.classifier = ClassBlock(2048, class_num, droprate)
            if pool == 'avg+max':
                self.classifier = ClassBlock(4096, class_num, droprate)
            if VGG16:
                self.classifier = ClassBlock(512, class_num, droprate)
                # self.classifier = ClassBlock(4096, class_num, droprate, num_bottleneck=512) #safa 情况下
                if pool == 'avg+max':
                    self.classifier = ClassBlock(1024, class_num, droprate)

    def forward(self, x1, x2, x3, x4 = None): # x4 is extra data
        if self.LPN:
            if x1 is None:
                y1 = None
            else:
                x1 = self.model_1(x1)
                y1 = self.part_classifier(x1)

            if x2 is None:
                y2 = None
            else:
                x2 = self.model_2(x2)
                y2 = self.part_classifier(x2)

            if x3 is None:
                y3 = None
            else:
                x3 = self.model_3(x3)
                y3 = self.part_classifier(x3)

            if x4 is None:
                return y1, y2, y3
            else:
                x4 = self.model_2(x4)
                y4 = self.part_classifier(x4)
                return y1, y2, y3, y4
        else:
            if x1 is None:
                y1 = None
            else:
                x1 = self.model_1(x1)
                y1 = []
                for i in range(len(x1)):
                    name = 'classifier' + str(i)
                    c = getattr(self, name)
                    cun_x = c(x1[i])
                    # cun_x = self.classifier(x1[i])
                    y1.append(cun_x)
                #y1 = self.classifier(x1)

            if x2 is None:
                y2 = None
            else:
                x2 = self.model_2(x2)
                y2 = []
                for i in range(len(x2)):
                    name = 'classifier' + str(i)
                    c = getattr(self, name)
                    cun_x = c(x2[i])
                    # cun_x = self.classifier(x2[i])
                    y2.append(cun_x)
                #y2 = self.classifier(x2)

            if x3 is None:
                y3 = None
            else:
                x3 = self.model_3(x3)
                y3 = []
                for i in range(len(x3)):
                    name = 'classifier' + str(i)
                    c = getattr(self, name)
                    cun_x = c(x3[i])
                    # cun_x = self.classifier(x3[i])
                    y3.append(cun_x)
                #y3 = self.classifier(x3)

            if x4 is None:
                return y1, y2, y3
                #return x1, x2, x3
            else:
                x4 = self.model_2(x4)
                #y4 = self.classifier(x4)
                # return y1, y2, y3, y4
                return x1, x2, x3, x4

    def part_classifier(self, x):
        part = {}
        predict = {}
        for i in range(self.block):
            part[i] = x[:,:,i].view(x.size(0),-1)
            # part[i] = torch.squeeze(x[:,:,i])
            name = 'classifier'+str(i)
            c = getattr(self, name)
            predict[i] = c(part[i])
        y = []
        for i in range(self.block):
            y.append(predict[i])
        if not self.training:
            return torch.stack(y, dim=2)
        return y


'''
# debug model structure
# Run this code with:
python model.py
'''
if __name__ == '__main__':
# Here I left a simple forward function.
# Test the model, before you train it. 
    # net = two_view_net(701, droprate=0.5, pool='avg', stride=1, VGG16=True, LPN=True, block=8, decouple=True)
    # net = ft_net_swin_base(701, droprate=0.5, decouple=False)
    # net = three_view_net(701, droprate=0.5, stride=1, share_weight=True, VGG16=False, LPN=True, block=4, decouple=False)
    # net = ft_net_LPN(701,0.75,1,block=4)
    # net.eval()

    # net = ft_net_VGG16_LPN_R(701)
    # net = ft_net_cvusa_LPN(701, stride=1)
    net = ft_net_swin(701, droprate=0.75, decouple=True)
    print(net)

    input = Variable(torch.FloatTensor(2, 3, 224, 224))
    output1 = net(input)[0]
    # output1,output2 = net(input,input)
    # output1,output2,output3 = net(input,input,input)
    # output1 = net(input,decouple=False)
    # print('net output size:')
    print(output1.shape)
    # print(output.shape)
    # for i in range(len(output1)):
    #     print(output1[i].shape)
    # x = torch.randn(2,512,8,8)
    # x_shape = x.shape
    # pool = AzimuthPool2d(x_shape, 8)
    # out = pool(x)
    # print(out.shape)
