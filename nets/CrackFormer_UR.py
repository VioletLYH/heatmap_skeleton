# ---------------------------------------------------------------
# Copyright (c) 2021, NVIDIA Corporation. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# ---------------------------------------------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
from .stdc import ShallowNet
from .backbone_deep import mit_deep_b0, mit_deep_b1, mit_deep_b2, mit_deep_b3, mit_deep_b4, mit_deep_b5



class MLP(nn.Module):
    """
    Linear Embedding
    """

    def __init__(self, input_dim=2048, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(input_dim, embed_dim)

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        x = self.proj(x)
        return x


class ConvModule(nn.Module):
    def __init__(self, c1, c2, kernel_size=1, stride=1, padding=0, group=1, act=True):
        super(ConvModule, self).__init__()
        self.conv = nn.Conv2d(c1, c2, kernel_size, stride, padding, groups=group, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=0.001, momentum=0.03)
        self.act = nn.ReLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def fuseforward(self, x):
        return self.act(self.conv(x))


class Lap_Pyramid_Conv(nn.Module):
    def __init__(self, num_high=3, gauss_chl=3):
        super(Lap_Pyramid_Conv, self).__init__()

        self.num_high = num_high
        self.gauss_chl = gauss_chl
        self.gauss_kernel = self.gauss_kernel()

    def gauss_kernel(self, device=torch.device('cuda')):
        gauss_kernel_pym = torch.tensor([[1., 4., 6., 4., 1],
                                         [4., 16., 24., 16., 4.],
                                         [6., 24., 36., 24., 6.],
                                         [4., 16., 24., 16., 4.],
                                         [1., 4., 6., 4., 1.]])
        gauss_kernel_pym /= 256.
        gauss_kernel_pym = gauss_kernel_pym.repeat(self.gauss_chl, 1, 1, 1)
        gauss_kernel_pym = gauss_kernel_pym.to(device)
        return gauss_kernel_pym

    def downsample(self, x):
        return x[:, :, ::2, ::2]

    def upsample(self, x):
        cc = torch.cat([x, torch.zeros(x.shape[0], x.shape[1], x.shape[2], x.shape[3], device=x.device)], dim=3)
        cc = cc.view(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3])
        cc = cc.permute(0, 1, 3, 2)
        cc = torch.cat([cc, torch.zeros(x.shape[0], x.shape[1], x.shape[3], x.shape[2] * 2, device=x.device)], dim=3)
        cc = cc.view(x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2)
        x_up = cc.permute(0, 1, 3, 2)
        return self.conv_gauss(x_up, 4 * self.gauss_kernel)

    def conv_gauss(self, img, kernel):
        img = torch.nn.functional.pad(img, (2, 2, 2, 2), mode='reflect')
        out = torch.nn.functional.conv2d(img, kernel, groups=img.shape[1])
        return out

    def pyramid_decom(self, img):
        current = img
        pyr = []
        for _ in range(self.num_high):
            filtered = self.conv_gauss(current, self.gauss_kernel)
            down = self.downsample(filtered)
            up = self.upsample(down)
            if up.shape[2] != current.shape[2] or up.shape[3] != current.shape[3]:
                up = nn.functional.interpolate(up, size=(current.shape[2], current.shape[3]))
            diff = current - up
            pyr.append(diff)
            current = down
        return pyr


class DeepHead(nn.Module):
    """
    SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers
    """

    def __init__(self, num_classes=20, in_channels=[32, 64, 160, 256], embedding_dim=768, dropout_ratio=0.1):
        super(DeepHead, self).__init__()
        c1_in_channels, c2_in_channels, c3_in_channels, c4_in_channels = in_channels

        self.linear_c3 = MLP(input_dim=c3_in_channels, embed_dim=embedding_dim)
        self.linear_c2 = MLP(input_dim=c2_in_channels, embed_dim=embedding_dim)
        self.linear_c1 = MLP(input_dim=c1_in_channels, embed_dim=embedding_dim)

        self.linear_pred = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout_ratio)

    def forward(self, inputs):
        c1, c2, c3 = inputs

        n, _, h, w = c3.shape
        # _c4 = self.linear_c4(c4)
        # _c4 = _c4.permute(0,2,1)
        # _c4 = _c4.reshape(n, -1, c4.shape[2], c4.shape[3])
        # _c4 = F.interpolate(_c4, size=c1.size()[2:], mode='bilinear', align_corners=False)
        # _c3 = self.linear_c3(c3).permute(0, 2, 1).reshape(n, -1, c3.shape[2], c3.shape[3])
        #
        # _c2 = self.linear_c2(c2).permute(0, 2, 1).reshape(n, -1, c2.shape[2], c2.shape[3])
        #
        # _c1 = self.linear_c1(c1).permute(0, 2, 1).reshape(n, -1, c1.shape[2], c1.shape[3])
        # # 通过MLP将四个特征图堆叠为2,256,112,112尺寸
        #
        # _c3 = self.dropout(_c3)
        # _c2 = self.dropout(_c2)
        # _c1 = self.dropout(_c1)
        # # 通过1×1卷积核改变通道数
        # _c3 = self.linear_pred(_c3)
        # _c2 = self.linear_pred(_c2)
        # _c1 = self.linear_pred(_c1)
        return c1, c2, c3
        # return _c1, _c2, _c3


class DeepBranch(nn.Module):
    def __init__(self, num_classes=21, phi='b0', embedding_dim=768, pretrained=False):
        super(DeepBranch, self).__init__()
        self.in_channels = {
            'b0': [32, 64, 160, 256], 'b1': [64, 128, 320, 512], 'b2': [64, 128, 320, 512],
            'b3': [64, 128, 320, 512], 'b4': [64, 128, 320, 512], 'b5': [64, 128, 320, 512],
        }[phi]
        self.backbone = {
            'b0': mit_deep_b0, 'b1': mit_deep_b1, 'b2': mit_deep_b2,
            'b3': mit_deep_b3, 'b4': mit_deep_b4, 'b5': mit_deep_b5,
        }[phi](pretrained)
        self.embedding_dim = {
            'b0': 256, 'b1': 256, 'b2': 768,
            'b3': 768, 'b4': 768, 'b5': 768,
        }[phi]
        self.linear_pred = nn.Conv2d(embedding_dim, num_classes, kernel_size=1)
        self.decode_head = DeepHead(num_classes, self.in_channels, self.embedding_dim)

    def forward(self, inputs):
        feat32 = self.backbone.forward(inputs)
        feat32 = self.decode_head.forward(feat32)
        return feat32[2]

class ShallowBranch(nn.Module):
    def __init__(self, num_classes=21, phi='b0', pretrained=False, **kwargs):
        super(ShallowBranch, self).__init__()
        self.phi = phi
        self.pretrained = pretrained
        self.in_channels = {
            'b0': [32, 64, 160, 256], 'b1': [64, 128, 320, 512], 'b2': [64, 128, 320, 512],
            'b3': [64, 128, 320, 512], 'b4': [64, 128, 320, 512], 'b5': [64, 128, 320, 512],
        }[phi]
        self.backbone =ShallowNet(in_channels=6,
                                   pretrain_model="pretrained_weight/STDCNet813M_73.91.tar")
        self.embedding_dim = {
            'b0': 256, 'b1': 256, 'b2': 768,
            'b3': 768, 'b4': 768, 'b5': 768,
        }[phi]
        # self.decode_head = ShallowHead(num_classes, self.in_channels, self.embedding_dim)
        # self.decode_head_feat8 = ShallowHead(num_classes, self.in_channels, self.embedding_dim[0])
        # self.decode_head_feat16 = ShallowHead(num_classes, self.in_channels, self.embedding_dim[1])
        self.Lap_Pyramid_Conv = Lap_Pyramid_Conv()
        self.feat8_head = ConvModule(256, self.in_channels[1], kernel_size=3, stride=1, padding=1)
        self.feat16_head = ConvModule(512, self.in_channels[2], kernel_size=3, stride=1, padding=1)
    def forward(self, img):
        # 高斯转换
        prymaid_results = self.Lap_Pyramid_Conv.pyramid_decom(img)
        high_residual_1 = prymaid_results[0]
        high_residual_2 = F.interpolate(prymaid_results[1], prymaid_results[0].size()[2:], mode='bilinear',
                                        align_corners=False)
        # 两个高斯变换堆叠
        img_cat = torch.cat([high_residual_1, high_residual_2], dim=1)
        # 计算1/8和1/16计算图
        # feat = self.backbone.forward(img_cat)
        feat8, feat16 = self.backbone(img_cat)
        feat8 = self.feat8_head(feat8)
        feat16 = self.feat16_head(feat16)

        return feat8, feat16, high_residual_1, high_residual_2

class CrackFormer_UR(nn.Module):
    def __init__(self, num_classes=21, phi='b0', pretrained=False, **kwargs):
        super(CrackFormer_UR, self).__init__()
        self.pretrained = pretrained
        self.phi = phi
        self.channels = {
            'b0': [32, 64, 160, 256], 'b1': [64, 128, 320, 512], 'b2': [64, 128, 320, 512],
            'b3': [64, 128, 320, 512], 'b4': [64, 128, 320, 512], 'b5': [64, 128, 320, 512],
        }[phi][1]
        self.DeepBranch = DeepBranch(num_classes=num_classes, phi=self.phi, pretrained=self.pretrained)
        self.ShallowBranch = ShallowBranch(num_classes=num_classes, phi=self.phi, pretrained=self.pretrained)
        self.fuse = fuse(channels=self.channels, num_classes=num_classes,phi=self.phi)
        self.dropout = 0.1

    def forward(self, imgs):
        H, W = imgs.size(2), imgs.size(3)
        imgs_deep = nn.functional.interpolate(imgs, size=[imgs.shape[-2] // 4,
                                                          imgs.shape[-1] // 4])
        imgs_shallow = imgs
        feat32 = self.DeepBranch.forward(imgs_deep)
        feat8, feat16, high_residual_1, high_residual_2 = self.ShallowBranch.forward(imgs_shallow)
        output_8, output_32, output_feats, output_sr,fused_feat_8,fused_feat_16  = self.fuse.forward(feat8, feat16, feat32)
        output_8  = F.interpolate(output_8, size=(H, W), mode='bilinear', align_corners=True)
        outputs={
                 'output_8':output_8,
                 'output_32':output_32,
                 'output_feats':output_feats,
                 'output_sr':output_sr,
                 'high_residual_1':high_residual_1,
                 'high_residual_2':high_residual_2}
        return outputs

class CrackFormer_UR_CAM(nn.Module):
    def __init__(self, num_classes=21, phi='b0', pretrained=False, **kwargs):
        super(CrackFormer_UR_CAM, self).__init__()
        self.pretrained = pretrained
        self.phi = phi
        self.channels = {
            'b0': [32, 64, 160, 256], 'b1': [64, 128, 320, 512], 'b2': [64, 128, 320, 512],
            'b3': [64, 128, 320, 512], 'b4': [64, 128, 320, 512], 'b5': [64, 128, 320, 512],
        }[phi][1]
        self.DeepBranch = DeepBranch(num_classes=num_classes, phi=self.phi, pretrained=self.pretrained)
        self.ShallowBranch = ShallowBranch(num_classes=num_classes, phi=self.phi, pretrained=self.pretrained)
        self.fuse = fuse(channels=self.channels, num_classes=num_classes,phi=self.phi)
        self.dropout = 0.1

    def forward(self, imgs):
        H, W = imgs.size(2), imgs.size(3)
        imgs_deep = nn.functional.interpolate(imgs, size=[imgs.shape[-2] // 4,
                                                          imgs.shape[-1] // 4])
        imgs_shallow = imgs
        feat32 = self.DeepBranch.forward(imgs_deep)
        feat8, feat16, high_residual_1, high_residual_2 = self.ShallowBranch.forward(imgs_shallow)
        output_8, output_32, output_feats, output_sr,fused_feat_8,fused_feat_16  = self.fuse.forward(feat8, feat16, feat32)
        output_8  = F.interpolate(output_8, size=(H, W), mode='bilinear', align_corners=True)
        outputs={
                 'fused_feat_8':fused_feat_8,
                 'fused_feat_16':fused_feat_16,
                 'feat8':feat8,
                 'feat16':feat16,
                 'feat32':feat32}
        return outputs


class ChannelAtt(nn.Module):
    """nn.sequential(conv_bn_relu
    .mean
    .conv_1*1)
    """

    def __init__(self, in_channels, out_channels, **kwargs):
        super(ChannelAtt, self).__init__()
        self.conv_bn_relu = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(num_features=out_channels),
            nn.ReLU()
        )
        self.conv_1x1 = nn.Sequential(
            nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(num_features=out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        """Forward function."""
        feat = self.conv_bn_relu(x)
        atten = torch.mean(feat, dim=(2, 3), keepdim=True)
        atten = self.conv_1x1(atten)
        return feat, atten


class RAF16(nn.Module):
    def __init__(self, channels=128, phi='b0', r=16):  # r
        super(RAF16, self).__init__()
        self.r = r
        self.att_channels = {
            'b0': [32, 64, 160, 256], 'b1': [64, 128, 320, 512], 'b2': [64, 128, 320, 512],
            'b3': [64, 128, 320, 512], 'b4': [64, 128, 320, 512], 'b5': [64, 128, 320, 512],
        }[phi]
        self.spatial_att_in_channel=self.att_channels[2]
        self.context_att_in_channel = self.att_channels[2]
        self.g1 = nn.Parameter(torch.zeros(1))
        self.g2 = nn.Parameter(torch.zeros(1))
        self.spatial_mlp = nn.Sequential(nn.Linear(r*r, channels), nn.ReLU(), nn.Linear(channels, channels))
        self.spatial_att = ChannelAtt(self.spatial_att_in_channel, channels)
        self.context_mlp = nn.Sequential(*[nn.Linear(r*r, channels), nn.ReLU(), nn.Linear(channels, channels)])
        self.context_att = ChannelAtt(self.context_att_in_channel, channels)
        self.context_head = ConvModule(channels, channels, kernel_size=3, stride=1, padding=1)
        self.smooth = ConvModule(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, feat16, feat32):
        # **_att: B x C x 1 x 1
        # sp从320转化为128
        s16_feat, s16_att = self.spatial_att(feat16)
        # sp从512转化为128
        c32_feat, c32_att = self.context_att(feat32)

        b, c, h, w = s16_att.size()
        s16_att_split = s16_att.view(b, self.r, c // self.r)
        c32_att_split = c32_att.view(b, self.r, c // self.r)
        chl_affinity = torch.bmm(s16_att_split, c32_att_split.permute(0, 2, 1))
        chl_affinity = chl_affinity.view(b, -1)

        sp16_mlp_out = F.relu(self.spatial_mlp(chl_affinity))
        co32_mlp_out = F.relu(self.context_mlp(chl_affinity))
        re_s16_att = torch.sigmoid(s16_att + self.g1 * sp16_mlp_out.unsqueeze(-1).unsqueeze(-1))
        re_c32_att = torch.sigmoid(c32_att + self.g2 * co32_mlp_out.unsqueeze(-1).unsqueeze(-1))
        c32_feat = torch.mul(c32_feat, re_c32_att)
        s16_feat = torch.mul(s16_feat, re_s16_att)
        # 最后c_feat上采样至s_feat后加和输出
        c32_feat = F.interpolate(c32_feat, s16_feat.size()[2:], mode='bilinear', align_corners=False)
        c32_feat = self.context_head(c32_feat)
        out = self.smooth(s16_feat + c32_feat)
        return s16_feat, c32_feat, out


class RAF8(nn.Module):
    def __init__(self, channels=128, phi='b0', r=16):  # ext可以认为是最后上采样倍数
        super(RAF8, self).__init__()
        self.r = r
        self.att_channels = {
            'b0': [32, 64, 160, 256], 'b1': [64, 128, 320, 512], 'b2': [64, 128, 320, 512],
            'b3': [64, 128, 320, 512], 'b4': [64, 128, 320, 512], 'b5': [64, 128, 320, 512],
        }[phi]
        self.spatial_att_in_channel=self.att_channels[1]
        self.context_att_in_channel = self.att_channels[1]
        self.g1 = nn.Parameter(torch.zeros(1))
        self.g2 = nn.Parameter(torch.zeros(1))
        self.spatial_mlp = nn.Sequential(nn.Linear(r*r, channels), nn.ReLU(), nn.Linear(channels, channels))
        self.spatial_att = ChannelAtt(self.spatial_att_in_channel, channels)
        self.context_mlp = nn.Sequential(*[nn.Linear(r*r, channels), nn.ReLU(), nn.Linear(channels, channels)])
        self.context_att = ChannelAtt(self.context_att_in_channel, channels)
        self.context_head = ConvModule(channels, channels, kernel_size=3, stride=1, padding=1)
        self.smooth = ConvModule(channels, channels, kernel_size=3, stride=1, padding=1)
    def forward(self, feat16, feat32):
        # **_att: B x C x 1 x 1
        # sp从320转化为128
        s16_feat, s16_att = self.spatial_att(feat16)
        # sp从512转化为128
        c32_feat, c32_att = self.context_att(feat32)

        b, c, h, w = s16_att.size()
        s16_att_split = s16_att.view(b, self.r, c // self.r)
        c32_att_split = c32_att.view(b, self.r, c // self.r)
        chl_affinity = torch.bmm(s16_att_split, c32_att_split.permute(0, 2, 1))
        chl_affinity = chl_affinity.view(b, -1)

        sp16_mlp_out = F.relu(self.spatial_mlp(chl_affinity))
        co32_mlp_out = F.relu(self.context_mlp(chl_affinity))
        re_s16_att = torch.sigmoid(s16_att + self.g1 * sp16_mlp_out.unsqueeze(-1).unsqueeze(-1))
        re_c32_att = torch.sigmoid(c32_att + self.g2 * co32_mlp_out.unsqueeze(-1).unsqueeze(-1))
        c32_feat = torch.mul(c32_feat, re_c32_att)
        s16_feat = torch.mul(s16_feat, re_s16_att)
        # 最后c_feat上采样至s_feat后加和输出
        c32_feat = F.interpolate(c32_feat, s16_feat.size()[2:], mode='bilinear', align_corners=False)
        c32_feat = self.context_head(c32_feat)
        out = self.smooth(s16_feat + c32_feat)
        return s16_feat, c32_feat, out

class fuse(nn.Module):
    def __init__(self, num_classes, phi,  channels, **kwargs):
        super(fuse, self).__init__(**kwargs)
        self.channels = channels
        self.phi= phi
        self.num_classes = num_classes
        self.fuse8 = RAF8(channels=self.channels, phi=self.phi, r=16)
        self.fuse16 = RAF16(channels=self.channels, phi=self.phi, r=16)
        self.conv_seg = SegmentationHead(self.channels, self.channels // 2, num_classes)
        self.dropout_ratio = 0.1
        self.dropout = nn.Dropout2d(self.dropout_ratio)
        self.conv_seg_aux_16 = SegmentationHead(self.channels, self.channels // 2, num_classes, kernel_size=1)
        self.conv_seg_aux_8 = SegmentationHead(self.channels, self.channels // 2, num_classes, kernel_size=1)
        self.conv_seg = SegmentationHead(self.channels, self.channels // 2, num_classes, kernel_size=1)
        self.sr_decoder = SRDecoder(num_classes=self.num_classes, channels=self.channels, phi=self.phi, up_lists=[4, 2, 2])
        self.cls_seg_32 = cls_seg(num_classes=num_classes, in_channels=160)
        self.cls_seg_8 = cls_seg(num_classes=num_classes, in_channels=self.channels)
        self.cls_seg_224 = cls_seg(num_classes=num_classes, in_channels=self.channels)

    def forward(self, feat8, feat16, feat32):
        """Forward function."""

        _, aux_feat16, fused_feat_16 = self.fuse16(feat16, feat32)
        # stage 2
        _, aux_feat8, fused_feat_8 = self.fuse8(feat8, fused_feat_16)

        output_8 =self.cls_seg_8(fused_feat_8)

        output_feats, output_sr = self.sr_decoder.forward(feat32, fa=True) # 这里对1/32计算图做16倍上采样并做一个恢复原图
        #将128通道改为通道数为num_classes
        output_feats = self.cls_seg_224(output_feats)
        output_32 = self.cls_seg_32(feat32)
        return output_8, output_32, output_feats, output_sr,fused_feat_8,fused_feat_16


class cls_seg(nn.Module):
    def __init__(self, num_classes, in_channels, **kwargs):
        super(cls_seg, self).__init__(**kwargs)
        self.in_channels = in_channels
        self.dropout_ratio = 0.1
        self.dropout = nn.Dropout2d(self.dropout_ratio)
        self.conv_seg = SegmentationHead(self.in_channels, self.in_channels // 2, num_classes, kernel_size=1)

    def forward(self, feat):
        feat = self.dropout(feat)
        output = self.conv_seg(feat)
        return output


class SegmentationHead(nn.Module):
    def __init__(self, in_channels, mid_channels, num_classes, *args, **kwargs):
        super(SegmentationHead, self).__init__()

        self.conv_bn_relu = ConvModule(in_channels, mid_channels, 3,
                                       stride=1,
                                       padding=1,
                                       )

        self.conv_out = nn.Conv2d(mid_channels, num_classes, kernel_size=1, bias=True)

    def forward(self, x):
        x = self.conv_bn_relu(x)
        x = self.conv_out(x)
        return x


class SRDecoder(nn.Module):
    # super resolution decoder
    def __init__(self, channels=128, phi='b0',up_lists=[2, 2, 2], num_classes=21, **kwargs):
        super(SRDecoder, self).__init__()
        self.sr_channels = {
            'b0': [32, 64, 160, 256], 'b1': [64, 128, 320, 512], 'b2': [64, 128, 320, 512],
            'b3': [64, 128, 320, 512], 'b4': [64, 128, 320, 512], 'b5': [64, 128, 320, 512],
        }[phi]
        self.conv1_inchannels = self.sr_channels[2]
        self.conv1 = ConvModule(self.conv1_inchannels, channels // 2, 3, stride=1, padding=1, )
        self.up1 = nn.Upsample(scale_factor=up_lists[0])
        self.conv2 = ConvModule(channels // 2, channels // 2, 3, stride=1, padding=1, )
        self.up2 = nn.Upsample(scale_factor=up_lists[1])
        self.conv3 = ConvModule(channels // 2, channels, 3, stride=1, padding=1)
        self.up3 = nn.Upsample(scale_factor=up_lists[2])
        self.conv_sr = SegmentationHead(channels, channels // 2, 3, kernel_size=1)#这里的num_classes表示RGB图片为3通道，用于输出sr


    def forward(self, x, fa=True):
        x = self.up1(x)
        x = self.conv1(x)
        x = self.up2(x)
        x = self.conv2(x)
        x = self.up3(x)
        feats = self.conv3(x)
        outs = self.conv_sr(feats)

        if fa:
            return feats, outs
        else:
            return outs
