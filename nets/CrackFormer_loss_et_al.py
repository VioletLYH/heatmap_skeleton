import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F



def CE_Loss(inputs, target, cls_weights, num_classes=21):
    n, c, h, w = inputs.size()
    nt, ht, wt = target.size()
    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)

    temp_inputs = inputs.transpose(1, 2).transpose(2, 3).contiguous().view(-1, c)
    temp_target = target.view(-1)

    CE_loss = nn.CrossEntropyLoss(weight=cls_weights, ignore_index=num_classes)(temp_inputs, temp_target)
    return CE_loss


def Focal_Loss(pred, target, alpha=0.25, gamma=2.0, reduction="mean",upsample=True):
    """
        Focal Loss 函数
        pred: [B,C,H,W] logits (未过sigmoid)
        target: [B,C,H,W] float, heatmap (0~1)
        upsample: 是否把 pred 上采样到 target 的大小
        """
    if upsample and pred.shape[2:] != target.shape[2:]:
        pred = F.interpolate(pred, size=target.shape[2:], mode="bilinear", align_corners=False)

    pred_sigmoid = torch.sigmoid(pred)
    pt = pred_sigmoid * target + (1 - pred_sigmoid) * (1 - target)  # p_t

    focal_weight = (alpha * target + (1 - alpha) * (1 - target)) * (1 - pt).pow(gamma)

    bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    loss = focal_weight * bce

    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss


def Dice_loss(pred, target, eps=1e-6):
    pred = torch.sigmoid(pred)   # [B,2,H,W]
    num  = 2 * (pred * target).sum(dim=(2,3))
    den  = pred.sum(dim=(2,3)) + target.sum(dim=(2,3)) + eps
    return 1 - (num / den).mean()


def weights_init(net, init_type='normal', init_gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and classname.find('Conv') != -1:
            if init_type == 'normal':
                torch.nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                torch.nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                torch.nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                torch.nn.init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
        elif classname.find('BatchNorm2d') != -1:
            torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
            torch.nn.init.constant_(m.bias.data, 0.0)

    print('initialize network with %s type' % init_type)
    net.apply(init_func)


def get_lr_scheduler(lr_decay_type, lr, min_lr, total_iters, warmup_iters_ratio=0.1, warmup_lr_ratio=0.1,
                     no_aug_iter_ratio=0.3, step_num=10):
    def yolox_warm_cos_lr(lr, min_lr, total_iters, warmup_total_iters, warmup_lr_start, no_aug_iter, iters):
        if iters <= warmup_total_iters:
            # lr = (lr - warmup_lr_start) * iters / float(warmup_total_iters) + warmup_lr_start
            lr = (lr - warmup_lr_start) * pow(iters / float(warmup_total_iters), 2) + warmup_lr_start
        elif iters >= total_iters - no_aug_iter:
            lr = min_lr
        else:
            lr = min_lr + 0.5 * (lr - min_lr) * (
                    1.0 + math.cos(
                math.pi * (iters - warmup_total_iters) / (total_iters - warmup_total_iters - no_aug_iter))
            )
        return lr

    def step_lr(lr, decay_rate, step_size, iters):
        if step_size < 1:
            raise ValueError("step_size must above 1.")
        n = iters // step_size
        out_lr = lr * decay_rate ** n
        return out_lr

    if lr_decay_type == "cos":
        warmup_total_iters = min(max(warmup_iters_ratio * total_iters, 1), 3)
        warmup_lr_start = max(warmup_lr_ratio * lr, 1e-6)
        no_aug_iter = min(max(no_aug_iter_ratio * total_iters, 1), 15)
        func = partial(yolox_warm_cos_lr, lr, min_lr, total_iters, warmup_total_iters, warmup_lr_start, no_aug_iter)
    else:
        decay_rate = (min_lr / lr) ** (1 / (step_num - 1))
        step_size = total_iters / step_num
        func = partial(step_lr, lr, decay_rate, step_size)

    return func


def set_optimizer_lr(optimizer, lr_scheduler_func, epoch):
    lr = lr_scheduler_func(epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def image_recon_loss(img, pred, re_weight=0.5):  # 计算Lrec

    if pred.size()[2:] != img.size()[2:]:
        pred = F.interpolate(pred, img.size()[2:], mode='bilinear', align_corners=False)
    recon_loss = F.mse_loss(pred, img) * re_weight

    return recon_loss


def feature_affinity_loss(seg_feats, sr_feats, fa_weight=1., eps=1e-6):
    if seg_feats.size()[2:] != sr_feats.size()[2:]:
        sr_feats = F.interpolate(sr_feats, seg_feats.size()[2:], mode='bilinear', align_corners=False)
    loss = dict()
    # flatten:
    seg_feats_flatten = torch.flatten(seg_feats, start_dim=2)
    sr_feats_flatten = torch.flatten(sr_feats, start_dim=2)
    # L2 norm
    seg_norm = torch.norm(seg_feats_flatten, p=2, dim=2, keepdim=True)
    sr_norm = torch.norm(sr_feats_flatten, p=2, dim=2, keepdim=True)  # 计算Lsr
    # similiarity
    seg_feats_flatten = seg_feats_flatten / (seg_norm + eps)
    sr_feats_flatten = sr_feats_flatten / (sr_norm + eps)
    seg_sim = torch.matmul(seg_feats_flatten.permute(0, 2, 1), seg_feats_flatten)
    sr_sim = torch.matmul(sr_feats_flatten.permute(0, 2, 1), sr_feats_flatten)  # 计算Lsd
    # L1 loss
    loss = F.l1_loss(seg_sim, sr_sim.detach()) * fa_weight
    return loss










