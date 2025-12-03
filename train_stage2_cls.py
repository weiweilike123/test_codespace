# Copyright (c) 2021-2022, InterDigital Communications, Inc
# All rights reserved.
# Copyright (c) 2024, NJUVISION

# Redistribution and use in source and binary forms, with or without
# modification, are permitted (subject to the limitations in the disclaimer
# below) provided that the following conditions are met:

# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the name of InterDigital Communications, Inc nor the names of its
#   contributors may be used to endorse or promote products derived from this
#   software without specific prior written permission.
# * Neither the name of NJUVISION nor the names of its
#   contributors may be used to endorse or promote products derived from this
#   software without specific prior written permission.

# NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
# THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
# CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT
# NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
# OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
# OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
# ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import argparse
import math
import random
import shutil
import sys
import os
import time
import logging
from datetime import datetime
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import transforms
from timm.data.transforms import RandomResizedCropAndInterpolation
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
from timm.data.mixup import Mixup
from timm import create_model
from timm.data.constants import \
    IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from losses import RateDistortionLoss, compute_g_s_ratio_loss, compute_ratio
from ptflops import get_model_complexity_info

# Additional imports for saliency maps and knowledge distillation
import torch.nn.functional as F

from compressai.datasets.classification import build_dataset
from compressai.zoo import image_models


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    maxk = min(max(topk), output.size()[1])
    batch_size = target.size(0)
    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))
    return [correct[:min(k, maxk)].reshape(-1).float().sum(0) * 100. / batch_size for k in topk]


def str2bool(v):
    """
    Converts string to bool type; enables command line 
    arguments in the format of '--arg1 true --arg2 false'
    """
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


class AverageMeter:
    """Compute running average."""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        
        
class CustomDataParallel(nn.DataParallel):
    """Custom DataParallel to access the module methods."""

    def __getattr__(self, key):
        try:
            return super().__getattr__(key)
        except AttributeError:
            return getattr(self.module, key)


def init(args):
    base_dir = f'./checkpoints/train_stage2_cls/'
    os.makedirs(base_dir, exist_ok=True)

    return base_dir


def setup_logger(log_dir):
    log_formatter = logging.Formatter("%(asctime)s [%(levelname)-5.5s]  %(message)s")
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    log_file_handler = logging.FileHandler(log_dir, encoding='utf-8')
    log_file_handler.setFormatter(log_formatter)
    root_logger.addHandler(log_file_handler)

    log_stream_handler = logging.StreamHandler(sys.stdout)
    log_stream_handler.setFormatter(log_formatter)
    root_logger.addHandler(log_stream_handler)

    logging.info('Logging file is %s' % log_dir)


def configure_optimizers(net, args):
    """
    Main optimizer: 必须包含内置分类头（cls_head/cls_pool），以及你想微调的支路
                    （score_predictor / fastmlp / g_s* / scm/semantic 等）。
    Aux optimizer:  仅 *.quantiles。
    """

    # ---------- 0) 确保分类头的参数允许训练 ----------
    toggled = 0
    for name, p in net.named_parameters():
        if ("cls_head" in name) or ("cls_pool" in name):
            if not p.requires_grad:
                p.requires_grad = True
                toggled += 1
    logging.info(f"[optim] enabled requires_grad for {toggled} cls_head/cls_pool params")

    include_keys = (
        "cls_head", "cls_pool",           # —— 关键：内置分类头
        "score_predictor", "fastmlp",     # MPA 支路
        #"g_s",                            # 解码端 gating（可按需排除 g_s0）
        "scm", "semantic", "channel_mod"  # 语义通道调制（若命名不同，自行补充）
        # NEW: TQ-SAM modules
        "sc_se", "sc_sp", "q_embed", "sc_mhsa",
    )
    exclude_keys = ("g_s0.",)            # 可选：不训最浅层 gating

    main_param_names, aux_param_names = [], []

    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith(".quantiles"):
            aux_param_names.append(n)
        elif any(k in n for k in include_keys) and not any(k in n for k in exclude_keys):
            main_param_names.append(n)

    # ---------- 1) 兜底：按属性名再抓一次 ----------
    def _add_module_params_if_exist(module_name):
        if hasattr(net, module_name):
            for subn, p in getattr(net, module_name).named_parameters():
                full = f"{module_name}.{subn}"
                if p.requires_grad and full not in main_param_names:
                    main_param_names.append(full)
    _add_module_params_if_exist("cls_head")
    _add_module_params_if_exist("cls_pool")

    # ---------- 2) 兜底：自动侦测“输出维=类别数”的线性层当作分类头 ----------
    auto_added = 0
    for modn, m in net.named_modules():
        if isinstance(m, nn.Linear) and getattr(m, "out_features", None) == int(args.nb_classes):
            for pn, p in m.named_parameters(recurse=False):
                full = f"{modn}.{pn}"
                if p.requires_grad and full not in main_param_names:
                    main_param_names.append(full)
                    auto_added += 1
    if auto_added > 0:
        logging.info(f"[optim] auto-added {auto_added} linear params with out_features==nb_classes")

    params_dict = dict(net.named_parameters())
    main_param_names = sorted(set(main_param_names))
    aux_param_names  = sorted(set(aux_param_names))

    # ---------- 3) 分组学习率：分类头用更大 LR ----------
    head_names = [n for n in main_param_names if n.startswith("cls_head") or n.startswith("cls_pool")]
    # 如果按名字没抓到，但通过“自动侦测”抓到了线性分类层，也并到 head_names 里
    for n in main_param_names:
        if any(s in n for s in ("classifier", "class_head")) and n not in head_names:
            head_names.append(n)
    body_names = [n for n in main_param_names if n not in head_names]

    param_groups = []
    if head_names:
        param_groups.append({"params": [params_dict[n] for n in head_names],
                             "lr": float(args.learning_rate) * 5.0})
    if body_names:
        param_groups.append({"params": [params_dict[n] for n in body_names],
                             "lr": float(args.learning_rate)})

    # —— 强诊断：task_idx==1 时必须抓到分类头
    if int(getattr(args, "task_idx", 1)) == 1 and len(head_names) == 0:
        logging.error("[optim] No classification-head params were added! "
                      "Check naming (cls_head/cls_pool) or rely on the auto-detector above.")

    if not param_groups:  # 防意外筛空
        param_groups = [{"params": [p for n, p in net.named_parameters()
                                    if p.requires_grad and not n.endswith(".quantiles")],
                         "lr": float(args.learning_rate)}]

    optimizer = optim.Adam(param_groups)
    aux_optimizer = optim.Adam([params_dict[n] for n in aux_param_names],
                               lr=float(args.aux_learning_rate))

    # ---------- 4) 打印详细清单（含分组 LR） ----------
    logging.info('parameters in optimizer:')
    for g in param_groups:
        lr = g.get("lr", args.learning_rate)
        for p in g["params"]:
            for n, pp in params_dict.items():
                if pp is p:
                    logging.info(f'  {n}  (lr={lr})')
                    break
    logging.info('parameters in aux_optimizer:')
    for n in aux_param_names:
        logging.info(f'  {n}')

    return optimizer, aux_optimizer



# ------------------------------------------------------------------------------
# Saliency and gating utilities
# ------------------------------------------------------------------------------

def sobel_saliency(x: torch.Tensor) -> torch.Tensor:
    """Compute a simple Sobel-based saliency map for a batch of images.

    Args:
        x: (N, C, H, W) tensor with values in [0, 1].

    Returns:
        (N, 1, H, W) tensor in [0, 1] representing edge strength.
    """
    gray = x.mean(dim=1, keepdim=True)
    kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    g = torch.sqrt(gx * gx + gy * gy)
    g_max = g.flatten(2).amax(dim=2, keepdim=True) + 1e-6
    return g / g_max

def cls_saliency_map(x: torch.Tensor, cls_model, cls_transforms) -> torch.Tensor:
    """
    Compute a coarse saliency map based on classification model features.

    This function feeds the batch of images through the classification
    network's `forward_features` method (if available) to extract high-level
    activations. It then computes the squared mean across channels as a
    proxy for semantic importance, upscales it to the input resolution,
    and normalizes per image to [0,1]. If the classification model does
    not expose spatial features (e.g., ViT tokens), it falls back to a
    uniform map.

    Args:
        x: Input images (N, C, H, W) normalized to [0,1].
        cls_model: Classification backbone.
        cls_transforms: Transformations applied before feeding into cls_model.

    Returns:
        Saliency map (N, 1, H, W) normalized to [0,1].
    """
    try:
        with torch.no_grad():
            feats = cls_model.forward_features(cls_transforms(x))
        # If features are spatial (N, C, H', W'), use them to derive saliency.
        if isinstance(feats, torch.Tensor) and feats.dim() == 4:
            # Square and mean across channel dimension as a proxy for importance
            sal = (feats ** 2).mean(dim=1, keepdim=True)
            # Upsample to match input resolution
            sal = F.interpolate(sal, size=x.shape[-2:], mode="bilinear", align_corners=False)
            # Normalize per image to [0,1]
            sal_min = sal.flatten(2).amin(dim=2, keepdim=True)
            sal_max = sal.flatten(2).amax(dim=2, keepdim=True)
            sal = (sal - sal_min) / (sal_max - sal_min + 1e-6)
            return sal
    except Exception:
        pass
    # Fallback: return a uniform saliency map if features cannot be obtained
    return torch.ones((x.size(0), 1, x.size(2), x.size(3)), device=x.device, dtype=x.dtype)

def gate_saliency_loss(decisions_dec, S: torch.Tensor) -> torch.Tensor:
    """
    Force BOTH sides to (N,1,H,W) before L1 to avoid shape/broadcast issues.
    """
    loss = 0.0
    count = 0
    for score in decisions_dec:
        if isinstance(score, (list, tuple)):
            score = score[0]
        if not isinstance(score, torch.Tensor):
            continue
        if score.dim() == 3:
            score = score.unsqueeze(1)      # (N,1,H,W)
        elif score.dim() != 4:
            continue
        # score -> 1 channel
        if score.size(1) != 1:
            score = score.mean(dim=1, keepdim=True)
        # S -> match spatial + 1 channel
        S_down = F.interpolate(S, size=score.shape[-2:], mode='bilinear', align_corners=False)
        if S_down.dim() == 3:
            S_down = S_down.unsqueeze(1)
        if S_down.size(1) != 1:
            S_down = S_down.mean(dim=1, keepdim=True)
        loss = loss + F.l1_loss(score, S_down)
        count += 1
    return loss / float(max(count, 1))


def contrastive_semantic_loss(feat_s: torch.Tensor, feat_t: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """
    Compute a cross-view contrastive loss between student and teacher features.

    Given two batches of features from the classification network (`feat_s` for
    reconstructed images and `feat_t` for original images), this loss
    encourages each student feature to be most similar to its corresponding
    teacher feature and dissimilar to all others. It implements an
    InfoNCE-style loss commonly used in contrastive learning. Features are
    normalized and a temperature scaling is applied. When the batch size is
    one, the loss returns zero.

    Args:
        feat_s: Student features tensor of shape (N, D) or (N, D, H, W).
        feat_t: Teacher features tensor of the same shape as feat_s.
        temperature: Temperature scalar for scaling the similarities.

    Returns:
        Contrastive loss (scalar tensor).
    """
    # Flatten spatial dimensions if any
    if feat_s.dim() > 2:
        feat_s = feat_s.flatten(start_dim=1)
        feat_t = feat_t.flatten(start_dim=1)
    N = feat_s.size(0)
    if N <= 1:
        # No contrastive signal in batch of size 1
        return torch.tensor(0.0, device=feat_s.device, dtype=feat_s.dtype)
    # Normalize features
    feat_s_norm = F.normalize(feat_s, dim=1)
    feat_t_norm = F.normalize(feat_t, dim=1)
    # Similarity matrix (N x N)
    sim_matrix = torch.mm(feat_s_norm, feat_t_norm.t()) / temperature
    # Labels: each sample should match itself
    labels = torch.arange(N, device=feat_s.device)
    # Cross-entropy across rows; each row has N logits corresponding to teacher features
    loss = F.cross_entropy(sim_matrix, labels)
    return loss


def train_one_epoch(
    model, cls_model, cls_transforms, rd_criterion, acc_criterion, train_dataloader, optimizer, aux_optimizer, epoch, clip_max_norm, args, mixup_fn=None
):
    model.train()
    device = next(model.parameters()).device
    lambda_list = [0.0018, 0.0035, 0.0067, 0.013, 0.025, 0.0483, 0.0932, 0.18]
    beta = [0.0, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56]
    lambda_perc = 4.26 / 2.56

    for i, (samples, targets) in enumerate(train_dataloader):
        samples = samples.to(device)
        targets = targets.to(device)

        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)

        # aux_optimizer.zero_grad()

        q = random.randint(1, 8)
        q_task = random.randint(1, 8)
        out_net = model(samples, q, q_task, args.task_idx)

        # Compute gating ratio and its loss based on task quality q_task
        g_s_ratio = 1 - (q_task - 1) / 7
        g_s_ratio_loss = compute_g_s_ratio_loss(out_net["decisions"], g_s_ratio=g_s_ratio)

        # Compute rate-distortion and perceptual losses using the criterion
        out_rd_criterion = rd_criterion(out_net, samples)

        # Classification on reconstructed images

        # === [FIX] Unified classification pipeline (external head as primary) ===
        # 1) 主监督：外部分类器 on 重建图（训练/评测口径一致）
        x_for_cls = out_net["x_hat"].clamp(0, 1)
        logits_ext = cls_model(cls_transforms(x_for_cls))           # student logits（外部头）
        ce_ext = acc_criterion(logits_ext, targets)

        # 2) 辅助监督：内置瓶颈头（MSH），占比很小（0.2×）
        ce_lat = 0.0
        if out_net.get("cls_logits") is not None and out_net["cls_logits"] is not None:
            ce_lat = acc_criterion(out_net["cls_logits"], targets)

        acc_loss = ce_ext + 0.2 * ce_lat
        logits_s = logits_ext  # 后续KD/accuracy一律使用外部头的student logits

        # 3) Teacher logits（可选；若失败/关闭则置None）
        logits_t = None
        try:
            with torch.no_grad():
                # 老师用“原始清洁样本”获得 logits（你也可以换成预先加载的teacher模型）
                logits_t = cls_model(cls_transforms(samples))
        except Exception:
            logits_t = None

        # 4) KD（只在 teacher 可用时计算）
        kd_loss = torch.tensor(0.0, device=device)
        if logits_t is not None:
            T = 2.0
            kd_loss = F.kl_div(
                F.log_softmax(logits_s / T, dim=1),
                F.softmax(logits_t / T, dim=1),
                reduction="batchmean",
            ) * (T * T)

        # 5) 特征蒸馏/对比（一律使用外部头路径的 x_for_cls；不再用 acc_path 分支）
        feature_loss = torch.tensor(0.0, device=device)
        contrast_loss = torch.tensor(0.0, device=device)
        if hasattr(cls_model, "forward_features"):
            with torch.no_grad():
                feat_t = None
                try:
                    feat_t = cls_model.forward_features(cls_transforms(samples))
                except Exception:
                    feat_t = None
            try:
                feat_s = cls_model.forward_features(cls_transforms(x_for_cls))
            except Exception:
                feat_s = None

            if isinstance(feat_s, torch.Tensor) and isinstance(feat_t, torch.Tensor) and feat_s.shape == feat_t.shape:
                feature_loss = F.mse_loss(feat_s, feat_t)
                # 若你实现了对比损失API，可取消下行注释启用
                # contrast_loss = contrastive_semantic_loss(feat_s, feat_t)

        # 后续：把 acc_loss/kd_loss/feature_loss/contrast_loss 累加入总损（保留你原有的加权逻辑）

                # 若实现了对比损失，这里也可启用
                # contrast_loss = contrastive_semantic_loss(feat_s, feat_t)

            if feat_s is not None and feat_t is not None and feat_s.shape == feat_t.shape:
                feature_loss = F.mse_loss(feat_s, feat_t)
                contrast_loss = contrastive_semantic_loss(feat_s, feat_t)

        # Compute saliency map on the original samples by combining
        # edge-based saliency (Sobel) with classification-based saliency.
        # The classification-based map leverages high-level features from
        # the classification backbone to highlight semantically important
        # regions, while the Sobel map captures edges and fine details.
        S_edge = sobel_saliency(samples)
        S_cls = cls_saliency_map(samples, cls_model, cls_transforms)
        S = 0.5 * S_edge + 0.5 * S_cls
        g_sal_loss = gate_saliency_loss(out_net["decisions"]["dec"], S)

        # Hyperparameters controlling different objectives
        lambda_rd = lambda_list[8 - q] * 100       # rate-distortion weight
        lambda_gan = beta[8 - 1]                   # perceptual/GAN weight (fixed at highest level)
        lambda_acc = 1.0                           # CE loss weight
        lambda_sw = 0.5                            # saliency weighting for LPIPS and MSE
        lambda_gate = 1.0                          # base gate-saliency alignment weight
        lambda_feat = 0.05                         # feature distillation weight
        lambda_kd = 0.5                            # KD loss weight
        lambda_contrast = 0.5                      # contrastive semantic consistency weight

        # Assemble loss terms
        rd_loss = out_rd_criterion["bpp_loss"] * lambda_rd + out_rd_criterion["mse_loss"] / 100.0
        perc_loss = lambda_gan * (lambda_perc * out_rd_criterion["lpips"] + lambda_sw * out_rd_criterion.get("lpips_sw", 0.0))
        mse_sw_loss = lambda_sw * out_rd_criterion.get("mse_sw", 0.0) / 100.0
        # Dynamic gate-saliency weight: higher q_task (higher quality) => smaller contribution
        lambda_gate_dyn = lambda_gate / float(q_task)
        total_loss = rd_loss + perc_loss + mse_sw_loss \
            + g_s_ratio_loss * 10.0 + g_sal_loss * lambda_gate_dyn \
            + acc_loss * lambda_acc + kd_loss * lambda_kd \
            + feature_loss * lambda_feat + contrast_loss * lambda_contrast

        # Back-propagation
        optimizer.zero_grad()
        total_loss.backward()
        aux_loss = model.aux_loss()
        # aux_loss.backward()

        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)

        optimizer.step()
        # aux_optimizer.step()

        # >>> 在这里插入 3 行 <<<
        acc_path = "external"
        if out_net.get("cls_logits") is not None and out_net["cls_logits"] is not None:
            acc_path = "mixed"


        # 为日志统一定义 acc_path：如果内置瓶颈头参与了（有 cls_logits），就记 mixed，否则 external
        acc_path = "external"
        if out_net.get("cls_logits") is not None and out_net["cls_logits"] is not None:
            acc_path = "mixed"


        # Detailed logging (approximately every 10000 images)
        if (i * len(samples) % 10000 == 0):
            logging.info(
                f'[{i*len(samples)}/{len(train_dataloader.dataset)}] (q={q}, q_task={q_task})| '
                f'Loss: {total_loss.item():.4f} | '
                f'MSE loss: {out_rd_criterion["mse_loss"].item():.5f} | '
                f'MSE_sw loss: {out_rd_criterion.get("mse_sw", torch.tensor(0.0)).item():.5f} | '
                f'LPIPS loss: {out_rd_criterion["lpips"].item():.5f} | '
                f'LPIPS_sw: {out_rd_criterion.get("lpips_sw", torch.tensor(0.0)).item():.5f} | '
                f'Bpp loss: {out_rd_criterion["bpp_loss"].item():.4f} | '
                f'Acc loss: {acc_loss.item():.4f} | KD loss: {kd_loss.item():.4f} | '
                f'G Ratio loss ({g_s_ratio:.4f}): {g_s_ratio_loss.item():.4f} | '
                f'Gate-Sal loss: {g_sal_loss.item():.4f} | '
                f'Acc path: {acc_path} | '
                f'Aux loss: {aux_loss.item():.2f}'
            )




@torch.no_grad()
def test_epoch(epoch, test_dataloader, model, cls_model, cls_transforms, rd_criterion, args):
    acc_criterion = torch.nn.CrossEntropyLoss()
    model.eval()
    device = next(model.parameters()).device
    lambda_list = [0.0018, 0.0035, 0.0067, 0.013, 0.025, 0.0483, 0.0932, 0.18]
    beta = [0.0, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56]
    lambda_perc = 4.26 / 2.56

    total_loss = AverageMeter()
    total_bpp_loss = AverageMeter()
    total_mse_loss = AverageMeter()
    total_lpips_loss = AverageMeter()
    total_acc_loss = AverageMeter()
    total_acc1 = AverageMeter()
    total_acc5 = AverageMeter()
    total_aux_loss = AverageMeter()
    lambda_gan = beta[8 - 1]
    lambda_acc = 1.0

    for q in range(1, 9):
        loss = AverageMeter()
        bpp_loss = AverageMeter()
        mse_loss = AverageMeter()
        lpips_loss = AverageMeter()
        acc_loss = AverageMeter()
        acc1 = AverageMeter()
        acc5 = AverageMeter()
        aux_loss = AverageMeter()
        ratio = AverageMeter()
        lambda_rd = lambda_list[8 - q] * 100

        with torch.no_grad():
            for batch in test_dataloader:
                images = batch[0]
                target = batch[-1]
                images = images.to(device)
                target = target.to(device)

                out_net = model(images, q, q_task=8, task_idx=args.task_idx)
                out_rd_criterion = rd_criterion(out_net, images)
                # === [FIX] 统一评测：一律用外部分类器 on x_hat ===
                x_for_cls = out_net["x_hat"].clamp(0, 1)
                cls = cls_model(cls_transforms(x_for_cls))
                acc = acc_criterion(cls, target)
                top1, top5 = accuracy(cls, target, topk=(1, 5))


                rd_loss = out_rd_criterion["bpp_loss"] * lambda_rd + out_rd_criterion["mse_loss"] / 100
                egd_loss = rd_loss + lambda_perc * out_rd_criterion["lpips"] * lambda_gan + acc * lambda_acc

                loss.update(egd_loss, images.size(0))
                bpp_loss.update(out_rd_criterion["bpp_loss"], images.size(0))
                mse_loss.update(out_rd_criterion["mse_loss"], images.size(0))
                lpips_loss.update(out_rd_criterion["lpips"], images.size(0))
                acc_loss.update(acc, images.size(0))
                acc1.update(top1, images.size(0))
                acc5.update(top5, images.size(0))
                aux_loss.update(model.aux_loss(), images.size(0))
                ratio.update(compute_ratio(out_net["decisions"]), images.size(0))

        logging.info(
            f"Test epoch {epoch}: Average losses (q={q}): "
            f"Loss: {loss.avg:.4f} | "
            f"MSE loss: {mse_loss.avg:.5f} | "
            f"LPIPS loss: {lpips_loss.avg:.5f} | "
            f"Bpp loss: {bpp_loss.avg:.4f} | "
            f"Acc loss: {acc_loss.avg:.4f} | "
            f"Acc: Top1({acc1.avg:.4f}), Top5({acc5.avg:.4f}) | "
            f"Ratio: {ratio.avg:.4f} | "
            f"Aux loss: {aux_loss.avg:.2f} | Acc path: mixed"
        )


        total_loss.update(loss.avg)
        total_mse_loss.update(mse_loss.avg)
        total_lpips_loss.update(lpips_loss.avg)
        total_bpp_loss.update(bpp_loss.avg)
        total_acc_loss.update(acc_loss.avg)
        total_acc1.update(acc1.avg)
        total_acc5.update(acc5.avg)
        total_aux_loss.update(aux_loss.avg)

    logging.info(
        f"Test epoch {epoch}: Average losses (total): "
        f"Loss: {total_loss.avg:.4f} | "
        f"MSE loss: {total_mse_loss.avg:.5f} | "
        f"LPIPS loss: {total_lpips_loss.avg:.5f} | "
        f"Bpp loss: {total_bpp_loss.avg:.4f} | "
        f"Acc loss: {total_acc_loss.avg:.4f} | "
        f"Acc: Top1({total_acc1.avg:.4f}), Top5({total_acc5.avg:.4f}) | "
        f"Aux loss: {total_aux_loss.avg:.2f}\n"
    )

    return total_loss.avg, total_acc1.avg


def save_checkpoint(state, is_best, base_dir, iter=None, filename="checkpoint.pth.tar"):
    torch.save(state, base_dir+filename) if iter is None else torch.save(state, base_dir+f"iter{iter}_"+filename)
    if is_best:
        shutil.copyfile(base_dir+filename, base_dir+"checkpoint_best_loss.pth.tar")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Example training script.")
    parser.add_argument(
        "-m",
        "--model",
        default="mpa",
        choices=image_models.keys(),
        help="Model architecture (default: %(default)s)",
    )
    parser.add_argument(
        "-i",
        "--task_idx",
        default=1,
        type=int,
        help="Task index (0: MSE, 1: Cls, 2: Seg)",
    )
    parser.add_argument(
        "--cls_model",
        default="convnext_tiny",
        choices=["convnext_tiny", "swinv2_tiny_window8_256", "resnet50"],
        help="CLS Model architecture (default: %(default)s)",
    )

    # Dataset parameters
    parser.add_argument('-d', '--data_path', default='/datasets01/imagenet_full_size/061417/', type=str,
                        help='dataset path')
    parser.add_argument('--eval_data_path', default=None, type=str,
                        help='dataset path for evaluation')
    parser.add_argument('--nb_classes', default=1000, type=int,
                        help='number of the classification types')
    parser.add_argument('--data_set', default='IMNET', choices=['CIFAR', 'IMNET', 'IMNET100', 'image_folder'],
                        type=str, help='ImageNet dataset path')

    # * Mixup params
    parser.add_argument('--mixup', type=float, default=0.8,
                        help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=1.0,
                        help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None,
                        help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup_prob', type=float, default=1.0,
                        help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5,
                        help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup_mode', type=str, default='batch',
                        help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

    parser.add_argument(
        "-e",
        "--epochs",
        default=4,
        type=int,
        help="Number of epochs (default: %(default)s)",
    )
    parser.add_argument(
        "-lr",
        "--learning_rate",
        default=1e-4,
        type=float,
        help="Learning rate (default: %(default)s)",
    )
    parser.add_argument(
        "-lrd",
        "--learning_rate_d",
        default=1e-4,
        type=float,
        help="Learning rate for discriminator (default: %(default)s)",
    )
    parser.add_argument(
        "--milestones",
        nargs="+",
        type=int,
        default=(3,),
        help="Milestones (default: %(default)s)",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.1,
        help="Multiplicative factor of learning rate decay (default: %(default)s)",
    )
    parser.add_argument(
        "-n",
        "--num_workers",
        type=int,
        default=8,
        help="Dataloaders threads (default: %(default)s)",
    )
    parser.add_argument(
        "-q",
        "--quality_level",
        type=int,
        default=3,
        help="Quality level (default: %(default)s)",
    )
    parser.add_argument(
        "--lambda",
        dest="lmbda",
        type=float,
        default=1e-2,
        help="Bit-rate distortion parameter (default: %(default)s)",
    )
    parser.add_argument('--smoothing', type=float, default=0.1,
                        help='Label smoothing (default: 0.1)')
    parser.add_argument(
        "--batch_size", type=int, default=8, help="Batch size (default: %(default)s)"
    )
    parser.add_argument(
        "--test_batch_size",
        type=int,
        default=16,
        help="Test batch size (default: %(default)s)",
    )
    parser.add_argument(
        "--aux-learning-rate",
        default=1e-3,
        help="Auxiliary loss learning rate (default: %(default)s)",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=256,
        help="Size of the patches to be cropped (default: %(default)s)",
    )
    parser.add_argument("--cuda", action="store_true", help="Use cuda")
    parser.add_argument(
        "--gpu_id",
        type=str,
        default=0,
        help="GPU ids (default: %(default)s)",
    )
    parser.add_argument(
        "--save", action="store_true", default=True, help="Save model to disk"
    )
    parser.add_argument(
        "--seed", type=int, default=10086, help="Set random seed for reproducibility"
    )
    parser.add_argument(
        "--clip_max_norm",
        default=1.0,
        type=float,
        help="gradient clipping max norm (default: %(default)s",
    )
    parser.add_argument(
        '--name', 
        default=datetime.now().strftime('%Y-%m-%d_%H_%M_%S'), 
        type=str,
        help='Result dir name', 
    )
    parser.add_argument("--pretrained", type=str, help="Path to a pretrained model")
    parser.add_argument("--checkpoint", type=str, help="Path to a checkpoint")
    args = parser.parse_args(argv)
    return args


def main(argv):
    args = parse_args(argv)
    base_dir = init(args)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        if args.cuda:
            torch.cuda.manual_seed_all(args.seed)
    
    setup_logger(base_dir + '/' + time.strftime('%Y%m%d_%H%M%S') + '.log')
    msg = f'======================= {args.name} ======================='
    logging.info(msg)
    for k in args.__dict__:
        logging.info(k + ':' + str(args.__dict__[k]))
    logging.info('=' * len(msg))

    scale = (0.08, 1.0)  # default imagenet scale range
    ratio = (3./4., 4./3.)  # default imagenet ratio range
    train_transforms = transforms.Compose([
        RandomResizedCropAndInterpolation(args.patch_size, scale=scale, ratio=ratio, interpolation='random'),
        transforms.RandomHorizontalFlip(),
        # transforms.RandomVerticalFlip(),
        transforms.ToTensor()
        ]
    )

    t = []
    # warping (no cropping) when evaluated at 384 or larger
    crop_pct = 224 / 256
    size = int(args.patch_size / crop_pct)
    t.append(
        # to maintain same ratio w.r.t. 224 images
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),  
    )
    t.append(transforms.CenterCrop(args.patch_size))
    t.append(transforms.ToTensor())
    test_transforms = transforms.Compose(t)

    train_dataset, args.nb_classes = build_dataset(is_train=True, transform=train_transforms, args=args)
    test_dataset, _ = build_dataset(is_train=False, transform=test_transforms, args=args)

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.test_batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=(device == "cuda"),
    )

    mixup_fn = None
    # mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    # if mixup_active:
    #     print("Mixup is activated!")
    #     mixup_fn = Mixup(
    #         mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
    #         prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
    #         label_smoothing=args.smoothing, num_classes=args.nb_classes)

    # -------------------------------------------------------------------------
    # Instantiate our modified MPA model.  We attempt to load the local
    # implementation from the project directory using importlib to ensure
    # that our patched ``mpa.py`` (with classification head, semantic channel
    # modulation and high‑frequency refinement) is used.  In some
    # environments, ``from mpa import MPA`` may resolve to a different
    # version (e.g. from the compressai package), which does not accept
    # ``num_classes``.  To robustly load our file, we explicitly locate
    # ``mpa.py`` relative to this script, insert its directory into
    # sys.path, and import it via importlib.  If this fails for any
    # reason, we gracefully fall back to the unmodified version from
    # compressai.zoo.
    # ---- MUST be at the very top of train_stage2_cls.py ----
    import sys as _sys, os as _os, importlib as _imp, inspect

    # 1) 优先搜索仓库：examples/.. -> repo root (MPA_/)
    _repo_root = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..'))
    if _repo_root not in _sys.path:
        _sys.path.insert(0, _repo_root)

    # 2) 如果 compressai 已被其他模块提前加载，先卸载掉，避免用到 MPA_seg
    for _k in list(_sys.modules.keys()):
        if _k == 'compressai' or _k.startswith('compressai.'):
            del _sys.modules[_k]
    _imp.invalidate_caches()

    # 3) 现在再按包名导入，一定走本地仓库
    from compressai.models.mpa import MPA as _MPA
    _mpa_file = _os.path.realpath(inspect.getsourcefile(_MPA))
    _expected_prefix = _os.path.realpath(_os.path.join(_repo_root, 'compressai', 'models'))
    if not _mpa_file.startswith(_expected_prefix):
        raise RuntimeError(f"Loaded MPA from unexpected path: {_mpa_file}")

    # 4) 实例化
    try:
        net = _MPA(N=128, M=320, num_classes=args.nb_classes)
    except TypeError:
        net = _MPA(N=128, M=320)

    logging.info(f"[MPA] Using LOCAL: {_mpa_file}")
    # ---- end of pinned-local MPA block ----



    # If we failed to load the local module, fall back to importing from the
    # standard Python path.  This may resolve to compressai's MPA.
    if net is None:
        try:
            from compressai.models.mpa import MPA  # Prefer local module if available in sys.path
            try:
                net = MPA(N=128, M=320, num_classes=args.nb_classes)
            except TypeError:
                net = MPA(N=128, M=320)
        except ImportError:
            # Fallback to compressai.zoo if our local file is not found
            from compressai.zoo import image_models
            # Use args.model to pick architecture, default to 'mpa'
            net = image_models.get(args.model, image_models['mpa'])(quality=1)

    net = net.to(device)

    # ======== Sanity check: 确认是否加载到带内置分类头的增强版 MPA ========
    logging.info(f"Loaded net: {type(net)}; has cls_head={hasattr(net, 'cls_head')}")
    if args.task_idx == 1 and not hasattr(net, 'cls_head'):
        logging.warning("当前模型不含内置分类头（MSH）。分类评估将回退到外部分类器，低码率下 Top1 可能偏低。")


    cls_transforms = [
        # transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        # transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ]
    cls_transforms = transforms.Compose(cls_transforms)
    cls_model = create_model(args.cls_model, pretrained=True).to(device).eval()

    rd_criterion = RateDistortionLoss().to(device).eval()

    if mixup_fn is not None:
        # smoothing is handled with mixup label transform
        acc_criterion = SoftTargetCrossEntropy().to(device)
    elif args.smoothing > 0.:
        acc_criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing).to(device)
    else:
        acc_criterion = torch.nn.CrossEntropyLoss().to(device)

    if args.cuda and torch.cuda.device_count() > 1:
        net = CustomDataParallel(net)
        cls_model = CustomDataParallel(cls_model)

    if args.pretrained:  # load pretrained model
        logging.info("Loading "+str(args.pretrained))
        try:
            pretrained = torch.load(args.pretrained, map_location=device)["state_dict"]
            net.load_state_dict(pretrained, strict=False)
            net.update(force=True)
        except KeyError:
            pretrained = torch.load(args.pretrained, map_location=device)
            net.load_state_dict(pretrained, strict=False)

    # === [train_stage2_cls.py] 构建/加载模型之后，复杂度统计处：替换原有 3 行 ===
    try:
        macs, params = get_model_complexity_info(
            net.eval(), (3, 256, 256),
            as_strings=False, print_per_layer_stat=False
        )
        logging.info("MACs/pixel:" + str(macs / (256 ** 2)))
        logging.info("params:" + str(params))
    except Exception as e:
        # ptflops 对某些模块（如 LayerNorm）不兼容时会报错，这里仅做记录并不中断训练
        logging.warning(f"FLOPs estimation failed: {e}. Skip ptflops and continue training.")
        macs = None
        # 至少把可训练参数量打出来，便于对比
        params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        logging.info("params(trainable):" + str(params))


    optimizer, aux_optimizer = configure_optimizers(net, args)
    lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
                                                  milestones=args.milestones,
                                                  gamma=args.gamma)

    last_epoch = 0
    best_loss = float("inf")
    best_acc1 = float("-inf")
    if args.checkpoint:  # load from previous checkpoint
        logging.info("Loading "+str(args.checkpoint))
        checkpoint = torch.load(args.checkpoint, map_location=device)
        last_epoch = checkpoint["epoch"] + 1
        best_loss = checkpoint["loss"]
        best_acc1 = checkpoint["acc1"]
        net.load_state_dict(checkpoint["state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        aux_optimizer.load_state_dict(checkpoint["aux_optimizer"])
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])

    for epoch in range(last_epoch, args.epochs):
        logging.info('======Current epoch %s ======'%epoch)
        logging.info(f"Learning rate: {optimizer.param_groups[0]['lr']}")
        train_one_epoch(
            net,
            cls_model,
            cls_transforms,
            rd_criterion,
            acc_criterion,
            train_dataloader,
            optimizer,
            aux_optimizer,
            epoch,
            args.clip_max_norm,
            args,
            mixup_fn,
        )
        loss, acc1 = test_epoch(epoch, test_dataloader, net, cls_model, cls_transforms, rd_criterion, args)
        lr_scheduler.step()

        best_loss = min(loss, best_loss)
        is_best = (acc1 >= best_acc1)
        best_acc1 = max(acc1, best_acc1)

        if is_best:
            logging.info(f'Save epoch {epoch} as the best')

        if args.save:
            save_checkpoint(
                {
                    "epoch": epoch,
                    "state_dict": net.state_dict(),
                    "loss": best_loss,
                    "acc1": best_acc1,
                    "optimizer": optimizer.state_dict(),
                    "aux_optimizer": aux_optimizer.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict(),
                },
                is_best,
                base_dir,
            )


if __name__ == "__main__":
    main(sys.argv[1:])
