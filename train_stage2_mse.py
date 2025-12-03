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

from losses import RateDistortionLoss, compute_ratio, compute_g_s_ratio_loss
from ptflops import get_model_complexity_info

import torch.nn.functional as F

def sobel_saliency(x: torch.Tensor) -> torch.Tensor:
    """Compute a simple Sobel-based saliency map for a batch of images.

    This function estimates the edge strength of each image in the batch
    by computing gradients on the grayscale version and normalising the
    result. The saliency map serves as a proxy for visually or
    semantically important regions and is used to guide bit allocation
    and gating decisions.

    Args:
        x (torch.Tensor): Tensor of shape (N, C, H, W) with values in
            [0, 1].

    Returns:
        torch.Tensor: Saliency map of shape (N, 1, H, W) in [0, 1].
    """
    # Convert to grayscale by averaging channels
    gray = x.mean(dim=1, keepdim=True)
    # Sobel kernels
    kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    g = torch.sqrt(gx * gx + gy * gy)
    g_max = g.flatten(2).amax(dim=2, keepdim=True) + 1e-6
    return g / g_max

def gate_saliency_loss(decisions_dec, S: torch.Tensor) -> torch.Tensor:
    """Compute an L1 alignment loss between decoder gating maps and a saliency map.

    The gating modules in the decoder control how much of the latent
    representation flows through the main path versus side paths. To
    encourage the model to allocate more bits to salient regions (e.g.,
    object edges or textured areas), we downsample the saliency map to
    each decoder stage and penalise deviations between gate activations
    and saliency. This alignment term serves as a soft spatial prior
    without adding new parameters.

    Args:
        decisions_dec (list of tensors): Decoder gating activations
            across multiple stages. Each element has shape (N, 1, H_i, W_i)
            with values in [0, 1].
        S (torch.Tensor): Saliency map at full resolution, shape
            (N, 1, H, W).

    Returns:
        torch.Tensor: Scalar loss representing the average L1 distance.
    """
    loss = 0.0
    count = 0
    for score in decisions_dec:
        # Some implementations may return (gate_map, mask) tuples; we only need the gate map here.
        if isinstance(score, (list, tuple)):
            score = score[0]
        # If the gating map has multiple channel dimensions (N, C, H, W), collapse channels by averaging.
        if score.dim() == 4 and score.size(1) > 1:
            score_map = score.mean(dim=1, keepdim=True)
        else:
            score_map = score
        # Downsample the full-resolution saliency to the same spatial resolution as score_map
        S_down = F.interpolate(S, size=score_map.shape[-2:], mode='bilinear', align_corners=False)
        # If channel dimensions differ, expand S_down to match score_map
        if S_down.dim() == 4 and score_map.size(1) != S_down.size(1):
            S_down = S_down.repeat(1, score_map.size(1), 1, 1)
        loss = loss + F.l1_loss(score_map, S_down)
        count += 1
    return loss / float(max(count, 1))

from compressai.datasets import ImageFolder
from compressai.zoo import image_models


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
    base_dir = f'./checkpoints/train_stage2_mse/'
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
    """Construct optimizers for main parameters and auxiliary parameters.

    Main parameters:
        - 原 gating 相关: score_predictor, fastmlp, decoder gates g_s* (except g_s0)
        - 语义调制: semantic_fc, semantic_scale
        - 分类头: cls_head
        - 高频分支: hfr_conv*, hfr_fc
        - 新增 HFR/Swin 相关: semantic_mlp_hfr, hfr_down*, hfr_up*, hfr_attn_conv,
          hfr_fuse_in, hfr_fuse, hfr_swin_blocks, hfr_scale
    Auxiliary parameters:
        - 所有以 ".quantiles" 结尾的熵模型参数
    """

    # 参数名字容器
    main_names, hfr_names, aux_names = [], [], []

    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if n.endswith(".quantiles"):
            aux_names.append(n)
        elif (
            "score_predictor" in n
            or "fastmlp" in n
            or (n.startswith("g_s") and ("g_s0" not in n))
            or "semantic_fc" in n
            or "semantic_scale" in n
            or "cls_head" in n
            or "post_affine" in n     # ← 新增：让 post_affine_* 加入主优化组
        ):
            main_names.append(n)
        elif (
            "hfr_conv" in n
            or "hfr_fc" in n
            or "semantic_mlp_hfr" in n
            or "hfr_down" in n
            or "hfr_up" in n
            or "hfr_attn_conv" in n
            or "hfr_fuse_in" in n
            or "hfr_fuse" in n
            or "hfr_swin_blocks" in n
            or "hfr_scale" in n
        ):
            hfr_names.append(n)

    params_dict = dict(net.named_parameters())

    # 优化器：主干 + HFR/Swin 子网
    optimizer = optim.Adam([
        {"params": [params_dict[n] for n in main_names], "lr": args.learning_rate},
        {"params": [params_dict[n] for n in hfr_names], "lr": args.learning_rate * 2.0},  # HFR组更大学习率
    ])

    aux_optimizer = optim.Adam(
        [params_dict[n] for n in aux_names],
        lr=args.aux_learning_rate,
    )

    # 打印日志确认
    logging.info("parameters in optimizer (main):")
    for n in main_names:
        logging.info(n)

    logging.info("parameters in optimizer (HFR/Swin):")
    for n in hfr_names:
        logging.info(n)

    logging.info("parameters in aux_optimizer:")
    for n in aux_names:
        logging.info(n)

    return optimizer, aux_optimizer


# ====== Robust MACs / Params Estimator ======
import contextlib
from collections import defaultdict

def _count_conv2d(m, x, y, acc):
    # x: (N,Cin,Hin,Win), y: (N,Cout,Hout,Wout)
    x = x[0]
    Cin  = m.in_channels
    Cout = m.out_channels
    Kh, Kw = m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size)
    groups = m.groups
    Hout, Wout = y.shape[-2], y.shape[-1]
    macs = (Cin // groups) * Cout * Kh * Kw * Hout * Wout
    acc["macs"] += macs
    acc["params"] += sum(p.numel() for p in m.parameters())

def _count_convtranspose2d(m, x, y, acc):
    # 近似按等效 conv2d 计
    x = x[0]
    Cout = m.in_channels
    Cin  = m.out_channels
    Kh, Kw = m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size)
    groups = m.groups
    Hout, Wout = y.shape[-2], y.shape[-1]
    macs = (Cin // groups) * Cout * Kh * Kw * Hout * Wout
    acc["macs"] += macs
    acc["params"] += sum(p.numel() for p in m.parameters())

def _count_linear(m, x, y, acc):
    in_f  = m.in_features
    out_f = m.out_features
    macs = in_f * out_f
    # 如果是序列 (B,*,in_f) -> (B,*,out_f)
    if y.dim() >= 2:
        macs *= y.numel() // out_f
    acc["macs"] += macs
    acc["params"] += sum(p.numel() for p in m.parameters())

def _count_pool(m, x, y, acc):
    # 平均/自适应平均池化：每个输出像素一次加法（近似）
    Hout, Wout = y.shape[-2], y.shape[-1]
    C = y.shape[1]
    acc["macs"] += C * Hout * Wout
    acc["params"] += 0

def _count_identity(m, x, y, acc):
    # BN/激活/Dropout/Upsample 等不计 MACs（忽略）
    acc["params"] += sum(p.numel() for p in m.parameters())

_HOOK_TABLE = {
    torch.nn.Conv2d: _count_conv2d,
    torch.nn.ConvTranspose2d: _count_convtranspose2d,
    torch.nn.Linear: _count_linear,
    torch.nn.AvgPool2d: _count_pool,
    torch.nn.AdaptiveAvgPool2d: _count_pool,
    torch.nn.BatchNorm2d: _count_identity,
    torch.nn.ReLU: _count_identity,
    torch.nn.GELU: _count_identity,
    torch.nn.SiLU: _count_identity,
    torch.nn.LeakyReLU: _count_identity,
    torch.nn.Upsample: _count_identity,
    torch.nn.Identity: _count_identity,
    # 其他层默认忽略（计入参数，不计 MACs）
}


@torch.no_grad()
def robust_macs_params(net: nn.Module,
                       input_size=(3, 256, 256),
                       quality: int = 3, q_task: int = 8, task_idx: int = 0,
                       device=None):
    if device is None:
        device = next(net.parameters()).device

    # ---------- 第一次前向：干跑，触发 forward 内的惰性模块创建 ----------
    was_training = net.training
    net.eval()
    x = torch.randn(1, *input_size, device=device)
    _ = net(x, quality=quality, q_task=q_task, task_idx=task_idx)

    # ---------- 第二次前向：注册 hooks，做真实统计 ----------
    acc = defaultdict(int)
    handles = []

    def _make_hook(fn):
        def hook(m, x, y):
            y_ = y[0] if isinstance(y, (tuple, list)) else y
            try:
                fn(m, x, y_, acc)
            except Exception:
                acc["params"] += sum(p.numel() for p in getattr(m, "parameters", lambda: [])())
        return hook

    for m in net.modules():
        for k, fn in _HOOK_TABLE.items():
            if isinstance(m, k):
                handles.append(m.register_forward_hook(_make_hook(fn)))
                break
        else:
            handles.append(m.register_forward_hook(_make_hook(_count_identity)))

    _ = net(x, quality=quality, q_task=q_task, task_idx=task_idx)

    for h in handles:
        h.remove()
    if was_training:
        net.train()

    total_macs = int(acc["macs"])
    total_params = int(sum(p.numel() for p in net.parameters()))
    return total_macs, total_params





def train_one_epoch(model, criterion, train_dataloader, optimizer, aux_optimizer, epoch, clip_max_norm, args):
    model.train()
    
    # ===== 渐进启用：预热因子 + light/full 切换 + GCA 延后 =====
    warm = min(1.0, epoch / 8.0)       # 8 个 epoch 线性预热到 1.0
    if hasattr(model, 'module'):
        model.module.set_hfr_mode('light' if epoch < 4 else 'full')
        model.module.set_warmup(warm)
        model.module.set_gca(epoch >= 6)   # 第 6 个 epoch 后再启用 GCA
    else:
        model.set_hfr_mode('light' if epoch < 4 else 'full')
        model.set_warmup(warm)
        model.set_gca(epoch >= 6)
    
    device = next(model.parameters()).device
    lambda_list = [0.0018, 0.0035, 0.0067, 0.013, 0.025, 0.0483, 0.0932, 0.18]

    for i, d in enumerate(train_dataloader):
        d = d.to(device)

        # 随机采样质量因子：1 表示最低码率，8 表示最高码率
        q = random.randint(1, 8)
        # 为 human‑vision 任务，让 q_task 与质量保持一致，用 quality 控制解码器 gating；
        # 这样将 MPA 的特征分配与码率统一，避免随机 q_task 带来的不可解释性偏差。
        q_task = q
        out_net = model(d, q, q_task, args.task_idx)

        # RD 权重
        lambda_rd = lambda_list[8 - q] * 100
        # 解码器 gating 目标比例：采用 q 代替 q_task
        g_s_ratio = 1 - (q - 1) / 7
        g_s_ratio_loss = compute_g_s_ratio_loss(out_net["decisions"], g_s_ratio=g_s_ratio)

        # 基础重建/感知项
        out_c = criterion(out_net, d)

        # 显著性与门控对齐（弱化）
        S = sobel_saliency(d)
        g_sal_loss = gate_saliency_loss(out_net["decisions"]["dec"], S)

        # === 关键超参：优先保证整图 MSE→PSNR ===
        lambda_sw   = 0.0           # 关闭显著性加权的 MSE
        lambda_gate = 0.25          # 门控-显著对齐强度
        lambda_gs   = 2.0           # g_s 比例约束
        lambda_gate_dyn = lambda_gate / float(q_task)

        # RD 主项
        rd_loss = out_c["mse_loss"] / 100.0 + out_c["bpp_loss"] * lambda_rd
        mse_sw_loss = lambda_sw * out_c.get("mse_sw", 0.0) / 100.0
        total_loss = rd_loss + mse_sw_loss + lambda_gs * g_s_ratio_loss + lambda_gate_dyn * g_sal_loss

        # ---- HFR 高频一致性监督（输出 vs 基线）----
        x_base = out_net.get("x_base", None)
        if (x_base is not None):

            lap = torch.tensor([[0,-1,0],[-1,4,-1],[0,-1,0]],
                               device=d.device, dtype=d.dtype).view(1,1,3,3)
            def highpass(x):
                xg = x.mean(1, keepdim=True) if x.size(1) == 3 else x
                return F.conv2d(xg, lap, padding=1)

            # 目标：GT 与“基线重建”之间的真实高频差
            r_tgt  = highpass(d) - highpass(x_base.detach())
            # 预测：最终输出与“基线重建”之间的高频差
            r_pred = highpass(out_net["x_hat"]) - highpass(x_base.detach())

            L_res = F.mse_loss(r_pred, r_tgt)
            # 低质强约束，高质也要“认真学微差”，避免随意残差
            w_res = (2.0 if q_task <= 4 else 1.0) * warm

            total_loss = total_loss + w_res * L_res

        optimizer.zero_grad()
        total_loss.backward()
        aux_loss = model.aux_loss()

        if clip_max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
        optimizer.step()

        if (i * d.size(0) % 1000 == 0):
            logging.info(
                f'[{i*d.size(0)}/{len(train_dataloader.dataset)}] (q={q}, q_task={q_task})| '
                f'Loss: {total_loss.item():.4f} | '
                f'MSE: {out_c["mse_loss"].item():.5f} | '
                f'Bpp: {out_c["bpp_loss"].item():.4f} | '
                f'G_Ratio({g_s_ratio:.4f}): {g_s_ratio_loss.item():.4f} | '
                f'GateSal: {g_sal_loss.item():.4f} | '
                f'Aux: {aux_loss.item():.2f}'
            )



def test_epoch(epoch, test_dataloader, model, criterion, args):
    model.eval()
    # —— 测试阶段对齐训练：预热/模式/GCA —— 
    warm = 1.0  # 测试期可直接视为预热完成
    if hasattr(model, 'module'):
        model.module.set_warmup(warm)
        # 下面按 q 自适应（见 for q in range(1,9) 循环里再细化）
        model.module.set_gca(True)  # 若希望更保守，可设为 False
    else:
        model.set_warmup(warm)
        model.set_gca(True)
    
    device = next(model.parameters()).device
    lambda_list = [0.0018, 0.0035, 0.0067, 0.013, 0.025, 0.0483, 0.0932, 0.18]

    total_loss = AverageMeter()
    total_bpp_loss = AverageMeter()
    total_mse_loss = AverageMeter()
    total_lpips_loss = AverageMeter()
    total_aux_loss = AverageMeter()

    for q in range(1, 9):
        # 高码率用 light，更稳；低码率用 full，发挥增强
        if hasattr(model, 'module'):
            model.module.set_hfr_mode('full' if q <= 4 else 'light')
        else:
            model.set_hfr_mode('full' if q <= 4 else 'light')
    
        loss = AverageMeter()
        bpp_loss = AverageMeter()
        mse_loss = AverageMeter()
        lpips_loss = AverageMeter()
        aux_loss = AverageMeter()
        ratio = AverageMeter()
        lambda_rd = lambda_list[8 - q] * 100

        with torch.no_grad():
            for d in test_dataloader:
                d = d.to(device)
                out_net = model(d, quality=q, q_task=8, task_idx=args.task_idx)

                out_criterion = criterion(out_net, d)

                rd_loss = out_criterion["mse_loss"] / 100 + out_criterion["bpp_loss"] * lambda_rd
                egd_loss = rd_loss

                ratio.update(compute_ratio(out_net["decisions"]), d.size(0))
                aux_loss.update(model.aux_loss(), d.size(0))
                bpp_loss.update(out_criterion["bpp_loss"], d.size(0))
                mse_loss.update(out_criterion["mse_loss"], d.size(0))
                lpips_loss.update(out_criterion["lpips"], d.size(0))
                loss.update(egd_loss, d.size(0))
                

        logging.info(
            f"Test epoch {epoch}: Average losses (q={q}): "
            f"Loss: {loss.avg:.4f} | "
            f"MSE loss: {mse_loss.avg:.5f} | "
            f"LPIPS loss: {lpips_loss.avg:.5f} | "
            f"Bpp loss: {bpp_loss.avg:.4f} | "
            f"Ratio: {ratio.avg:.4f} | "
            f"Aux loss: {aux_loss.avg:.2f}"
        )

        total_loss.update(loss.avg)
        total_mse_loss.update(mse_loss.avg)
        total_lpips_loss.update(lpips_loss.avg)
        total_bpp_loss.update(bpp_loss.avg)
        total_aux_loss.update(aux_loss.avg)

    logging.info(
        f"Test epoch {epoch}: Average losses (total): "
        f"Loss: {total_loss.avg:.4f} | "
        f"MSE loss: {total_mse_loss.avg:.5f} | "
        f"LPIPS loss: {total_lpips_loss.avg:.5f} | "
        f"Bpp loss: {total_bpp_loss.avg:.4f} | "
        f"Aux loss: {total_aux_loss.avg:.2f}\n"
    )

    return total_loss.avg


def save_checkpoint(state, is_best, base_dir, filename="checkpoint.pth.tar"):
    # When saving, remove ``module.`` prefix so that checkpoints can be loaded
    # on single GPU/CPU without DataParallel.  Copy ``state`` to avoid side effects.
    sd = state.get("state_dict", None)
    if sd is not None:
        new_state = dict(state)
        new_state["state_dict"] = _strip_module_prefix(sd)
        state = new_state
    torch.save(state, base_dir + filename)
    if is_best:
        shutil.copyfile(base_dir + filename, base_dir + "checkpoint_best_loss.pth.tar")


def _strip_module_prefix(state_dict):
    """
    Remove the ``module.`` prefix from keys in a state dictionary if present.

    When using ``nn.DataParallel`` or ``CustomDataParallel``, parameters are
    stored under the ``module.`` prefix.  To load these weights into a
    non-parallel model, the prefix must be stripped.  This helper checks
    whether any key starts with ``module.`` and, if so, returns a new
    dictionary with the prefix removed.  Otherwise, returns the input
    unchanged.

    Args:
        state_dict (dict): Model state dictionary.

    Returns:
        dict: State dictionary with ``module.`` prefixes removed.
    """
    if any(k.startswith('module.') for k in state_dict.keys()):
        return {k[len('module.'):]: v for k, v in state_dict.items()}
    return state_dict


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
        default=0,
        type=int,
        help="Task index (0: MSE, 1: Cls, 2: Seg)",
    )
    parser.add_argument(
        "-d", "--dataset", type=str, required=True, help="Training dataset"
    )
    parser.add_argument(
        "-e",
        "--epochs",
        default=200,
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
        default=(150,),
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
    parser.add_argument(
        "--batch_size", type=int, default=16, help="Batch size (default: %(default)s)"
    )
    parser.add_argument(
        "--test_batch_size",
        type=int,
        default=1,
        help="Test batch size (default: %(default)s)",
    )
    parser.add_argument(
        "--aux_learning_rate",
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

    train_transforms = transforms.Compose([
        transforms.RandomCrop(args.patch_size, pad_if_needed=True, padding_mode='reflect'), 
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor()
        ]
    )

    test_transforms = transforms.Compose(
        [transforms.CenterCrop(args.patch_size), transforms.ToTensor()]
    )

    train_dataset = ImageFolder(args.dataset, split="train", transform=train_transforms)
    test_dataset = ImageFolder(args.dataset, split="val", transform=test_transforms)

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device = "cuda" if args.cuda and torch.cuda.is_available() else "cpu"

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=True,
        pin_memory=(device == "cuda"),
    )

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.test_batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=(device == "cuda"),
    )

    # Instantiate our modified MPA model for human‑vision tasks.  We
    # -------------------------------------------------------------------------
    # Attempt to import our local MPA implementation which includes the
    # high‑frequency refinement (HFR) module for human‑vision tasks.  We
    # explicitly load ``mpa.py`` from the project root using importlib
    # utilities so that our patched file is used even if another MPA
    # implementation is installed.  If loading fails, fall back to
    # compressai's pretrained models using ``args.model`` and
    # ``args.quality_level``.  Note that for Stage 2 MSE (human vision)
    # the classification head is unused; however, HFR is included.
    import importlib.util as _imp_util
    import sys as _sys
    import os as _os
    net = None
    # Attempt to load our local patched mpa.py.  Use a relative path based on
    # this script's directory.  This ensures that Stage 2 training uses the
    # modified MPA with semantic modulation, classification head and HFR.
    _mpa_path = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), 'mpa.py'))
    try:
        _spec = _imp_util.spec_from_file_location('mpa_local', _mpa_path)
        if _spec is not None and _spec.loader is not None:
            _mpa_local = _imp_util.module_from_spec(_spec)
            _spec.loader.exec_module(_mpa_local)
            MPA = _mpa_local.MPA
            # Always specify num_classes to construct semantic and classification modules
            net = MPA(N=128, M=320, num_classes=1000)
    except Exception:
        net = None
    if net is None:
        try:
            # Try importing our local module via Python search path (may resolve
            # to compressai's MPA; we prefer ours)
            from compressai.models.mpa import MPA
            net = MPA(N=128, M=320, num_classes=1000)
        except (ImportError, TypeError):
            # Fall back to compressai.zoo image_models
            from compressai.zoo import image_models
            net = image_models.get(args.model, image_models['mpa'])(quality=int(args.quality_level))
    net = net.to(device)

    criterion = RateDistortionLoss().to(device)

    if args.cuda and torch.cuda.device_count() > 1:
        net = CustomDataParallel(net)

    if args.pretrained:  # load pretrained model (may come from Stage 1 or previous training)
        logging.info("Loading " + str(args.pretrained))
        checkpoint = torch.load(args.pretrained, map_location=device)
        # Some checkpoints wrap state_dict under 'state_dict'
        state_dict = checkpoint.get('state_dict', checkpoint)
        # Remove DataParallel prefix if necessary
        state_dict = _strip_module_prefix(state_dict)
        # Load with strict=False to allow missing keys (e.g. when adding new modules)
        net.load_state_dict(state_dict, strict=False)
        # Update entropy model buffers after loading pretrained weights
        try:
            net.update(force=True)
        except Exception:
            pass

    # ==== 统一改为 robust 版本（不依赖 ptflops） ====
    try:
        device = next(net.parameters()).device
    except Exception:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    try:
        H = int(getattr(args, "patch_size", 256))
        W = H
        macs, params = robust_macs_params(
            net,
            input_size=(3, H, W),
            quality=int(getattr(args, "quality_level", 3)),
            q_task=8,
            task_idx=0,
            device=device,
        )
        macs_per_pixel = macs / (H * W)
        logging.info(f"MACs/pixel: {macs_per_pixel:.6f}")
        logging.info(f"params: {params}")
    except Exception as e:
        logging.warning(f"MACs/Params estimation failed: {type(e)}: {e}")
        logging.info("MACs/pixel: N/A")
        logging.info("params: N/A")





    optimizer, aux_optimizer = configure_optimizers(net, args)
    lr_scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
                                                  milestones=args.milestones,
                                                  gamma=args.gamma)

    last_epoch = 0
    best_loss = float("inf")
    if args.checkpoint:  # load from previous checkpoint
        logging.info("Loading " + str(args.checkpoint))
        checkpoint = torch.load(args.checkpoint, map_location=device)
        last_epoch = checkpoint.get("epoch", -1) + 1
        best_loss = checkpoint.get("loss", float('inf'))
        # Strip DataParallel prefix from state_dict for consistent loading
        state_dict = _strip_module_prefix(checkpoint['state_dict'])
        # Use strict=True here since this checkpoint should match our current model structure
        net.load_state_dict(state_dict, strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        aux_optimizer.load_state_dict(checkpoint['aux_optimizer'])
        lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])

    for epoch in range(last_epoch, args.epochs):
        logging.info('======Current epoch %s ======'%epoch)
        logging.info(f"Learning rate: {optimizer.param_groups[0]['lr']}")
        train_one_epoch(
            net,
            criterion,
            train_dataloader,
            optimizer,
            aux_optimizer,
            epoch,
            args.clip_max_norm,
            args,
        )
        loss = test_epoch(epoch, test_dataloader, net, criterion, args)
        lr_scheduler.step()

        is_best = (loss <= best_loss)
        best_loss = min(loss, best_loss)

        if is_best:
            logging.info(f'Save epoch {epoch} as the best')

        if args.save:
            save_checkpoint(
                {
                    "epoch": epoch,
                    "state_dict": net.state_dict(),
                    "loss": best_loss,
                    "optimizer": optimizer.state_dict(),
                    "aux_optimizer": aux_optimizer.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict(),
                },
                is_best,
                base_dir
            )


if __name__ == "__main__":
    main(sys.argv[1:])
