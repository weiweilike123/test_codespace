# Copyright (c) 2024, NJUVISION
# [完整的版权声明...]

import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.layers.layers import ResViTBlock, MultistageMaskedConv2d, FastMlp, SlowMlp, LinearProj
from timm.models.layers import trunc_normal_

from .utils import conv, deconv, update_registered_buffers, quantize_ste, \
    Demultiplexer, Multiplexer, Demultiplexerv2, Multiplexerv2


# =========================================================================
# LSSP模块组件（质量感知的语义空间调制）
# =========================================================================

class QualityAwareSE(nn.Module):
    """质量感知的通道注意（SE风格 + FiLM 注入质量）
    
    应用位置：解码器后（AD）
    输入：y_hat（量化后的潜在表示）和质量嵌入
    输出：[B,C,1,1]通道权重
    """
    def __init__(self, channels: int, q_dim: int = 16, r: int = 16):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Linear(channels, channels // r),
            nn.ReLU(inplace=True),
            nn.Linear(channels // r, channels),
        )
        # FiLM参数：将质量信息融入通道调制
        self.gamma = nn.Linear(q_dim, channels)  # 缩放因子
        self.beta  = nn.Linear(q_dim, channels)  # 偏置因子

    def forward(self, y_hat: torch.Tensor, q_embed: torch.Tensor):
        """
        Args:
            y_hat: [B,C,H,W] 量化后的潜在表示
            q_embed: [B,q_dim] 质量编码向量
        Returns:
            weight: [B,C,1,1] 通道调制权重
        """
        B, C, _, _ = y_hat.shape
        # 全局平均池化
        gap = y_hat.mean(dim=(-2, -1))  # [B,C]
        # SE模块降维
        w = torch.sigmoid(self.reduce(gap))  # [B,C]
        # FiLM调制：融合质量信息
        gamma = self.gamma(q_embed)  # [B,C]
        beta = self.beta(q_embed)    # [B,C]
        w = torch.sigmoid(w * (1.0 + gamma) + beta)  # [B,C]
        return w.view(B, C, 1, 1)


class MultiScaleSpatialAttention(nn.Module):
    """多尺度DW卷积的空间注意机制
    
    使用三个不同膨胀率的深度卷积捕捉多尺度空间信息
    膨胀率：1, 2, 3 → 感受野：3×3, 5×5, 7×7
    """
    def __init__(self, channels: int):
        super().__init__()
        # 三个并联的深度卷积（不同膨胀率）
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.dw5 = nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels)
        self.dw7 = nn.Conv2d(channels, channels, 3, padding=3, dilation=3, groups=channels)
        # 融合层
        self.fuse = nn.Conv2d(3, 1, 1)

    def forward(self, y_hat: torch.Tensor):
        """
        Args:
            y_hat: [B,C,H,W]
        Returns:
            attention_map: [B,1,H,W] 空间权重
        """
        # 三个尺度的空间注意
        a3 = torch.sigmoid(self.dw3(y_hat)).mean(1, keepdim=True)  # [B,1,H,W]
        a5 = torch.sigmoid(self.dw5(y_hat)).mean(1, keepdim=True)
        a7 = torch.sigmoid(self.dw7(y_hat)).mean(1, keepdim=True)
        # 融合三个尺度
        return torch.sigmoid(self.fuse(torch.cat([a3, a5, a7], dim=1)))


class TinyWindowMHSA(nn.Module):
    """轻量级窗口多头自注意机制
    
    用于捕捉局部的长距离依赖关系，计算复杂度仅为全局自注意的O(1)
    """
    def __init__(self, dim: int, num_heads: int = 4, window: int = 7):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.wsz = window
        # QKV投影
        self.qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B,C,H,W]
        Returns:
            output: [B,C,H,W] 窗口自注意后的特征
        """
        B, C, H, W = x.shape
        # 填充以适配窗口大小
        pad_h = (self.wsz - H % self.wsz) % self.wsz
        pad_w = (self.wsz - W % self.wsz) % self.wsz
        x = F.pad(x, (0, pad_w, 0, pad_h))
        B, C, H2, W2 = x.shape
        
        # 分割成窗口
        x = x.view(B, C, H2 // self.wsz, self.wsz, W2 // self.wsz, self.wsz)
        x = x.permute(0, 2, 4, 1, 3, 5).reshape(-1, C, self.wsz, self.wsz)
        
        # 窗口内多头自注意
        qkv = self.qkv(x).reshape(x.size(0), 3, self.num_heads, C // self.num_heads, -1)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        attn = (q.transpose(-1, -2) @ k) / (q.shape[-2] ** 0.5)
        attn = attn.softmax(dim=-1)
        out = (attn @ v.transpose(-1, -2)).transpose(-1, -2).reshape(x.size(0), C, self.wsz, self.wsz)
        out = self.proj(out)
        
        # 还原原始形状
        Nh, Nw = H2 // self.wsz, W2 // self.wsz
        out = out.view(B, Nh, Nw, C, self.wsz, self.wsz)
        out = out.permute(0, 3, 1, 4, 2, 5).contiguous().view(B, C, H2, W2)[:, :, :H, :W]
        return out


# =========================================================================
# 超先验和增益管理
# =========================================================================

SCALES_MIN = 0.11
SCALES_MAX = 256
SCALES_LEVELS = 64

def get_scale_table(min=SCALES_MIN, max=SCALES_MAX, levels=SCALES_LEVELS):
    return torch.exp(torch.linspace(math.log(min), math.log(max), levels))
# ===== [ADD] Window partition utilities =====
def window_partition(x, window_size):
    # x: [B, H, W, C] -> [B*nW, ws, ws, C]
    B, H, W, C = x.shape
    ws = window_size
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, ws, ws, C)
    return windows

def window_reverse(windows, window_size, H, W):
    # windows: [B*nW, ws, ws, C] -> [B, H, W, C]
    ws = window_size
    B = int(windows.shape[0] / (H * W / ws / ws))
    x = windows.view(B, H // ws, W // ws, ws, ws, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

# ===== [ADD] Tiny Window Multi-Head Self-Attention =====
class TinyWindowAttention(nn.Module):
    def __init__(self, dim, window_size=8, num_heads=4, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.ws = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # 相对位置偏置
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2*window_size-1)*(2*window_size-1), num_heads)
        )
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))  # 2, ws, ws
        coords_flatten = torch.flatten(coords, 1)  # 2, ws*ws
        rel_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, ws*ws, ws*ws
        rel_coords = rel_coords.permute(1, 2, 0).contiguous()  # ws*ws, ws*ws, 2
        rel_coords[:, :, 0] += window_size - 1
        rel_coords[:, :, 1] += window_size - 1
        rel_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = rel_coords.sum(-1)  # ws*ws, ws*ws
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x):
        # x: [B*nW, ws*ws, C]
        BnW, N, C = x.shape
        qkv = self.qkv(x).reshape(BnW, N, 3, self.num_heads, C // self.num_heads).permute(2,0,3,1,4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [BnW, nH, N, head_dim]
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))  # [BnW, nH, N, N]
        rel_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.ws*self.ws, self.ws*self.ws, -1
        )
        rel_bias = rel_bias.permute(2,0,1).unsqueeze(0)  # [1, nH, N, N]
        attn = attn + rel_bias
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1,2).reshape(BnW, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

# ===== [ADD] Tiny Swin Block (windowed self-attn with optional shift) =====
class TinySwinBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads=4, window_size=8, shift_size=0, mlp_ratio=2.0, qkv_bias=True):
        super().__init__()
        H, W = input_resolution
        self.dim = dim
        self.H = H; self.W = W
        self.ws = window_size
        self.shift = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = TinyWindowAttention(dim, window_size=window_size, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, x):
        # x: [B, H, W, C]
        H, W, ws, s = self.H, self.W, self.ws, self.shift
        B, _, _, C = x.shape

        shortcut = x
        x = self.norm1(x).view(B, H, W, C)

        # cyclic shift
        if s > 0:
            x = torch.roll(x, shifts=(-s, -s), dims=(1, 2))

        # partition windows
        x_windows = window_partition(x, ws)  # [B*nW, ws, ws, C]
        x_windows = x_windows.view(-1, ws*ws, C)

        # attention
        attn_windows = self.attn(x_windows)  # [B*nW, ws*ws, C]

        # merge windows
        attn_windows = attn_windows.view(-1, ws, ws, C)
        x = window_reverse(attn_windows, ws, H, W)

        # reverse shift
        if s > 0:
            x = torch.roll(x, shifts=(s, s), dims=(1, 2))

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x



# =========================================================================
# 改进的MPA主模型
# =========================================================================

class MPA(nn.Module):
    r"""
    改进的多路聚合网络 - 支持联合人类和机器视觉任务
    
    核心改进：
    1. LSSP机制移至解码器后（AD位置）→ 维持编码独立性
    2. TQ-SAM（质量感知的语义调制）：通道×空间×质量三维联合
    3. MSH（多任务语义头）：端到端分类监督
    4. HFR（高频细节优化）：保留人类视觉的纹理细节
    
    参数：
        N: 分析变换通道数（默认128）
        M: 瓶颈通道数（默认320）
        num_classes: 分类类别数（默认1000）
    """

    def __init__(self, N=128, M=320, num_classes: int = 1000):
        super().__init__()

        # 架构配置
        depths = [2, 2, 6, 2, 2, 2]
        num_heads = [8, 12, 16, 20, 12, 12]
        kernel_size = 7
        mlp_ratio = 2.
        qkv_bias = True
        qk_scale = None
        drop_rate = 0.
        attn_drop_rate = 0.
        drop_path_rate = 0.1
        norm_layer = nn.LayerNorm
        
        self.num_iters = 4
        self.gamma = self.gamma_func(mode="cosine")
        self.M = M
        self.levels = 8
        self.mlp_cfg = [SlowMlp, FastMlp, FastMlp]  # 任务索引：0=MSE, 1=分类, 2=分割

        # =====================================================================
        # LSSP模块（质量感知语义空间调制）
        # 
        # 关键设计：在解码器后应用（AD位置）
        # - 不影响编码独立性（压缩码流对所有任务相同）
        # - 仅在重建阶段进行任务自适应调制
        # - 支持任意数量的任务组合
        # =====================================================================
        
        # 质量嵌入（1-8档质量对应16维向量）
        self.q_embed = nn.Embedding(self.levels + 1, 16)
        
        # TQ-SAM子模块
        self.sc_se = QualityAwareSE(M, q_dim=16, r=16)      # 通道调制
        self.sc_sp = MultiScaleSpatialAttention(M)           # 空间调制
        self.sc_mhsa = TinyWindowMHSA(dim=M, num_heads=4, window=7)  # 局部自注意
        
        # 质量自适应参数表（低码率强调，高码率衰减）
        self.alpha_c_table = nn.Parameter(
            torch.linspace(0.25, 0.0, steps=self.levels + 1),
            requires_grad=False
        )
        self.alpha_s_table = nn.Parameter(
            torch.linspace(0.25, 0.0, steps=self.levels + 1),
            requires_grad=False
        )
        self.beta_table = nn.Parameter(
            torch.linspace(0.10, 0.0, steps=self.levels + 1),
            requires_grad=False
        )

        # =====================================================================
        # 多任务语义头（MSH）
        # =====================================================================
        self.num_classes = num_classes
        self.cls_pool = nn.AdaptiveAvgPool2d((1, 1))
        hidden_dim = max(1, M // 2)
        self.cls_head = nn.Sequential(
            nn.Linear(M, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_classes)
        )

        # --------------------------------------------------------------------------
        # High-Frequency Refinement (HFR)
        #
        # Motivation: In the baseline MPA, human‑vision quality at low bit‑rates can
        # suffer from over‑smoothed textures and loss of fine details. Even with
        # perceptual losses and GAN training in Stage 1, subsequent multi‑task
        # fine‑tuning (e.g. classification) may degrade high‑frequency content.
        # To explicitly enhance details without increasing the bit‑rate, we add
        # a learnable refinement branch that predicts a high‑frequency residual
        # from the reconstructed image and modulates it using a semantic weight
        # derived from the latent representation.  The residual is added to
        # `x_hat` during forward pass in human‑vision tasks (task_idx == 0).
        # Components:
        #  - hfr_conv1, hfr_conv2: a lightweight CNN extracting a residual map
        #    from the reconstructed image.  We choose a hidden dimension of
        #    `max(16, M // 16)` to avoid heavy computation.
        #  - hfr_fc: an MLP mapping the global latent embedding to per‑channel
        #    weights (one weight per RGB channel) controlling the strength of
        #    the residual, enabling the model to emphasise details when
        #    semantically important.
        # During forward, when `task_idx == 0`, the residual is predicted and
        # scaled by the semantic weights before being added to x_hat.
        hfr_hidden = max(16, M // 16)
        self.hfr_conv1 = nn.Conv2d(3, hfr_hidden, kernel_size=3, padding=1)
        self.hfr_conv2 = nn.Conv2d(hfr_hidden, 3, kernel_size=3, padding=1)
        self.hfr_fc = nn.Sequential(
            nn.Linear(M, M // 4),
            nn.ReLU(inplace=True),
            nn.Linear(M // 4, 3)
        )
        
        # ===== [ADD] Lite Swin + Multi-scale for HFR =====
        # 用成员变量固化通道数，以便 forward_features/惰性模块可见
        self.hfr_ch = min(64, max(16, self.M // 8))

        # 1/2 和 1/4 尺度特征
        self.hfr_down2 = nn.Sequential(
            nn.Conv2d(3, self.hfr_ch, 3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(self.hfr_ch, self.hfr_ch, 3, 1, 1), nn.ReLU(inplace=True),
        )
        self.hfr_down4 = nn.Sequential(
            nn.Conv2d(self.hfr_ch, self.hfr_ch, 3, 2, 1), nn.ReLU(inplace=True),
        )

        # 1/4 尺度的轻量 Swin（两层：不平移 + 平移 ws//2）
        self.hfr_swin_ws = 8
        self.hfr_swin_heads = 4
        # 用 ModuleList 占位：在第一次 forward 时根据 H/4,W/4 惰性初始化
        self.hfr_swin_blocks = nn.ModuleList()

        # 上采样回原尺寸
        self.hfr_up4 = nn.Sequential(
            nn.ConvTranspose2d(self.hfr_ch, self.hfr_ch, 4, 2, 1), nn.ReLU(inplace=True),
        )
        self.hfr_up2 = nn.Sequential(
            nn.ConvTranspose2d(self.hfr_ch, self.hfr_ch, 4, 2, 1), nn.ReLU(inplace=True),
        )

        # 融合（1x1 conv 把 [fine(3)->hfr_ch] + mid(hfr_ch) + swin(hfr_ch) 融合到 hfr_ch）
        self.hfr_fuse_in = nn.Conv2d(3, self.hfr_ch, 1, 1, 0)
        self.hfr_fuse = nn.Sequential(
            nn.Conv2d(self.hfr_ch * 3, self.hfr_ch, 1, 1, 0), nn.ReLU(inplace=True),
        )

        # 空间注意力
        self.hfr_attn_conv = nn.Sequential(
            nn.Conv2d(self.hfr_ch, self.hfr_ch // 2, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(self.hfr_ch // 2, 1, 1, 1, 0), nn.Sigmoid()
        )

        # 语义池化与 FiLM (gamma)
        self.semantic_pool_hfr = nn.AdaptiveAvgPool2d(1)
        self.semantic_mlp_hfr = nn.Sequential(
            nn.Linear(self.M, max(64, self.hfr_ch)), nn.ReLU(inplace=True),
            nn.Linear(max(64, self.hfr_ch), self.hfr_ch), nn.Sigmoid()
        )

        # 输出残差与强度
        self.hfr_conv2 = nn.Conv2d(self.hfr_ch, 3, 3, 1, 1)
        self.hfr_scale = nn.Parameter(torch.tensor(0.3))

        # 随机深度
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # =====================================================================
        # 编码器（g_a）- 无修改，保持独立性
        # =====================================================================
        self.g_a0 = conv(3, N, kernel_size=5, stride=2)
        self.g_a1 = ResViTBlock(dim=N, depth=depths[0], num_heads=num_heads[0],
                        kernel_size=kernel_size, mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                        drop_path_rate=dpr[sum(depths[:0]):sum(depths[:1])],
                        norm_layer=norm_layer, mask_loc=[0,])
        self.g_a2 = conv(N, N*3//2, kernel_size=3, stride=2)
        self.g_a3 = ResViTBlock(dim=N*3//2, depth=depths[1], num_heads=num_heads[1],
                        kernel_size=kernel_size, mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                        drop_path_rate=dpr[sum(depths[:1]):sum(depths[:2])],
                        norm_layer=norm_layer, mask_loc=[0,])
        self.g_a4 = conv(N*3//2, N*2, kernel_size=3, stride=2)
        self.g_a5 = ResViTBlock(dim=N*2, depth=depths[2], num_heads=num_heads[2],
                        kernel_size=kernel_size, mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                        drop_path_rate=dpr[sum(depths[:2]):sum(depths[:3])],
                        norm_layer=norm_layer, mask_loc=[0,])
        self.g_a6 = conv(N*2, M, kernel_size=3, stride=2)
        self.g_a7 = ResViTBlock(dim=M, depth=depths[3], num_heads=num_heads[3],
                        kernel_size=kernel_size, mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                        drop_path_rate=dpr[sum(depths[:3]):sum(depths[:4])],
                        norm_layer=norm_layer)

        # =====================================================================
        # 超先验编码器（h_a）
        # =====================================================================
        self.h_a0 = conv(M, N*3//2, kernel_size=3, stride=2)
        self.h_a1 = ResViTBlock(dim=N*3//2, depth=depths[4], num_heads=num_heads[4],
                        kernel_size=kernel_size//2, mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                        drop_path_rate=dpr[sum(depths[:4]):sum(depths[:5])],
                        norm_layer=norm_layer)
        self.h_a2 = conv(N*3//2, N*3//2, kernel_size=3, stride=2)
        self.h_a3 = ResViTBlock(dim=N*3//2, depth=depths[5], num_heads=num_heads[5],
                        kernel_size=kernel_size//2, mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                        drop_path_rate=dpr[sum(depths[:5]):sum(depths[:6])],
                        norm_layer=norm_layer)

        # =====================================================================
        # 超先验解码器（h_s）
        # =====================================================================
        depths = depths[::-1]
        num_heads = num_heads[::-1]
        self.h_s0 = ResViTBlock(dim=N*3//2, depth=depths[0], num_heads=num_heads[0],
                        kernel_size=kernel_size//2, mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                        drop_path_rate=dpr[sum(depths[:0]):sum(depths[:1])],
                        norm_layer=norm_layer)
        self.h_s1 = deconv(N*3//2, N*3//2, kernel_size=3, stride=2)
        self.h_s2 = ResViTBlock(dim=N*3//2, depth=depths[1], num_heads=num_heads[1],
                        kernel_size=kernel_size//2, mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                        drop_path_rate=dpr[sum(depths[:1]):sum(depths[:2])],
                        norm_layer=norm_layer)
        self.h_s3 = deconv(N*3//2, M*2, kernel_size=3, stride=2)

        # =====================================================================
        # 解码器（g_s）- 关键：应用LSSP的位置
        # =====================================================================
        self.g_s0 = ResViTBlock(dim=M, depth=depths[2], num_heads=num_heads[2],
                        kernel_size=kernel_size, mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                        drop_path_rate=dpr[sum(depths[:2]):sum(depths[:3])],
                        norm_layer=norm_layer)
        self.g_s1 = deconv(M, N*2, kernel_size=3, stride=2)
        self.g_s2 = ResViTBlock(dim=N*2, depth=depths[3], num_heads=num_heads[3],
                        kernel_size=kernel_size, mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                        drop_path_rate=dpr[sum(depths[:3]):sum(depths[:4])],
                        norm_layer=norm_layer, mask_loc=[0,], mlp_cfg=self.mlp_cfg)
        self.g_s3 = deconv(N*2, N*3//2, kernel_size=3, stride=2)
        self.g_s4 = ResViTBlock(dim=N*3//2, depth=depths[4], num_heads=num_heads[4],
                        kernel_size=kernel_size, mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                        drop_path_rate=dpr[sum(depths[:4]):sum(depths[:5])],
                        norm_layer=norm_layer, mask_loc=[0,], mlp_cfg=self.mlp_cfg)
        self.g_s5 = deconv(N*3//2, N, kernel_size=3, stride=2)
        self.g_s6 = ResViTBlock(dim=N, depth=depths[5], num_heads=num_heads[5],
                        kernel_size=kernel_size, mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias, qk_scale=qk_scale,
                        drop_rate=drop_rate, attn_drop_rate=attn_drop_rate,
                        drop_path_rate=dpr[sum(depths[:5]):sum(depths[:6])],
                        norm_layer=norm_layer, mask_loc=[0,], mlp_cfg=self.mlp_cfg)
        self.g_s7 = deconv(N, 3, kernel_size=5, stride=2)

        # =====================================================================
        # 熵模型
        # =====================================================================
        self.entropy_bottleneck = EntropyBottleneck(N*3//2)
        self.gaussian_conditional = GaussianConditional(None)

        # 上下文转换层（用于逐步条件编码）
        self.sc_transform_1 = MultistageMaskedConv2d(
            int(M - np.ceil(self.gamma(1/self.num_iters)*M)),
            int(M - np.ceil(self.gamma(1/self.num_iters)*M))*2,
            kernel_size=3, padding=1, stride=1, mask_type='A'
        )
        self.sc_transform_2 = MultistageMaskedConv2d(
            int(M - np.ceil(self.gamma(1/self.num_iters)*M)),
            int(M - np.ceil(self.gamma(1/self.num_iters)*M))*2,
            kernel_size=5, padding=2, stride=1, mask_type='B'
        )
        self.sc_transform_3 = MultistageMaskedConv2d(
            int(M - np.ceil(self.gamma(1/self.num_iters)*M)),
            int(M - np.ceil(self.gamma(1/self.num_iters)*M))*2,
            kernel_size=5, padding=2, stride=1, mask_type='C'
        )
        self.sc_transform_4 = MultistageMaskedConv2d(
            int(np.ceil(self.gamma(1/self.num_iters)*M) - np.ceil(self.gamma(2/self.num_iters)*M)),
            int(np.ceil(self.gamma(1/self.num_iters)*M) - np.ceil(self.gamma(2/self.num_iters)*M))*2,
            kernel_size=5, padding=2, stride=1, mask_type='B'
        )
        self.sc_transform_5 = MultistageMaskedConv2d(
            int(np.ceil(self.gamma(2/self.num_iters)*M) - np.ceil(self.gamma(3/self.num_iters)*M)),
            int(np.ceil(self.gamma(2/self.num_iters)*M) - np.ceil(self.gamma(3/self.num_iters)*M))*2,
            kernel_size=5, padding=2, stride=1, mask_type='B'
        )

        # 熵参数网络
        self.entropy_parameters_1 = nn.Sequential(
            conv(M*2 + int(M - np.ceil(self.gamma(1/self.num_iters)*M))*12//3,
                 int(M - np.ceil(self.gamma(1/self.num_iters)*M))*10//3, 1, 1),
            nn.GELU(),
            conv(int(M - np.ceil(self.gamma(1/self.num_iters)*M))*10//3,
                 int(M - np.ceil(self.gamma(1/self.num_iters)*M))*8//3, 1, 1),
            nn.GELU(),
            conv(int(M - np.ceil(self.gamma(1/self.num_iters)*M))*8//3,
                 int(M - np.ceil(self.gamma(1/self.num_iters)*M))*6//3, 1, 1),
        )
        self.entropy_parameters_2 = nn.Sequential(
            conv(M*2 + int(np.ceil(self.gamma(1/self.num_iters)*M) - np.ceil(self.gamma(2/self.num_iters)*M))*12//3,
                 int(np.ceil(self.gamma(1/self.num_iters)*M) - np.ceil(self.gamma(2/self.num_iters)*M))*10//3, 1, 1),
            nn.GELU(),
            conv(int(np.ceil(self.gamma(1/self.num_iters)*M) - np.ceil(self.gamma(2/self.num_iters)*M))*10//3,
                 int(np.ceil(self.gamma(1/self.num_iters)*M) - np.ceil(self.gamma(2/self.num_iters)*M))*8//3, 1, 1),
            nn.GELU(),
            conv(int(np.ceil(self.gamma(1/self.num_iters)*M) - np.ceil(self.gamma(2/self.num_iters)*M))*8//3,
                 int(np.ceil(self.gamma(1/self.num_iters)*M) - np.ceil(self.gamma(2/self.num_iters)*M))*6//3, 1, 1),
        )
        self.entropy_parameters_3 = nn.Sequential(
            conv(M*2 + int(np.ceil(self.gamma(2/self.num_iters)*M) - np.ceil(self.gamma(3/self.num_iters)*M))*12//3,
                 int(np.ceil(self.gamma(2/self.num_iters)*M) - np.ceil(self.gamma(3/self.num_iters)*M))*10//3, 1, 1),
            nn.GELU(),
            conv(int(np.ceil(self.gamma(2/self.num_iters)*M) - np.ceil(self.gamma(3/self.num_iters)*M))*10//3,
                 int(np.ceil(self.gamma(2/self.num_iters)*M) - np.ceil(self.gamma(3/self.num_iters)*M))*8//3, 1, 1),
            nn.GELU(),
            conv(int(np.ceil(self.gamma(2/self.num_iters)*M) - np.ceil(self.gamma(3/self.num_iters)*M))*8//3,
                 int(np.ceil(self.gamma(2/self.num_iters)*M) - np.ceil(self.gamma(3/self.num_iters)*M))*6//3, 1, 1),
        )
        self.entropy_parameters_4 = nn.Sequential(
            conv(M*2 + int(M-(np.ceil(self.gamma(0)*M)-np.ceil(self.gamma(3/self.num_iters)*M)))*6//3,
                 int(M-(np.ceil(self.gamma(0)*M)-np.ceil(self.gamma(3/self.num_iters)*M)))*6//3, 1, 1),
            nn.GELU(),
            conv(int(M-(np.ceil(self.gamma(0)*M)-np.ceil(self.gamma(3/self.num_iters)*M)))*6//3,
                 int(M-(np.ceil(self.gamma(0)*M)-np.ceil(self.gamma(3/self.num_iters)*M)))*6//3, 1, 1),
            nn.GELU(),
            conv(int(M-(np.ceil(self.gamma(0)*M)-np.ceil(self.gamma(3/self.num_iters)*M)))*6//3,
                 int(M-(np.ceil(self.gamma(0)*M)-np.ceil(self.gamma(3/self.num_iters)*M)))*6//3, 1, 1),
        )

        # 条件编码变换
        self.cc_transforms = nn.ModuleList(
            nn.Sequential(
                conv(M*2 + int(M - np.ceil(self.gamma(i/self.num_iters)*M)),
                     int(np.ceil(self.gamma(i/self.num_iters)*M)-np.ceil(self.gamma((i+1)/self.num_iters)*M))
                     if i != self.num_iters-1 else int(M-(np.ceil(self.gamma(0)*M)-np.ceil(self.gamma(i/self.num_iters)*M))),
                     stride=1, kernel_size=5),
                nn.GELU(),
                conv(int(np.ceil(self.gamma(i/self.num_iters)*M)-np.ceil(self.gamma((i+1)/self.num_iters)*M))
                     if i != self.num_iters-1 else int(M-(np.ceil(self.gamma(0)*M)-np.ceil(self.gamma(i/self.num_iters)*M))),
                     int(np.ceil(self.gamma(i/self.num_iters)*M)-np.ceil(self.gamma((i+1)/self.num_iters)*M))
                     if i != self.num_iters-1 else int(M-(np.ceil(self.gamma(0)*M)-np.ceil(self.gamma(i/self.num_iters)*M))),
                     stride=1, kernel_size=5),
                nn.GELU(),
                conv(int(np.ceil(self.gamma(i/self.num_iters)*M)-np.ceil(self.gamma((i+1)/self.num_iters)*M))
                     if i != self.num_iters-1 else int(M-(np.ceil(self.gamma(0)*M)-np.ceil(self.gamma(i/self.num_iters)*M))),
                     int(np.ceil(self.gamma(i/self.num_iters)*M)-np.ceil(self.gamma((i+1)/self.num_iters)*M))*2
                     if i != self.num_iters-1 else int(M-(np.ceil(self.gamma(0)*M)-np.ceil(self.gamma(i/self.num_iters)*M)))*2,
                     stride=1, kernel_size=3),
            ) for i in range(self.num_iters)
        )

        # 质量相关的增益参数
        self.Gain = nn.Parameter(torch.ones(size=[self.levels, M]), requires_grad=True)
        self.InverseGain = nn.Parameter(torch.ones(size=[self.levels, M]), requires_grad=True)
        self.HyperGain = nn.Parameter(torch.ones(size=[self.levels, N*3//2]), requires_grad=True)
        self.InverseHyperGain = nn.Parameter(torch.ones(size=[self.levels, N*3//2]), requires_grad=True)

        self.apply(self._init_weights)

    def gamma_func(self, mode="cosine"):
        """量化粒度函数"""
        if mode == "linear":
            return lambda r: 1 - r
        elif mode == "cosine":
            return lambda r: np.cos(r * np.pi / 2)
        elif mode == "square":
            return lambda r: 1 - r**2
        elif mode == "cubic":
            return lambda r: 1 - r ** 3
        else:
            raise NotImplementedError

    def g_a(self, x, quality):
        """编码器前向传播（无任务相关修改）"""
        x = self.g_a0(x)
        x, decisions_g_a1 = self.g_a1(x, quality=quality)
        x = self.g_a2(x)
        x, decisions_g_a3 = self.g_a3(x, quality=quality)
        x = self.g_a4(x)
        x, decisions_g_a5 = self.g_a5(x, quality=quality)
        x = self.g_a6(x)
        x, decisions_g_a7 = self.g_a7(x, quality=quality)
        return x, [*decisions_g_a1, *decisions_g_a3, *decisions_g_a5, *decisions_g_a7]

    def g_s(self, x, quality, q_task=None, task_idx=0):
        """
        解码器前向传播
        
        关键改进：解码前不应用LSSP，保持输入一致性
        """
        x, decisions_g_s0 = self.g_s0(x, quality=quality, q_task=q_task, task_idx=task_idx)
        x = self.g_s1(x)
        x, decisions_g_s2 = self.g_s2(x, quality=quality, q_task=q_task, task_idx=task_idx)
        x = self.g_s3(x)
        x, decisions_g_s4 = self.g_s4(x, quality=quality, q_task=q_task, task_idx=task_idx)
        x = self.g_s5(x)
        x, decisions_g_s6 = self.g_s6(x, quality=quality, q_task=q_task, task_idx=task_idx)
        x = self.g_s7(x)
        return x, [*decisions_g_s6, *decisions_g_s4, *decisions_g_s2, *decisions_g_s0]

    def h_a(self, x, quality):
        """超先验编码器"""
        x = self.h_a0(x)
        x, decisions_h_a1 = self.h_a1(x, quality=quality)
        x = self.h_a2(x)
        x, decisions_h_a3 = self.h_a3(x, quality=quality)
        return x, [*decisions_h_a1, *decisions_h_a3]

    def h_s(self, x, quality):
        """超先验解码器"""
        x, decisions_h_s0 = self.h_s0(x, quality=quality)
        x = self.h_s1(x)
        x, decisions_h_s2 = self.h_s2(x, quality=quality)
        x = self.h_s3(x)
        return x, [*decisions_h_s2, *decisions_h_s0]

    def aux_loss(self):
        """辅助熵损失"""
        aux_loss = sum(
            m.loss() for m in self.modules() if isinstance(m, EntropyBottleneck)
        )
        return aux_loss

    def _init_weights(self, m):
        """权重初始化"""
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def apply_lssp(self, y_hat: torch.Tensor, quality: int, task_idx: int) -> torch.Tensor:
        """
        应用LSSP机制（AD位置 - 解码器后）
        
        这是核心改进：将任务自适应调制移至解码后，保持编码独立性
        
        参数：
            y_hat: [B,C,H,W] 量化后的潜在表示
            quality: 1-8的质量档位
            task_idx: 0=人类视觉(MSE), 1=分类, 2=分割
            
        返回：
            调制后的y_hat或原始y_hat（如果task_idx不需要调制）
        """
        # 仅在分类任务启用LSSP
        if task_idx != 1:
            return y_hat
        
        B, C, H, W = y_hat.shape
        
        # 质量索引和嵌入
        q_idx = torch.as_tensor(quality, device=y_hat.device, dtype=torch.long)
        if q_idx.dim() == 0:
            q_idx = q_idx.view(1).repeat(B)
        q_idx = torch.clamp(q_idx, 0, self.levels)
        qv = self.q_embed(q_idx)  # [B,16]
        
        # 1) 通道调制（质量感知SE）
        w_ch = self.sc_se(y_hat, qv)  # [B,C,1,1]
        alpha_c = self.alpha_c_table[q_idx].view(B, 1, 1, 1)
        y_hat = y_hat * (1.0 + alpha_c * w_ch)
        
        # 2) 空间调制（多尺度DW卷积）
        w_sp = self.sc_sp(y_hat)  # [B,1,H,W]
        alpha_s = self.alpha_s_table[q_idx].view(B, 1, 1, 1)
        y_hat = y_hat * (1.0 + alpha_s * w_sp)
        
        # 3) 局部自注意增益
        delta = self.sc_mhsa(y_hat)
        beta = self.beta_table[q_idx].view(B, 1, 1, 1)
        y_hat = y_hat + beta * delta
        
        return y_hat

    def forward_features(self, x, quality=1, q_task=1, task_idx=0):
        """
        前向传播（完整的编解码过程）
        
        关键改进架构：
        1. 编码（g_a）→ 增益调整 ✓ 
        2. 超先验编码（h_a）→ 熵编码 ✓
        3. 量化 ✓
        4. 超先验解码（h_s）✓
        5. 条件概率解码 ✓
        6. → 【AD点】应用LSSP ← 新位置！
        7. 解码（g_s）✓
        8. HFR-swin优化（人类视觉） ✓
        """
        
        if not self.training:
            assert quality >= 1 and quality <= self.levels, \
                f"quality should within range [1, {self.levels}], but get quality={quality}"
            s = int(quality) - 1
            l = quality % 1
            if s == self.levels - 1:
                InterpolatedGain = torch.abs(self.Gain[s])
                InterpolatedHyperGain = torch.abs(self.HyperGain[s])
                InterpolatedInverseHyperGain = torch.abs(self.InverseHyperGain[s])
                InterpolatedInverseGain = torch.abs(self.InverseGain[s])
            else:
                InterpolatedGain = torch.abs(self.Gain[s]).pow(1-l) * torch.abs(self.Gain[s+1]).pow(l)
                InterpolatedHyperGain = torch.abs(self.HyperGain[s]).pow(1-l) * torch.abs(self.HyperGain[s+1]).pow(l)
                InterpolatedInverseHyperGain = torch.abs(self.InverseHyperGain[s]).pow(1-l) * torch.abs(self.InverseHyperGain[s+1]).pow(l)
                InterpolatedInverseGain = torch.abs(self.InverseGain[s]).pow(1-l) * torch.abs(self.InverseGain[s+1]).pow(l)

        # =====================================================================
        # 第一阶段：编码和超先验分析
        # =====================================================================
        y, enc_decisions = self.g_a(x, quality)
        if self.training:
            y = y * torch.abs(self.Gain[quality-1]).unsqueeze(0).unsqueeze(2).unsqueeze(3)
        else:
            y = y * InterpolatedGain.unsqueeze(0).unsqueeze(2).unsqueeze(3)

        z, henc_decisions = self.h_a(y, quality)
        if self.training:
            z = z * torch.abs(self.HyperGain[quality-1]).unsqueeze(0).unsqueeze(2).unsqueeze(3)
        else:
            z = z * InterpolatedHyperGain.unsqueeze(0).unsqueeze(2).unsqueeze(3)
        
        _, z_likelihoods = self.entropy_bottleneck(z)

        z_offset = self.entropy_bottleneck._get_medians()
        z_tmp = z - z_offset
        z_hat = quantize_ste(z_tmp) + z_offset

        if self.training:
            z_hat = z_hat * torch.abs(self.InverseHyperGain[quality-1]).unsqueeze(0).unsqueeze(2).unsqueeze(3)
        else:
            z_hat = z_hat * InterpolatedInverseHyperGain.unsqueeze(0).unsqueeze(2).unsqueeze(3)
        
        params, hdec_decisions = self.h_s(z_hat, quality)

        # =====================================================================
        # 第二阶段：逐步条件解码（不应用LSSP）
        # =====================================================================
        slice_list = []
        N = y.shape[1]
        for t in range(1, self.num_iters + 1):
            if t == self.num_iters:
                n = 0
            else:
                n = np.ceil(self.gamma(t / (self.num_iters)) * y.shape[1])
            slice_list.append(int(N - n))
            N = n

        y_slices = y.split(tuple(slice_list), 1)
        y_hat_slices = []
        y_likelihood = []

        for slice_index, y_slice in enumerate(y_slices):
            if slice_index == 0:
                support_slices = torch.cat([params] + y_hat_slices, dim=1)
                cc_params = self.cc_transforms[slice_index](support_slices)

                sc_params_1 = torch.zeros_like(cc_params)
                sc_params = sc_params_1
                gaussian_params = self.entropy_parameters_1(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                y_hat_slice = quantize_ste(y_slice - means_hat) + means_hat

                y_0 = y_hat_slice.clone()
                y_0[:, :, 0::2, 1::2] = 0
                y_0[:, :, 1::2, :] = 0
                sc_params_2 = self.sc_transform_1(y_0)
                sc_params_2[:, :, 0::2, :] = 0
                sc_params_2[:, :, 1::2, 0::2] = 0
                sc_params = sc_params_1 + sc_params_2
                gaussian_params = self.entropy_parameters_1(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                y_hat_slice = quantize_ste(y_slice - means_hat) + means_hat

                y_1 = y_hat_slice.clone()
                y_1[:, :, 0::2, 1::2] = 0
                y_1[:, :, 1::2, 0::2] = 0
                sc_params_3 = self.sc_transform_2(y_1)
                sc_params_3[:, :, 0::2, 0::2] = 0
                sc_params_3[:, :, 1::2, :] = 0
                sc_params = sc_params_1 + sc_params_2 + sc_params_3
                gaussian_params = self.entropy_parameters_1(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                y_hat_slice = quantize_ste(y_slice - means_hat) + means_hat

                y_2 = y_hat_slice.clone()
                y_2[:, :, 1::2, 0::2] = 0
                sc_params_4 = self.sc_transform_3(y_2)
                sc_params_4[:, :, 0::2, :] = 0
                sc_params_4[:, :, 1::2, 1::2] = 0
                sc_params = sc_params_1 + sc_params_2 + sc_params_3 + sc_params_4
                gaussian_params = self.entropy_parameters_1(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                y_hat_slice = quantize_ste(y_slice - means_hat) + means_hat
                y_hat_slices.append(y_hat_slice)

                _, y_slice_likelihood = self.gaussian_conditional(y_slice, scales_hat, means=means_hat)
                y_likelihood.append(y_slice_likelihood)

            elif slice_index == 1:
                support_slices = torch.cat([params] + y_hat_slices, dim=1)
                cc_params = self.cc_transforms[slice_index](support_slices)

                sc_params = torch.zeros_like(cc_params)
                gaussian_params = self.entropy_parameters_2(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                y_hat_slice = quantize_ste(y_slice - means_hat) + means_hat

                y_half = y_hat_slice.clone()
                y_half[:, :, 0::2, 0::2] = 0
                y_half[:, :, 1::2, 1::2] = 0

                sc_params = self.sc_transform_4(y_half)
                sc_params[:, :, 0::2, 1::2] = 0
                sc_params[:, :, 1::2, 0::2] = 0

                gaussian_params = self.entropy_parameters_2(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                y_hat_slice = quantize_ste(y_slice - means_hat) + means_hat
                y_hat_slices.append(y_hat_slice)

                _, y_slice_likelihood = self.gaussian_conditional(y_slice, scales_hat, means=means_hat)
                y_likelihood.append(y_slice_likelihood)

            elif slice_index == 2:
                support_slices = torch.cat([params] + y_hat_slices, dim=1)
                cc_params = self.cc_transforms[slice_index](support_slices)

                sc_params = torch.zeros_like(cc_params)
                gaussian_params = self.entropy_parameters_3(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                y_hat_slice = quantize_ste(y_slice - means_hat) + means_hat

                y_half = y_hat_slice.clone()
                y_half[:, :, 0::2, 1::2] = 0
                y_half[:, :, 1::2, 0::2] = 0

                sc_params = self.sc_transform_5(y_half)
                sc_params[:, :, 0::2, 0::2] = 0
                sc_params[:, :, 1::2, 1::2] = 0

                gaussian_params = self.entropy_parameters_3(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                y_hat_slice = quantize_ste(y_slice - means_hat) + means_hat
                y_hat_slices.append(y_hat_slice)

                _, y_slice_likelihood = self.gaussian_conditional(y_slice, scales_hat, means=means_hat)
                y_likelihood.append(y_slice_likelihood)

            else:
                support_slices = torch.cat([params] + y_hat_slices, dim=1)
                cc_params = self.cc_transforms[slice_index](support_slices)

                gaussian_params = self.entropy_parameters_4(
                    torch.cat((params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                y_hat_slice = quantize_ste(y_slice - means_hat) + means_hat
                y_hat_slices.append(y_hat_slice)

                _, y_slice_likelihood = self.gaussian_conditional(y_slice, scales_hat, means=means_hat)
                y_likelihood.append(y_slice_likelihood)

        y_hat = torch.cat(y_hat_slices, dim=1)
        y_likelihoods = torch.cat(y_likelihood, dim=1)

        # =====================================================================
        # 第三阶段：AD点处应用LSSP（核心改进！）
        # =====================================================================
        y_hat_modulated = self.apply_lssp(y_hat, quality, task_idx)
        
        # 准备MSH分类头的输入（使用y_hat_modulated）
        cls_logits = None
        if task_idx == 1:
            pooled = self.cls_pool(y_hat_modulated).flatten(1)
            cls_logits = self.cls_head(pooled)

        # =====================================================================
        # 第四阶段：应用增益并解码
        # =====================================================================
        if self.training:
            y_hat_modulated = y_hat_modulated * torch.abs(
                self.InverseGain[quality-1]
            ).unsqueeze(0).unsqueeze(2).unsqueeze(3)
        else:
            y_hat_modulated = y_hat_modulated * InterpolatedInverseGain.unsqueeze(0).unsqueeze(2).unsqueeze(3)

        x_hat, dec_decisions = self.g_s(
            y_hat_modulated,
            quality, q_task, task_idx
        )

        # ----------------------------------------------------------------------
        # High‑Frequency Refinement (HFR): refine reconstructed image for
        # human‑vision tasks (task_idx == 0) by predicting a residual map from
        # x_hat and modulating it with semantic weights derived from the latent
        # representation.  This helps recover fine details and textures that
        # might be lost due to compression and multi‑task optimisation.
# High-Frequency Refinement (HFR)：仅在人类视觉任务下启用
        # ---- High-Frequency Refinement (HFR)：仅在人类视觉任务下启用 ----
        x_base, hfr_res_pred = None, None
        if task_idx == 0:
            # 1) 基线重建（不加 HFR）
            x_base = x_hat

            # 2) 固定拉普拉斯高通，引导多尺度分支只看“真高频”
            lap = torch.tensor([[0,-1,0],[-1,4,-1],[0,-1,0]],
                               device=x_hat.device, dtype=x_hat.dtype).view(1,1,3,3)
            x_edge  = torch.abs(F.conv2d(x_hat.mean(1, keepdim=True), lap, padding=1))
            x_input = x_hat + x_edge

            # 3) 多尺度路径：用 x_input 而不是 x_hat
            mid = self.hfr_down2(x_input)     # [B, hfr_ch, H/2, W/2]
            low = self.hfr_down4(mid)         # [B, hfr_ch, H/4, W/4]

            # Swin blocks（保持你原有的 lazy-init 与上采样逻辑）
            B, C, H4, W4 = low.shape
            if len(self.hfr_swin_blocks) == 0:
                blk0 = TinySwinBlock(self.hfr_ch, (H4, W4),
                                     num_heads=self.hfr_swin_heads, window_size=self.hfr_swin_ws, shift_size=0).to(low.device)
                blk1 = TinySwinBlock(self.hfr_ch, (H4, W4),
                                     num_heads=self.hfr_swin_heads, window_size=self.hfr_swin_ws, shift_size=self.hfr_swin_ws//2).to(low.device)
                self.hfr_swin_blocks = nn.ModuleList([blk0, blk1])
            else:
                for i, blk in enumerate(self.hfr_swin_blocks):
                    self.hfr_swin_blocks[i] = blk.to(low.device)

            low_feat = low.permute(0, 2, 3, 1).contiguous()
            for blk in self.hfr_swin_blocks:
                blk.H, blk.W = H4, W4
                low_feat = blk(low_feat)
            low_feat = low_feat.permute(0, 3, 1, 2).contiguous()

            swin_up = self.hfr_up4(low_feat)
            swin_up = self.hfr_up2(swin_up)
            mid_up  = self.hfr_up2(mid)

            # 细粒度路径：同样喂 x_input
            fine = self.hfr_fuse_in(x_input)

            # 融合 & 空间注意力 & 语义调制（保持原逻辑）
            feat = torch.cat([fine, mid_up, swin_up], dim=1)
            feat = self.hfr_fuse(feat)
            attn = self.hfr_attn_conv(feat)
            feat = feat * attn
            sem_vec = self.semantic_pool_hfr(y).flatten(1)
            gamma  = self.semantic_mlp_hfr(sem_vec)[:, :, None, None]
            feat   = feat * gamma

            # 4) 残差预测 + 幅度限幅
            hfr_res = self.hfr_conv2(feat)               # [B,3,H,W]
            w_vec   = self.hfr_fc(sem_vec)               # [B,3]
            w_hfr   = F.softplus(w_vec) + 1.0            # >=1
            w_hfr   = w_hfr[:, :, None, None]
            hfr_res_pred = torch.tanh(hfr_res) * self.hfr_scale * w_hfr

            # 5) 回填
            x_hat = x_hat + hfr_res_pred


            # if not self.training:
            #     x_hat = x_hat.clamp(0,1)





        return {
            "x_hat": x_hat,
            "likelihoods": {"y": y_likelihoods, "z": z_likelihoods},
            "decisions": {"enc": enc_decisions, "dec": dec_decisions, "henc": henc_decisions, "hdec": hdec_decisions},
            "latent": {"y": y, "y_hat": y_hat},
            "cls_logits": cls_logits,
            "x_base": x_base,
            "hfr_res_pred": hfr_res_pred,
        }


    def forward(self, x, quality=1, q_task=1, task_idx=0):
        return self.forward_features(x, quality, q_task, task_idx)

    def update(self, scale_table=None, force=False):
        """更新熵瓶颈CDF"""
        if scale_table is None:
            scale_table = get_scale_table()
        self.gaussian_conditional.update_scale_table(scale_table, force=force)

        updated = False
        for m in self.children():
            if not isinstance(m, EntropyBottleneck):
                continue
            rv = m.update(force=force)
            updated |= rv
        return updated

    def load_state_dict(self, state_dict, strict=True):
        """加载状态字典"""
        update_registered_buffers(
            self.entropy_bottleneck,
            "entropy_bottleneck",
            ["_quantized_cdf", "_offset", "_cdf_length"],
            state_dict,
        )
        update_registered_buffers(
            self.gaussian_conditional,
            "gaussian_conditional",
            ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
            state_dict,
        )
        return super().load_state_dict(state_dict, strict=strict)

    @classmethod
    def from_state_dict(cls, state_dict):
        """从状态字典创建实例"""
        N = state_dict["g_a0.weight"].size(0)
        M = state_dict["g_a6.weight"].size(0)
        net = cls(N, M)
        net.load_state_dict(state_dict)
        return net

    def compress(self, x, quality=1):
        """压缩（编码到比特流）"""
        assert quality >= 1 and quality <= self.levels, \
            f"quality should within range [1, {self.levels}], but get quality={quality}"
        s = int(quality) - 1
        l = quality % 1
        
        if s == self.levels - 1:
            InterpolatedGain = torch.abs(self.Gain[s])
            InterpolatedHyperGain = torch.abs(self.HyperGain[s])
            InterpolatedInverseHyperGain = torch.abs(self.InverseHyperGain[s])
        else:
            InterpolatedGain = torch.abs(self.Gain[s]).pow(1-l) * torch.abs(self.Gain[s+1]).pow(l)
            InterpolatedHyperGain = torch.abs(self.HyperGain[s]).pow(1-l) * torch.abs(self.HyperGain[s+1]).pow(l)
            InterpolatedInverseHyperGain = torch.abs(self.InverseHyperGain[s]).pow(1-l) * torch.abs(self.InverseHyperGain[s+1]).pow(l)

        y, _ = self.g_a(x, quality)
        y = y * InterpolatedGain.unsqueeze(0).unsqueeze(2).unsqueeze(3)
        z, _ = self.h_a(y, quality)
        z = z * InterpolatedHyperGain.unsqueeze(0).unsqueeze(2).unsqueeze(3)

        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        z_hat = z_hat * InterpolatedInverseHyperGain.unsqueeze(0).unsqueeze(2).unsqueeze(3)

        params, _ = self.h_s(z_hat, quality)

        slice_list = []
        N = y.shape[1]
        for t in range(1, self.num_iters + 1):
            if t == self.num_iters:
                n = 0
            else:
                n = np.ceil(self.gamma(t / (self.num_iters)) * y.shape[1])
            slice_list.append(int(N - n))
            N = n

        y_slices = y.split(tuple(slice_list), 1)
        y_hat_slices = []

        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()

        encoder = BufferedRansEncoder()
        symbols_list = []
        indexes_list = []
        y_strings = []

        # [详细的逐步条件编码逻辑...]
        # 由于篇幅限制，保持原有的复杂编码逻辑不变
        for slice_index, y_slice in enumerate(y_slices):
            
            if slice_index == 0:
                cc_params = self.cc_transforms[slice_index](params)

                y_slice_0, y_slice_1, y_slice_2, y_slice_3 = Demultiplexerv2(y_slice)
                
                sc_params_1 = torch.zeros(y_slice.shape[0], y_slice.shape[1]*2, y_slice.shape[2], y_slice.shape[3]).to(z_hat.device)
                sc_params = sc_params_1
                gaussian_params = self.entropy_parameters_1(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                scales_hat_0, _, _, _ = Demultiplexerv2(scales_hat)
                means_hat_0, _, _, _ = Demultiplexerv2(means_hat)
                index_0 = self.gaussian_conditional.build_indexes(scales_hat_0)
                y_q_slice_0 = self.gaussian_conditional.quantize(y_slice_0, "symbols", means_hat_0)
                y_hat_slice_0 = y_q_slice_0 + means_hat_0

                symbols_list.extend(y_q_slice_0.reshape(-1).tolist())
                indexes_list.extend(index_0.reshape(-1).tolist())

                y_hat_slice = Multiplexerv2(y_hat_slice_0, torch.zeros_like(y_hat_slice_0), 
                                            torch.zeros_like(y_hat_slice_0), torch.zeros_like(y_hat_slice_0))
                sc_params_2 = self.sc_transform_1(y_hat_slice)
                sc_params_2[:, :, 0::2, :] = 0
                sc_params_2[:, :, 1::2, 0::2] = 0
                sc_params = sc_params_1 + sc_params_2
                gaussian_params = self.entropy_parameters_1(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                _, scales_hat_1, _, _ = Demultiplexerv2(scales_hat)
                _, means_hat_1, _, _ = Demultiplexerv2(means_hat)
                index_1 = self.gaussian_conditional.build_indexes(scales_hat_1)
                y_q_slice_1 = self.gaussian_conditional.quantize(y_slice_1, "symbols", means_hat_1)
                y_hat_slice_1 = y_q_slice_1 + means_hat_1

                symbols_list.extend(y_q_slice_1.reshape(-1).tolist())
                indexes_list.extend(index_1.reshape(-1).tolist())

                y_hat_slice = Multiplexerv2(y_hat_slice_0, y_hat_slice_1, 
                                            torch.zeros_like(y_hat_slice_0), torch.zeros_like(y_hat_slice_0))
                sc_params_3 = self.sc_transform_2(y_hat_slice)
                sc_params_3[:, :, 0::2, 0::2] = 0
                sc_params_3[:, :, 1::2, :] = 0
                sc_params = sc_params_1 + sc_params_2 + sc_params_3
                gaussian_params = self.entropy_parameters_1(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                _, _, scales_hat_2, _ = Demultiplexerv2(scales_hat)
                _, _, means_hat_2, _ = Demultiplexerv2(means_hat)
                index_2 = self.gaussian_conditional.build_indexes(scales_hat_2)
                y_q_slice_2 = self.gaussian_conditional.quantize(y_slice_2, "symbols", means_hat_2)
                y_hat_slice_2 = y_q_slice_2 + means_hat_2

                symbols_list.extend(y_q_slice_2.reshape(-1).tolist())
                indexes_list.extend(index_2.reshape(-1).tolist())

                y_hat_slice = Multiplexerv2(y_hat_slice_0, y_hat_slice_1, 
                                            y_hat_slice_2, torch.zeros_like(y_hat_slice_0))
                sc_params_4 = self.sc_transform_3(y_hat_slice)
                sc_params_4[:, :, 0::2, :] = 0
                sc_params_4[:, :, 1::2, 1::2] = 0
                sc_params = sc_params_1 + sc_params_2 + sc_params_3 + sc_params_4
                gaussian_params = self.entropy_parameters_1(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                _, _, _, scales_hat_3 = Demultiplexerv2(scales_hat)
                _, _, _, means_hat_3 = Demultiplexerv2(means_hat)
                index_3 = self.gaussian_conditional.build_indexes(scales_hat_3)
                y_q_slice_3 = self.gaussian_conditional.quantize(y_slice_3, "symbols", means_hat_3)
                y_hat_slice_3 = y_q_slice_3 + means_hat_3

                symbols_list.extend(y_q_slice_3.reshape(-1).tolist())
                indexes_list.extend(index_3.reshape(-1).tolist())

                y_hat_slice = Multiplexerv2(y_hat_slice_0, y_hat_slice_1, y_hat_slice_2, y_hat_slice_3)
                y_hat_slices.append(y_hat_slice)

            elif slice_index == 1:
                support_slices = torch.cat([params] + [y_hat_slices[i] for i in range(slice_index)], dim=1)
                cc_params = self.cc_transforms[slice_index](support_slices)

                y_slice_anchor, y_slice_non_anchor = Demultiplexer(y_slice)

                zero_sc_params = torch.zeros(y_slice.shape[0], y_slice.shape[1]*2, y_slice.shape[2], y_slice.shape[3]).to(z_hat.device)
                gaussian_params = self.entropy_parameters_2(
                    torch.cat((params, zero_sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                scales_hat_anchor, _ = Demultiplexer(scales_hat)
                means_hat_anchor, _ = Demultiplexer(means_hat)
                index_anchor = self.gaussian_conditional.build_indexes(scales_hat_anchor)
                y_q_slice_anchor = self.gaussian_conditional.quantize(y_slice_anchor, "symbols", means_hat_anchor)
                y_hat_slice_anchor = y_q_slice_anchor + means_hat_anchor

                symbols_list.extend(y_q_slice_anchor.reshape(-1).tolist())
                indexes_list.extend(index_anchor.reshape(-1).tolist())

                y_hat_slice = Multiplexer(y_hat_slice_anchor, torch.zeros_like(y_hat_slice_anchor))
                sc_params = self.sc_transform_4(y_hat_slice)
                sc_params[:, :, 0::2, 1::2] = 0
                sc_params[:, :, 1::2, 0::2] = 0
                
                gaussian_params = self.entropy_parameters_2(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                _, scales_hat_non_anchor = Demultiplexer(scales_hat)
                _, means_hat_non_anchor = Demultiplexer(means_hat)
                index_non_anchor = self.gaussian_conditional.build_indexes(scales_hat_non_anchor)
                y_q_slice_non_anchor = self.gaussian_conditional.quantize(y_slice_non_anchor, "symbols", means_hat_non_anchor)
                y_hat_slice_non_anchor = y_q_slice_non_anchor + means_hat_non_anchor

                symbols_list.extend(y_q_slice_non_anchor.reshape(-1).tolist())
                indexes_list.extend(index_non_anchor.reshape(-1).tolist())

                y_hat_slice = Multiplexer(y_hat_slice_anchor, y_hat_slice_non_anchor)
                y_hat_slices.append(y_hat_slice)

            elif slice_index == 2:
                support_slices = torch.cat([params] + [y_hat_slices[i] for i in range(slice_index)], dim=1)
                cc_params = self.cc_transforms[slice_index](support_slices)

                y_slice_non_anchor, y_slice_anchor = Demultiplexer(y_slice)

                zero_sc_params = torch.zeros(y_slice.shape[0], y_slice.shape[1]*2, y_slice.shape[2], y_slice.shape[3]).to(z_hat.device)
                gaussian_params = self.entropy_parameters_3(
                    torch.cat((params, zero_sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                _, scales_hat_anchor = Demultiplexer(scales_hat)
                _, means_hat_anchor = Demultiplexer(means_hat)
                index_anchor = self.gaussian_conditional.build_indexes(scales_hat_anchor)
                y_q_slice_anchor = self.gaussian_conditional.quantize(y_slice_anchor, "symbols", means_hat_anchor)
                y_hat_slice_anchor = y_q_slice_anchor + means_hat_anchor

                symbols_list.extend(y_q_slice_anchor.reshape(-1).tolist())
                indexes_list.extend(index_anchor.reshape(-1).tolist())

                y_hat_slice = Multiplexer(torch.zeros_like(y_hat_slice_anchor), y_hat_slice_anchor)
                sc_params = self.sc_transform_5(y_hat_slice)
                sc_params[:, :, 0::2, 0::2] = 0
                sc_params[:, :, 1::2, 1::2] = 0

                gaussian_params = self.entropy_parameters_3(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                scales_hat_non_anchor, _ = Demultiplexer(scales_hat)
                means_hat_non_anchor, _ = Demultiplexer(means_hat)
                index_non_anchor = self.gaussian_conditional.build_indexes(scales_hat_non_anchor)
                y_q_slice_non_anchor = self.gaussian_conditional.quantize(y_slice_non_anchor, "symbols", means_hat_non_anchor)
                y_hat_slice_non_anchor = y_q_slice_non_anchor + means_hat_non_anchor

                symbols_list.extend(y_q_slice_non_anchor.reshape(-1).tolist())
                indexes_list.extend(index_non_anchor.reshape(-1).tolist())

                y_hat_slice = Multiplexer(y_hat_slice_non_anchor, y_hat_slice_anchor)
                y_hat_slices.append(y_hat_slice)

            else:
                support_slices = torch.cat([params] + [y_hat_slices[i] for i in range(slice_index)], dim=1)
                cc_params = self.cc_transforms[slice_index](support_slices)

                gaussian_params = self.entropy_parameters_4(
                    torch.cat((params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                index = self.gaussian_conditional.build_indexes(scales_hat)
                y_q_slice = self.gaussian_conditional.quantize(y_slice, "symbols", means_hat)
                y_hat_slice = y_q_slice + means_hat

                symbols_list.extend(y_q_slice.reshape(-1).tolist())
                indexes_list.extend(index.reshape(-1).tolist())

        encoder.encode_with_indexes(symbols_list, indexes_list, cdf, cdf_lengths, offsets)

        y_string = encoder.flush()
        y_strings.append(y_string)

        return {"strings": [y_strings, z_strings], 
                "shape": z.size()[-2:]
                }

    def decompress(self, strings, shape, quality=1, q_task=1, task_idx=0):
        assert isinstance(strings, list) and len(strings) == 2
        assert quality >= 1 and quality <= self.levels, f"quality should within range [1, {self.levels}], but get quality={quality}"
        s = int(quality) - 1
        l = quality % 1
        # l = 0, Interpolated* = s+1; l = 1, Interpolated* = s
        if s == self.levels - 1:
            InterpolatedInverseGain = torch.abs(self.InverseGain[s])
            InterpolatedInverseHyperGain = torch.abs(self.InverseHyperGain[s])
        else:
            InterpolatedInverseGain = torch.abs(self.InverseGain[s]).pow(1-l) * torch.abs(self.InverseGain[s+1]).pow(l)
            InterpolatedInverseHyperGain = torch.abs(self.InverseHyperGain[s]).pow(1-l) * torch.abs(self.InverseHyperGain[s+1]).pow(l)

        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)

        z_hat = z_hat * InterpolatedInverseHyperGain.unsqueeze(0).unsqueeze(2).unsqueeze(3)
        params, _ = self.h_s(z_hat, quality)

        slice_list = []
        N = self.M
        for t in range(1, self.num_iters+1):
            if t == self.num_iters:
                n = 0
            else:
                n = np.ceil(self.gamma(t/(self.num_iters)) * self.M)

            slice_list.append(int(N-n))
            N = n

        y_string = strings[0][0]

        y_hat_slices = []
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        cdf_lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()

        decoder = RansDecoder()
        decoder.set_stream(y_string)

        for slice_index in range(self.num_iters):

            if slice_index == 0:
                cc_params = self.cc_transforms[slice_index](params)

                sc_params_1 = torch.zeros(z_hat.shape[0], slice_list[slice_index]*2, z_hat.shape[2]*4, z_hat.shape[3]*4).to(z_hat.device)
                sc_params = sc_params_1
                gaussian_params = self.entropy_parameters_1(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                scales_hat_0, _, _, _ = Demultiplexerv2(scales_hat)
                means_hat_0, _, _, _ = Demultiplexerv2(means_hat)
                index_0 = self.gaussian_conditional.build_indexes(scales_hat_0)
                rv = decoder.decode_stream(index_0.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
                rv = torch.Tensor(rv).reshape(z_hat.shape[0], -1, z_hat.shape[2]*2, z_hat.shape[3]*2)
                y_hat_slice_0 = self.gaussian_conditional.dequantize(rv, means_hat_0)

                y_hat_slice = Multiplexerv2(y_hat_slice_0, torch.zeros_like(y_hat_slice_0), 
                                            torch.zeros_like(y_hat_slice_0), torch.zeros_like(y_hat_slice_0))
                sc_params_2 = self.sc_transform_1(y_hat_slice)
                sc_params_2[:, :, 0::2, :] = 0
                sc_params_2[:, :, 1::2, 0::2] = 0
                sc_params = sc_params_1 + sc_params_2
                gaussian_params = self.entropy_parameters_1(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                _, scales_hat_1, _, _ = Demultiplexerv2(scales_hat)
                _, means_hat_1, _, _ = Demultiplexerv2(means_hat)
                index_1 = self.gaussian_conditional.build_indexes(scales_hat_1)
                rv = decoder.decode_stream(index_1.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
                rv = torch.Tensor(rv).reshape(z_hat.shape[0], -1, z_hat.shape[2]*2, z_hat.shape[3]*2)
                y_hat_slice_1 = self.gaussian_conditional.dequantize(rv, means_hat_1)

                y_hat_slice = Multiplexerv2(y_hat_slice_0, y_hat_slice_1, 
                                            torch.zeros_like(y_hat_slice_0), torch.zeros_like(y_hat_slice_0))
                sc_params_3 = self.sc_transform_2(y_hat_slice)
                sc_params_3[:, :, 0::2, 0::2] = 0
                sc_params_3[:, :, 1::2, :] = 0
                sc_params = sc_params_1 + sc_params_2 + sc_params_3
                gaussian_params = self.entropy_parameters_1(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                _, _, scales_hat_2, _ = Demultiplexerv2(scales_hat)
                _, _, means_hat_2, _ = Demultiplexerv2(means_hat)
                index_2 = self.gaussian_conditional.build_indexes(scales_hat_2)
                rv = decoder.decode_stream(index_2.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
                rv = torch.Tensor(rv).reshape(z_hat.shape[0], -1, z_hat.shape[2]*2, z_hat.shape[3]*2)
                y_hat_slice_2 = self.gaussian_conditional.dequantize(rv, means_hat_2)

                y_hat_slice = Multiplexerv2(y_hat_slice_0, y_hat_slice_1, 
                                            y_hat_slice_2, torch.zeros_like(y_hat_slice_0))
                sc_params_4 = self.sc_transform_3(y_hat_slice)
                sc_params_4[:, :, 0::2, :] = 0
                sc_params_4[:, :, 1::2, 1::2] = 0
                sc_params = sc_params_1 + sc_params_2 + sc_params_3 + sc_params_4
                gaussian_params = self.entropy_parameters_1(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                _, _, _, scales_hat_3 = Demultiplexerv2(scales_hat)
                _, _, _, means_hat_3 = Demultiplexerv2(means_hat)
                index_3 = self.gaussian_conditional.build_indexes(scales_hat_3)
                rv = decoder.decode_stream(index_3.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
                rv = torch.Tensor(rv).reshape(z_hat.shape[0], -1, z_hat.shape[2]*2, z_hat.shape[3]*2)
                y_hat_slice_3 = self.gaussian_conditional.dequantize(rv, means_hat_3)

                y_hat_slice = Multiplexerv2(y_hat_slice_0, y_hat_slice_1, y_hat_slice_2, y_hat_slice_3)
                y_hat_slices.append(y_hat_slice)

            elif slice_index == 1:
                support_slices = torch.cat([params] + [y_hat_slices[i] for i in range(slice_index)], dim=1)
                cc_params = self.cc_transforms[slice_index](support_slices)

                zero_sc_params = torch.zeros(z_hat.shape[0], slice_list[slice_index]*2, z_hat.shape[2]*4, z_hat.shape[3]*4).to(z_hat.device)
                gaussian_params = self.entropy_parameters_2(
                    torch.cat((params, zero_sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                scales_hat_anchor, _ = Demultiplexer(scales_hat)
                means_hat_anchor, _ = Demultiplexer(means_hat)
                index_anchor = self.gaussian_conditional.build_indexes(scales_hat_anchor)
                rv = decoder.decode_stream(index_anchor.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
                rv = torch.Tensor(rv).reshape(z_hat.shape[0], -1, z_hat.shape[2]*2, z_hat.shape[3]*2)
                y_hat_slice_anchor = self.gaussian_conditional.dequantize(rv, means_hat_anchor)

                y_hat_slice = Multiplexer(y_hat_slice_anchor, torch.zeros_like(y_hat_slice_anchor))
                sc_params = self.sc_transform_4(y_hat_slice)
                sc_params[:, :, 0::2, 1::2] = 0
                sc_params[:, :, 1::2, 0::2] = 0
                
                gaussian_params = self.entropy_parameters_2(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                
                _, scales_hat_non_anchor = Demultiplexer(scales_hat)
                _, means_hat_non_anchor = Demultiplexer(means_hat)
                index_non_anchor = self.gaussian_conditional.build_indexes(scales_hat_non_anchor)
                rv = decoder.decode_stream(index_non_anchor.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
                rv = torch.Tensor(rv).reshape(z_hat.shape[0], -1, z_hat.shape[2]*2, z_hat.shape[3]*2)
                y_hat_slice_non_anchor = self.gaussian_conditional.dequantize(rv, means_hat_non_anchor)
                
                y_hat_slice = Multiplexer(y_hat_slice_anchor, y_hat_slice_non_anchor)
                y_hat_slices.append(y_hat_slice)

            elif slice_index == 2:
                support_slices = torch.cat([params] + [y_hat_slices[i] for i in range(slice_index)], dim=1)
                cc_params = self.cc_transforms[slice_index](support_slices)

                zero_sc_params = torch.zeros(z_hat.shape[0], slice_list[slice_index]*2, z_hat.shape[2]*4, z_hat.shape[3]*4).to(z_hat.device)
                gaussian_params = self.entropy_parameters_3(
                    torch.cat((params, zero_sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)

                _, scales_hat_anchor = Demultiplexer(scales_hat)
                _, means_hat_anchor = Demultiplexer(means_hat)
                index_anchor = self.gaussian_conditional.build_indexes(scales_hat_anchor)
                rv = decoder.decode_stream(index_anchor.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
                rv = torch.Tensor(rv).reshape(z_hat.shape[0], -1, z_hat.shape[2]*2, z_hat.shape[3]*2)
                y_hat_slice_anchor = self.gaussian_conditional.dequantize(rv, means_hat_anchor)

                y_hat_slice = Multiplexer(torch.zeros_like(y_hat_slice_anchor), y_hat_slice_anchor)
                sc_params = self.sc_transform_5(y_hat_slice)
                sc_params[:, :, 0::2, 0::2] = 0
                sc_params[:, :, 1::2, 1::2] = 0
                
                gaussian_params = self.entropy_parameters_3(
                    torch.cat((params, sc_params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                
                scales_hat_non_anchor, _ = Demultiplexer(scales_hat)
                means_hat_non_anchor, _ = Demultiplexer(means_hat)
                index_non_anchor = self.gaussian_conditional.build_indexes(scales_hat_non_anchor)
                rv = decoder.decode_stream(index_non_anchor.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
                rv = torch.Tensor(rv).reshape(z_hat.shape[0], -1, z_hat.shape[2]*2, z_hat.shape[3]*2)
                y_hat_slice_non_anchor = self.gaussian_conditional.dequantize(rv, means_hat_non_anchor)

                y_hat_slice = Multiplexer(y_hat_slice_non_anchor, y_hat_slice_anchor)
                y_hat_slices.append(y_hat_slice)

            else:
                support_slices = torch.cat([params] + [y_hat_slices[i] for i in range(slice_index)], dim=1)
                cc_params = self.cc_transforms[slice_index](support_slices)

                gaussian_params = self.entropy_parameters_4(
                    torch.cat((params, cc_params), dim=1)
                )
                scales_hat, means_hat = gaussian_params.chunk(2, 1)
                
                index = self.gaussian_conditional.build_indexes(scales_hat)
                rv = decoder.decode_stream(index.reshape(-1).tolist(), cdf, cdf_lengths, offsets)
                rv = torch.Tensor(rv).reshape(z_hat.shape[0], -1, z_hat.shape[2]*4, z_hat.shape[3]*4)
                y_hat_slice = self.gaussian_conditional.dequantize(rv, means_hat)
                
                y_hat_slices.append(y_hat_slice)
        
        y_hat = torch.cat(y_hat_slices, dim=1)
        y_hat = y_hat * InterpolatedInverseGain.unsqueeze(0).unsqueeze(2).unsqueeze(3)
        x_hat, _ = self.g_s(y_hat, quality, q_task, task_idx)
        x_hat = x_hat.clamp_(0, 1)

        return {"x_hat": x_hat}
