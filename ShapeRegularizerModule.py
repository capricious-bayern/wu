import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ========== 轻量化深度可分离卷积 ==========
class SepConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False)
        self.pw = nn.Conv2d(dim, dim, 1, 1, 0, bias=False)
        self.act = nn.GELU()
    
    def forward(self, x):
        return self.act(self.pw(self.dw(x)))

class ResidualBlockLite(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = SepConv(dim)
        self.conv2 = SepConv(dim)
        self.act = nn.GELU()
    
    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + x)

# ========== HLFD (高低频分解块) ==========
class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, 1, 1)
        self.conv2 = nn.Conv2d(dim, dim, 3, 1, 1)
        self.gelu = nn.GELU()
    
    def forward(self, x):
        residual = x
        out = self.gelu(self.conv1(x))
        out = self.conv2(out)
        return self.gelu(out + residual)

class HLFD(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.down = nn.AvgPool2d(kernel_size=2)
        self.low_res = SepConv(dim)
        self.high_res = SepConv(dim)
        
        # 增强处理模块（轻量化）
        self.low_enhance = ResidualBlockLite(dim)
        self.high_enhance = ResidualBlockLite(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        if h < 2 or w < 2:
            # 太小，跳过下采样，直接返回原输入
            return x
        
        # 低频：下采样再恢复
        low = self.down(x)
        low_up = F.interpolate(self.low_res(low), size=x.size()[-2:], mode='bilinear', align_corners=False)
        low_enhanced = self.low_enhance(low_up)

        # 高频：残差差分（用重建后的low_up，使高低频更正交）
        high = x - low_up
        high_feat = self.high_res(high)
        high_enhanced = self.high_enhance(high_feat)

        # 融合
        return low_enhanced + high_enhanced


# ========== MultiScale Spatial Attention ==========
class MultiScaleConvSpatialAttention(nn.Module):
    def __init__(self, in_channels, tau=1.4):
        super().__init__()
        self.conv3 = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1, bias=False)
        self.conv5 = nn.Conv2d(in_channels, 1, kernel_size=5, padding=2, bias=False)
        self.conv7 = nn.Conv2d(in_channels, 1, kernel_size=7, padding=3, bias=False)
        self.tau = tau

    def forward(self, x):
        att3 = self.conv3(x)
        att5 = self.conv5(x)
        att7 = self.conv7(x)
        S = att3 + att5 + att7  # logits
        # softmax归一化，保证权重和为1
        A = torch.softmax(S.view(S.size(0), -1) / self.tau, dim=-1).view_as(S)
        return A


# ========== SBA (边界感知) ==========
class SBA(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.boundary_conv = nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)

    def forward(self, x):
        # 生成边界权重图
        b = torch.sigmoid(self.boundary_conv(x))
        return b


# ========== SRM  ==========
class ShapeRegularizerModule(nn.Module):
    def __init__(self, in_channels=768, beta=0.4, tau=1.4, reduction=4, lambda_b=0.15):
        super().__init__()
        self.hlfd = HLFD(in_channels)

        # 通道门控
        hidden_dim = in_channels // reduction
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, in_channels),
            nn.Sigmoid()
        )

        # 多尺度空间注意 + SBA
        self.spatial = MultiScaleConvSpatialAttention(in_channels, tau)
        self.sba = SBA(in_channels)

        self.norm = nn.LayerNorm(in_channels)
        self.beta = beta
        self.lambda_b = lambda_b

    def forward(self, x):
        # Step 1: HLFD 
        F_lp = self.hlfd(x)

        # Step 2: 通道门控 (残差缩放)
        g = self.mlp(F_lp.mean([2, 3]))  # GAP -> (B, C)
        scale = 0.5 + 0.5 * g
        F_tilde = x * scale.unsqueeze(-1).unsqueeze(-1) + self.beta * F_lp

        # Step 3: MultiScale 空间注意 
        A_sa = self.spatial(F_tilde)  # (B,1,H,W)

        # Step 4: SBA 边界感知 
        Bmask = self.sba(F_lp)  # (B,1,H,W)
        A_final = A_sa * (1 + self.lambda_b * Bmask)
        # 对HW维度归一化，保持数值稳定性
        A_final = A_final / (A_final.sum(dim=(2, 3), keepdim=True) + 1e-6)

        # Step 5: 加权输出
        Y = F_tilde * A_final

        # Step 6: LN + GAP
        Y = self.norm(Y.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        feat = Y.mean([2, 3])            # (B,C)
        return feat, A_final.detach()    # 第二个返回注意力图，detach 避免梯度占显存