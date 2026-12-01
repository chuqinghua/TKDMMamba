import math
import torch
import torch.nn as nn
from einops import rearrange
from timm.layers import DropPath, trunc_normal_

try:
    from .ss2d import SS2D
    from .csms6s import (
        CrossScan_1, CrossScan_2, CrossScan_3, CrossScan_4,
        CrossMerge_1, CrossMerge_2, CrossMerge_3, CrossMerge_4,
        CrossScan_DiagIn, CrossScan_DiagOut,
        CrossMerge_DiagIn, CrossMerge_DiagOut
    )
except:
    from ss2d import SS2D
    from csms6s import (
        CrossScan_1, CrossScan_2, CrossScan_3, CrossScan_4,
        CrossMerge_1, CrossMerge_2, CrossMerge_3, CrossMerge_4,
        CrossScan_DiagIn, CrossScan_DiagOut,
        CrossMerge_DiagIn, CrossMerge_DiagOut
    )


def infer_hw_from_n(n: int):
    """
    从 N=H*W 推断 H, W。
    默认优先当作正方形处理。
    """
    h = int(math.sqrt(n))
    if h * h == n:
        return h, h
    raise ValueError(
        f"Cannot infer H and W from N={n}. "
        f"Please pass hw_shape=(H, W) when constructing GMU6amba."
    )


class FFN(nn.Module):
    """
    Token-style FFN
    input:  [B, N, C]
    output: [B, N, C]
    """
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class TokenLayerNorm(nn.Module):
    """
    用于 [B, N, C]
    """
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        return self.norm(x)


class PVT2FFN(nn.Module):
    """
    保留 Conv2d 版 FFN 的思想，但对外接口改成:
    input:  [B, N, C]
    output: [B, N, C]

    内部:
    [B, N, C] -> [B, C, H, W] -> Conv2d -> [B, N, C]
    """
    def __init__(self, in_features, hidden_features, hw_shape=None):
        super().__init__()
        self.hw_shape = hw_shape

        self.fc1 = nn.Conv2d(in_features, hidden_features, kernel_size=1)
        self.dwconv = nn.Conv2d(
            hidden_features,
            hidden_features,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
            groups=hidden_features
        )
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_features, in_features, kernel_size=1)
        self.apply(self._init_weights)

    def _get_hw(self, n):
        if self.hw_shape is not None:
            h, w = self.hw_shape
            if h * w != n:
                raise ValueError(f"hw_shape={self.hw_shape} does not match N={n}")
            return h, w
        return infer_hw_from_n(n)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        # x: [B, N, C]
        B, N, C = x.shape
        H, W = self._get_hw(N)

        x = x.transpose(1, 2).contiguous().view(B, C, H, W)   # [B, C, H, W]
        x = self.fc1(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.fc2(x)
        x = x.flatten(2).transpose(1, 2).contiguous()         # [B, N, C]
        return x


class G6MambaLayer(nn.Module):
    """
    对外接口改成:
    input:  [B, N, C]
    output: [B, N, output_dim]

    内部仍使用 SS2D，所以会临时还原成 [B, H, W, C]
    """
    def __init__(
        self,
        input_dim,
        output_dim,
        d_state=16,
        d_conv=1,
        expand=2,
        reduction=16,
        hw_shape=None
    ):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hw_shape = hw_shape

        base = input_dim // 6
        rem = input_dim % 6
        self.group_dims = [base + (1 if i < rem else 0) for i in range(6)]

        num_channels_reduced = max(1, input_dim // reduction)
        self.fc1 = nn.Linear(input_dim, num_channels_reduced, bias=True)
        self.fc2 = nn.Linear(num_channels_reduced, input_dim, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        self.norm = nn.LayerNorm(input_dim)

        self.mamba_g1 = SS2D(
            d_model=self.group_dims[0],
            d_state=d_state,
            ssm_ratio=expand,
            d_conv=3
        )
        self.mamba_g2 = SS2D(
            d_model=self.group_dims[1],
            d_state=d_state,
            ssm_ratio=expand,
            d_conv=3
        )
        self.mamba_g3 = SS2D(
            d_model=self.group_dims[2],
            d_state=d_state,
            ssm_ratio=expand,
            d_conv=3
        )
        self.mamba_g4 = SS2D(
            d_model=self.group_dims[3],
            d_state=d_state,
            ssm_ratio=expand,
            d_conv=3
        )
        self.mamba_g5 = SS2D(
            d_model=self.group_dims[4],
            d_state=d_state,
            ssm_ratio=expand,
            d_conv=3
        )
        self.mamba_g6 = SS2D(
            d_model=self.group_dims[5],
            d_state=d_state,
            ssm_ratio=expand,
            d_conv=3
        )

        self.proj = nn.Linear(input_dim, output_dim)
        self.skip_scale = nn.Parameter(torch.ones(1))

    def _get_hw(self, n):
        if self.hw_shape is not None:
            h, w = self.hw_shape
            if h * w != n:
                raise ValueError(f"hw_shape={self.hw_shape} does not match N={n}")
            return h, w
        return infer_hw_from_n(n)

    # def forward(self, x):
    #     # x: [B, N, C]
    #     x_dtype = x.dtype
    #     B, N, C = x.shape
    #     H, W = self._get_hw(N)

    #     assert C == self.input_dim, f"Expected input dim {self.input_dim}, but got {C}"

    #     # [B, N, C]
    #     x_seq = self.norm(x)

    #     # channel gate
    #     z = x_seq.mean(dim=1)                          # [B, C]
    #     fc_out_1 = self.relu(self.fc1(z))             # [B, C//reduction]
    #     fc_out_2 = self.sigmoid(self.fc2(fc_out_1))   # [B, C]

    #     # [B, N, C] -> [B, H, W, C]
    #     x_spatial = rearrange(x_seq, 'b (h w) c -> b h w c', h=H, w=W)

    #     if x_spatial.dtype == torch.float16:
    #         x_spatial = x_spatial.float()

    #     # split 6 groups on channel dim
    #     xs = torch.split(x_spatial, self.group_dims, dim=-1)
    #     x1, x2, x3, x4, x5, x6 = xs

    #     x_mamba1 = self.mamba_g1(x1, CrossScan=CrossScan_1, CrossMerge=CrossMerge_1).to(x_dtype)
    #     x_mamba2 = self.mamba_g2(x2, CrossScan=CrossScan_2, CrossMerge=CrossMerge_2).to(x_dtype)
    #     x_mamba3 = self.mamba_g3(x3, CrossScan=CrossScan_3, CrossMerge=CrossMerge_3).to(x_dtype)
    #     x_mamba4 = self.mamba_g4(x4, CrossScan=CrossScan_4, CrossMerge=CrossMerge_4).to(x_dtype)
    #     x_mamba5 = self.mamba_g5(x5, CrossScan=CrossScan_DiagIn, CrossMerge=CrossMerge_DiagIn).to(x_dtype)
    #     x_mamba6 = self.mamba_g6(x6, CrossScan=CrossScan_DiagOut, CrossMerge=CrossMerge_DiagOut).to(x_dtype)

    #     # [B, H, W, C]
    #     x_mamba = torch.cat(
    #         [x_mamba1, x_mamba2, x_mamba3, x_mamba4, x_mamba5, x_mamba6],
    #         dim=-1
    #     )

    #     # residual modulation
    #     x_mamba = x_mamba * self.skip_scale * x_spatial.to(x_dtype)

    #     # [B, H, W, C] -> [B, N, C]
    #     x_mamba = rearrange(x_mamba, 'b h w c -> b (h w) c')

    #     # channel gate
    #     x_mamba = x_mamba * fc_out_2.unsqueeze(1)
    #     x_mamba = self.norm(x_mamba)
    #     x_mamba = self.proj(x_mamba)                  # [B, N, output_dim]

    #     return x_mamba

    def forward(self, x, hw_shape=None):
        # x: [B, N, C]
        x_dtype = x.dtype
        B, N, C = x.shape

        if hw_shape is None:
            H, W = self._get_hw(N)
        else:
            H, W = hw_shape
            assert H * W == N, f"hw_shape={hw_shape} 与 N={N} 不匹配"

        assert C == self.input_dim, f"Expected input dim {self.input_dim}, but got {C}"

        # [B, N, C]
        x_seq = self.norm(x)

        # channel gate
        z = x_seq.mean(dim=1)                          # [B, C]
        fc_out_1 = self.relu(self.fc1(z))             # [B, C//reduction]
        fc_out_2 = self.sigmoid(self.fc2(fc_out_1))   # [B, C]

        # [B, N, C] -> [B, H, W, C]
        x_spatial = rearrange(x_seq, 'b (h w) c -> b h w c', h=H, w=W)

        if x_spatial.dtype == torch.float16:
            x_spatial = x_spatial.float()

        # split 6 groups on channel dim
        xs = torch.split(x_spatial, self.group_dims, dim=-1)
        x1, x2, x3, x4, x5, x6 = xs

        x_mamba1 = self.mamba_g1(x1, CrossScan=CrossScan_1, CrossMerge=CrossMerge_1).to(x_dtype)
        x_mamba2 = self.mamba_g2(x2, CrossScan=CrossScan_2, CrossMerge=CrossMerge_2).to(x_dtype)
        x_mamba3 = self.mamba_g3(x3, CrossScan=CrossScan_3, CrossMerge=CrossMerge_3).to(x_dtype)
        x_mamba4 = self.mamba_g4(x4, CrossScan=CrossScan_4, CrossMerge=CrossMerge_4).to(x_dtype)
        x_mamba5 = self.mamba_g5(x5, CrossScan=CrossScan_DiagIn, CrossMerge=CrossMerge_DiagIn).to(x_dtype)
        x_mamba6 = self.mamba_g6(x6, CrossScan=CrossScan_DiagOut, CrossMerge=CrossMerge_DiagOut).to(x_dtype)

        # [B, H, W, C]
        x_mamba = torch.cat(
            [x_mamba1, x_mamba2, x_mamba3, x_mamba4, x_mamba5, x_mamba6],
            dim=-1
        )

        # residual modulation
        x_mamba = x_mamba * self.skip_scale * x_spatial.to(x_dtype)

        # [B, H, W, C] -> [B, N, C]
        x_mamba = rearrange(x_mamba, 'b h w c -> b (h w) c')

        # channel gate
        x_mamba = x_mamba * fc_out_2.unsqueeze(1)
        x_mamba = self.norm(x_mamba)
        x_mamba = self.proj(x_mamba)                  # [B, N, output_dim]

        return x_mamba