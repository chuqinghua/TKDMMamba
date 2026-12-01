from __future__ import annotations
import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat, einsum
from thop import profile
from einops.layers.torch import Reduce
from utils.multiscan import snake_flatten, snake_unflatten
from ptflops import get_model_complexity_info
WITH_SELECTIVESCAN_OFLEX = True
WITH_SELECTIVESCAN_CORE = False
WITH_SELECTIVESCAN_MAMBA = False
try:
    import selective_scan_cuda_oflex
except ImportError:
    WITH_SELECTIVESCAN_OFLEX = False
    warnings.warn("Can not import selective_scan_cuda_oflex. This affects speed.")
    print("Can not import selective_scan_cuda_oflex. This affects speed.", flush=True)

class SelectiveScanCuda(torch.autograd.Function):
    @staticmethod
    @torch.cuda.amp.custom_fwd
    def forward(ctx, u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=False, oflex=True, backend=None):
        ctx.delta_softplus = delta_softplus
        ctx.backend = backend
        a = u.stride(-1)
        b = u.size(-1)
        out, x, *rest = selective_scan_cuda_oflex.fwd(u, delta, A, B, C, D, delta_bias, delta_softplus, 1, oflex)
        ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
        return out

    @staticmethod
    @torch.cuda.amp.custom_bwd
    def backward(ctx, dout, *args):
        u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
        backend = ctx.backend
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        if backend == "oflex":
            du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda_oflex.bwd(
                u, delta, A, B, C, D, delta_bias, dout, x, ctx.delta_softplus, 1
            )
        return du, ddelta, dA, dB, dC, dD, ddelta_bias, None, None, None

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'


class ReshapePermute(nn.Module):
    def __init__(self, new_shape, permute_dims):
        super(ReshapePermute, self).__init__()
        self.new_shape = new_shape
        self.permute_dims = permute_dims

    def forward(self, x):
        if self.new_shape is not None:
            x = x.reshape(self.new_shape)
        if self.permute_dims is not None:
            x = x.permute(self.permute_dims)
        return x


class ChannelCalibration(nn.Module):
    def __init__(self, in_channels, out_channels=64, group_nums=8):
        super(ChannelCalibration, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.group_nums = group_nums

        self.channel_addition = 0

        if self.in_channels % self.group_nums == 0:
            self.channel_addition = 0
        else:
            # 需要新增通道
            if 2 * (self.in_channels % self.group_nums) >= self.group_nums:
                self.channel_addition = self.group_nums - self.in_channels % self.group_nums
            # 需要删除通道
            else:
                self.channel_addition = - (self.group_nums - self.in_channels % self.group_nums)
        self.channel_conv = nn.Conv2d(self.in_channels + self.channel_addition, self.out_channels, kernel_size=1,
                                      groups=self.group_nums)

    def forward(self, x):
        # 新增通道，镜像Padding
        if self.channel_addition > 0:
            # 增加前面通道
            new_channels_front = x[:, :self.channel_addition // 2, :, :].flip(dims=[1]).to(device)
            # 增加后面通道
            new_channels_back = x[:, -(self.channel_addition - self.channel_addition // 2):, :, :].flip(dims=[1]).to(
                device)
            x = torch.cat([new_channels_front, x, new_channels_back], dim=1).to(device)
        elif self.channel_addition < 0:
            x = x[:, self.channel_addition:(self.channel_addition - self.channel_addition // 2), :, :].to(device)

        return self.channel_conv(x)


class OC_SSM(nn.Module):
    def __init__(self, channel, patch_size=9, center_size=5, cssc_channel=64):
        super().__init__()

        self.patch_size = patch_size
        # center_size一般是奇数
        self.center_size = center_size
        self.channel = channel
        self.window_size = patch_size // 2 + 1

        # 由卷积尺寸变化公式o = [i+2p-k/s]向下取整 + 1
        self.padding_size = (self.patch_size - self.center_size + 2) // 2
        self.channel = channel

        self.center_attn = nn.Conv2d(self.channel, self.center_size * self.center_size, 1)

        self.ssm = nn.Sequential(
            SSM(channel),
            ReshapePermute((-1, self.center_size, self.center_size, self.channel), (0, 3, 1, 2)),
        )

        self.avgpool = nn.AdaptiveAvgPool2d(self.center_size)

        self.avgpool_ss = nn.AdaptiveAvgPool2d(1)

        self.spectralToPatch = nn.Sequential(
            nn.Conv2d(cssc_channel, self.channel, 1, groups=self.channel),
            nn.BatchNorm2d(self.channel),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.channel, self.channel, 1, 1, padding=self.center_size // 2, groups=self.channel),
        )

        self.speTocssc = nn.Sequential(
            nn.Conv2d(self.channel, cssc_channel,  1, groups=self.channel),
            nn.BatchNorm2d(cssc_channel),
            nn.ReLU(inplace=True),
        )

        self.dwconv = nn.Sequential(
            nn.Conv2d(channel, self.channel, 2, 1, 0, groups=self.channel),
            nn.BatchNorm2d(self.channel),
            nn.ReLU(inplace=True),
        )

        self.upconv = nn.Sequential(
            nn.Conv2d(channel, channel, 3, 1, self.padding_size, groups=channel),
            nn.BatchNorm2d(self.channel),
            nn.ReLU(inplace=True),
        )

        self.lamuda = nn.Parameter(torch.tensor(0.5, dtype=float), requires_grad=True)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, x_ss):
        [B, C, H, W] = x.shape

        # center vector
        # 获取center vector
        center_vector = x[:, :, H // 2, W // 2].unsqueeze(-1).unsqueeze(-1).to(device)
        cv_reduction = self.center_attn(center_vector)
        cv_reduction = cv_reduction.view(-1, 1, self.center_size, self.center_size)

        # 处理center patch
        center_x = self.avgpool(x)
        # 将center vector对其赋值
        center_x = self.relu(center_x * cv_reduction).reshape(-1, self.center_size * self.center_size, C)

        # overlapped patch
        # 处理overlapped patch
        overlapped_x = self.overlapped_flatten_and_cat(x)

        # spectral patch
        # 从x_ss获取center vector 和 avg vector
        spectral_cv = x_ss[:, :, H // 2, W // 2].unsqueeze(-1).unsqueeze(-1).to(device)
        spectral_avg = self.avgpool_ss(x_ss)
        s_cv = spectral_cv + spectral_avg
        s_cv = self.spectralToPatch(s_cv).reshape(-1, self.center_size * self.center_size, C)

        # 拼接center patch
        new_x = torch.cat([overlapped_x, center_x, s_cv], dim=0)
        # new_x = torch.cat([overlapped_x, center_x], dim=0)
        # new_x = torch.cat([overlapped_x, s_cv], dim=0)
        # new_x = torch.cat([center_x, s_cv], dim=0)

        new_x = self.ssm(new_x)

        # 拆分 o_patch , c_patch 和 s_patch
        x_o = new_x[:4 * B, :, :, :]
        x_c = new_x[4 * B: 5 * B, :, :, :]
        x_s = new_x[5 * B:, :, self.center_size // 2, self.center_size // 2].unsqueeze(-1).unsqueeze(-1)
        x_s = self.speTocssc(x_s)

        # x_o = new_x[:4 * B, :, :, :]
        # x_s = new_x[4 * B:, :, self.center_size // 2, self.center_size // 2].unsqueeze(-1).unsqueeze(-1)
        # x_s = self.speTocssc(x_s)

        # o_patch 进行还原 在空间维度拼接
        x_o = self.unflatten_and_split(x_o, B, C)
        # 空间下采样 还原
        x_o = self.dwconv(x_o)

        # c_patch直接空间上采样 还原
        x_c = self.upconv(x_c)
        # return x_o, x_s
        return x_o * self.lamuda + x_c * (1 - self.lamuda), x_s
        # return x_o * self.lamuda + x_c * (1 - self.lamuda)

    def overlapped_flatten_and_cat(self, x):
        x_1 = x[:, :, :self.window_size, :self.window_size]
        x_1 = snake_flatten(x_1)
        x = torch.rot90(x, k=1, dims=(2, 3))

        x_2 = x[:, :, :self.window_size, :self.window_size]
        x_2 = snake_flatten(x_2)
        x = torch.rot90(x, k=1, dims=(2, 3))

        x_3 = x[:, :, :self.window_size, :self.window_size]
        x_3 = snake_flatten(x_3)
        x = torch.rot90(x, k=1, dims=(2, 3))

        x_4 = x[:, :, :self.window_size, :self.window_size]
        x_4 = snake_flatten(x_4)

        new_x = torch.cat([x_1, x_2, x_3, x_4], dim=0)

        return new_x

    def unflatten_and_split(self, new_x, B, C):
        new_x = torch.reshape(new_x, (-1, C, self.window_size, self.window_size))

        outx_1, outx_2, outx_3, outx_4 = torch.split(new_x, B, dim=0)

        outx = torch.zeros(B, C, self.window_size * 2, self.window_size * 2).to(device)

        outx_1 = snake_unflatten(outx_1, (B, C, self.window_size, self.window_size))
        outx[:, :, :self.window_size, :self.window_size] = outx_1
        outx = torch.rot90(outx, k=1, dims=(2, 3))

        outx_2 = snake_unflatten(outx_2, (B, C, self.window_size, self.window_size))
        outx[:, :, :self.window_size, :self.window_size] = outx_2
        outx = torch.rot90(outx, k=1, dims=(2, 3))

        outx_3 = snake_unflatten(outx_3, (B, C, self.window_size, self.window_size))
        outx[:, :, :self.window_size, :self.window_size] = outx_3
        outx = torch.rot90(outx, k=1, dims=(2, 3))

        outx_4 = snake_unflatten(outx_4, (B, C, self.window_size, self.window_size))
        outx[..., :self.window_size, :self.window_size] = outx_4
        outx = torch.rot90(outx, k=1, dims=(2, 3))

        return outx


class SSM(nn.Module):
    def __init__(self, d_model=32, d_state: int = 4, expand: int = 1):
        super().__init__()
        """Runs the SSM
                Args:
                    x: shape (b, l, d_in)    (See Glossary at top for definitions of b, l, d_in, n...)

                Returns:
                    output: shape (b, l, d_in)

                Official Implementation:
                    mamba_inner_ref(), https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py#L311
                """

        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        self.dt_rank = math.ceil(d_model / 16) * expand
        self.d_inner = int(d_model)

        A = repeat(torch.arange(1, d_state + 1), 'n -> d n', d=self.d_inner)
        self.A_log = nn.Parameter(torch.log(A))

        # x_proj takes in `x` and outputs the input-specific Δ, B, C
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)

        # dt_proj projects Δ from dt_rank to d_in
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

    def forward(self, x):
        (d_in, n) = self.A_log.shape
        A = -torch.exp(self.A_log.float())  # shape (d_in, n)

        x_dbl = self.x_proj(x)  # (b, l, dt_rank + 2*n)
        (delta, B, C) = x_dbl.split(split_size=[self.dt_rank, n, n],
                                    dim=-1)  # delta: (b, l, dt_rank). B, C: (b, l, n)

        delta = self.dt_proj(delta) # (b, l, d_in)
        x = x.permute(0,2,1).contiguous()
        delta = delta.permute(0,2,1).contiguous()
        B = B.permute(0,2,1).unsqueeze(dim=1).contiguous()
        C = C.permute(0, 2, 1).unsqueeze(dim=1).contiguous()
        y = self.selective_scan_fn(x,delta, A, B, C)  # This is similar to run_SSM(A, B, C, u)

        return y

    def selective_scan_fn(
            self,
            u: torch.Tensor, # (B, K * C, L)
            delta: torch.Tensor,  # (B, K * C, L)
            A: torch.Tensor,  # (K * C, N)
            B: torch.Tensor,  # (B, K, N, L)
            C: torch.Tensor,  # (B, K, N, L)
            D: torch.Tensor = None,  # (K * C)
            delta_bias: torch.Tensor = None,  # (K * C)
            delta_softplus=True,
            oflex=True,
            backend='oflex',
    ):
        fn = SelectiveScanCuda.apply
        return fn(u, delta, A, B, C, D, delta_bias, delta_softplus, oflex, backend)


    def selective_scan(self, u, delta, A, B, C, D):
        """Does selective scan algorithm. See:
            - Section 2 State Space Models in the Mamba paper [1]
            - Algorithm 2 in Section 3.2 in the Mamba paper [1]
            - run_SSM(A, B, C, u) in The Annotated S4 [2]

        This is the classic discrete state space formula:
            x(t + 1) = Ax(t) + Bu(t)
            y(t)     = Cx(t) + Du(t)
        except B and C (and the step size delta, which is used for discretization) are dependent on the input x(t).

        Args:
            u: shape (b, l, d_in)    (See Glossary at top for definitions of b, l, d_in, n...)
            delta: shape (b, l, d_in)
            A: shape (d_in, n)
            B: shape (b, l, n)
            C: shape (b, l, n)
            D: shape (d_in,)

        Returns:
            output: shape (b, l, d_in)

        Official Implementation:
            selective_scan_ref(), https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/selective_scan_interface.py#L86
            Note: I refactored some parts out of `selective_scan_ref` out, so the functionality doesn't match exactly.

        """
        (b, l, d_in) = u.shape
        n = A.shape[1]

        # Discretize continuous parameters (A, B)
        # - A is discretized using zero-order hold (ZOH) discretization (see Section 2 Equation 4 in the Mamba paper [1])
        # - B is discretized using a simplified Euler discretization instead of ZOH. From a discussion with authors:
        #   "A is the more important term and the performance doesn't change much with the simplification on B"
        deltaA = torch.exp(einsum(delta, A, 'b l d_in, d_in n -> b l d_in n'))
        deltaB_u = einsum(delta, B, u, 'b l d_in, b l n, b l d_in -> b l d_in n')

        # Perform selective scan (see scan_SSM() in The Annotated S4 [2])
        # Note that the below is sequential, while the official implementation does a much faster parallel scan that
        # is additionally hardware-aware (like FlashAttention).
        x = torch.zeros((b, d_in, n), device=deltaA.device)
        ys = []
        for i in range(l):
            x = deltaA[:, i] * x + deltaB_u[:, i]
            y = einsum(x, C[:, i, :], 'b d_in n, b n -> b d_in')
            ys.append(y)
        y = torch.stack(ys, dim=1)  # shape (b, l, d_in)

        y = y + u * D

        return y


class SSC(nn.Module):
    def __init__(self, channel, patch_size=9):
        super().__init__()
        self.patch_size = patch_size
        self.channel = channel

        # p p c --> p p (p+2)^2-1
        self.convg4 = nn.Sequential(
            nn.Conv2d(channel, (self.patch_size + 2) ** 2 - 1, 1, groups=8),
            nn.BatchNorm2d((self.patch_size + 2) ** 2 - 1),
            nn.ReLU(inplace=True),
        )

        # p p c --> p p 1
        self.conv1 = nn.Conv2d(channel, 1, 1)

        # p+2 p+2 p^2-1 --> p p p^2-1
        self.convgmid = nn.Sequential(
            nn.Conv2d(self.patch_size * self.patch_size - 1, self.patch_size * self.patch_size - 1, 3,
                      groups=self.patch_size * self.patch_size - 1,dilation=3, padding=2),
            nn.BatchNorm2d(self.patch_size * self.patch_size - 1),
            nn.ReLU(inplace=True)
        )

        self.convgout = nn.Sequential(
            nn.Conv2d(self.patch_size ** 2 - 1, channel, 1, groups=8),
            nn.BatchNorm2d(channel),
            nn.ReLU(inplace=True)
        )

        self.cssa = CSSA(patch_size=self.patch_size)

    def forward(self, x):
        # x_dsc = self.convdsc(x)
        x_g4 = self.convg4(x)
        spatial_patch = self.conv1(x)

        x = torch.cat((x_g4, spatial_patch), dim=1)

        b, c, h, w = x.shape

        x = x.view(b, c, h * w)

        center_vector = x[:, :, h * w // 2].unsqueeze(-1)

        x_1 = x[:, :, :h * w // 2]
        x_2 = x[:, :, h * w // 2 + 1:]

        new_x = torch.cat((x_1, x_2), dim=2)

        b, c, n = new_x.shape

        cv, sp = self.cssa(center_vector, spatial_patch)
        # cv = center_vector
        # sp = spatial_patch
        cv = cv.reshape(b, n, 1)
        new_x = new_x.reshape(b, n, self.patch_size + 2, self.patch_size + 2)

        new_x = self.convgmid(new_x)
        new_x = new_x.reshape(b, n, self.patch_size * self.patch_size)
        new_x = new_x[:, :, :self.patch_size * self.patch_size - 1].permute(0, 2, 1)

        b, c, n = new_x.shape

        x_new = torch.zeros(b, c, n + 1, requires_grad=True).to(device)
        x_new[:, :, :n // 2] = new_x[:, :, :n // 2]
        x_new[:, :, n // 2] = cv[:, :, 0]
        x_new[:, :, n // 2 + 1:] = new_x[:, :, n // 2:]
        x_new = x_new.reshape(b, c, self.patch_size, self.patch_size)
        x = self.convgout(x_new)

        x = x * sp

        return x


class CSSA(nn.Module):
    def __init__(self, patch_size=9):
        super(CSSA, self).__init__()
        self.patch_size = patch_size
        self.sigmoid = nn.Sigmoid()
        self.conv1d = nn.Conv1d(in_channels=(patch_size + 2) ** 2 - 1, out_channels=patch_size * patch_size - 1,
                                kernel_size=1,
                                groups=8)

    def forward(self, center_vector, spatial_vector):
        sb, sc, sh, sw = spatial_vector.shape
        spatial_vector = spatial_vector.view(sb, sc, sh * sw)

        out1 = torch.sum(torch.matmul(center_vector, spatial_vector), dim=2).unsqueeze(-1)  #(1,121,1)
        out1 = self.sigmoid(out1)
        out1 = out1[:, 1:, :]
        out1 = self.conv1d(out1).unsqueeze(-1)  #(1,121,1,1)

        out2 = torch.sum(torch.matmul(spatial_vector.transpose(-1, -2), center_vector.transpose(-1, -2)),
                         dim=2).unsqueeze(-1).unsqueeze(-1)  #(1,81,1,1)
        out2 = self.sigmoid(out2).view(sb, 1, self.patch_size, self.patch_size)

        return out1, out2


class GC(nn.Module):
    def __init__(self, in_chans=96, mid_chans=48, out_chans=32):
        super().__init__()

        self.gc_2 = nn.Conv2d(in_chans, mid_chans, 1, groups=2)
        self.gc_4 = nn.Conv2d(in_chans, mid_chans, 1, groups=4)

        self.gc_8 = nn.Conv2d(mid_chans, out_chans, 1, groups=8)
        self.gc_16 = nn.Conv2d(mid_chans, out_chans, 1, groups=16)

        self.bn_1 = nn.BatchNorm2d(mid_chans)
        self.relu = nn.ReLU()

        self.bn_2 = nn.BatchNorm2d(out_chans)

    def forward(self, x):
        x_1 = self.gc_2(x)
        x_2 = self.gc_4(x)
        y = self.relu(self.bn_1(x_1 + x_2))
        y_1 = self.gc_8(y)
        y_2 = self.gc_16(y)
        x = self.relu(self.bn_2(y_1 + y_2))
        return x


class SliMamba_body(nn.Module):
    def __init__(self, channel, num_classes, channel_cali=64, patch_size=9, pca_channels=32, channel_group=8):
        super().__init__()

        self.patch_size = patch_size
        self.channel = channel
        self.pca_channels = pca_channels

        self.channel_calibration = ChannelCalibration(channel, channel_cali, group_nums=channel_group)

        self.ssc = SSC(channel_cali, patch_size)

        self.sc = nn.Sequential(
            nn.Conv2d(channel_cali, channel_cali, padding=1, kernel_size=3, stride=1),
            nn.BatchNorm2d(channel_cali),
            nn.ReLU(inplace=True),
        )

        self.oc_ssm = OC_SSM(pca_channels, patch_size)

        self.ssm = nn.Sequential(
            SSM(pca_channels),
            ReshapePermute((-1, self.pca_channels, self.patch_size, self.patch_size),None),
        )

        self.gcb = GC(
            in_chans=channel_cali + pca_channels * 2,
            out_chans=pca_channels
        )

        self.mlp_head = nn.Sequential(
            Reduce('b d h w -> b d', 'mean'),
            nn.LayerNorm(pca_channels),
            nn.Linear(pca_channels, num_classes)
        )

        self.bn_relu = nn.Sequential(
            nn.BatchNorm2d(channel),
            nn.ReLU(inplace=True)
        )

        self.ln_1 = nn.Sequential(
            ReshapePermute(None, (0, 2, 3, 1)),
            nn.LayerNorm(pca_channels),
            ReshapePermute(None, (0, 3, 1, 2)),
        )

    def forward(self, x):
        x = x.squeeze(dim=1)
        B, C, H, W = x.shape

        x_pca = x[:, C - self.pca_channels:, :, :]
        x_origin = x[:, :C - self.pca_channels, :, :]

        x_ss = self.channel_calibration(x_origin)

        x_pca = self.ln_1(x_pca)
        x_oc, x_spe = self.oc_ssm(x_pca, x_ss)
        x_ss = x_ss * x_spe
        x_ss = self.ssc(x_ss)

        x = torch.cat((x_ss, x_oc, x_pca), dim=1)

        x = self.gcb(x)

        return self.mlp_head(x)


def SliMamba(dataset_name):
    net = None
    if dataset_name == 'hus':
        net = SliMamba_body(
            num_classes=15,
            channel=144,
            patch_size=9,
            pca_channels=32
        )
    elif dataset_name == 'Trento':
        net = SliMamba_body(
            num_classes=6,
            channel=63,
            patch_size=9,
            pca_channels=32
        )
    elif dataset_name == 'flt':
        net = SliMamba_body(
            num_classes=10,
            channel=80,
            patch_size=9,
            pca_channels=32
        )
    elif dataset_name == 'pu':
        net = SliMamba_body(
            num_classes=9,
            channel=103,
            patch_size=9,
            pca_channels=32
        )
    return net


if __name__ == '__main__':
    patch_size = 9
    channel = 112
    dataset_name = 'flt'
    x = torch.randn(2, channel, patch_size, patch_size).to(device)
    m = SliMamba(dataset_name=dataset_name).to(device)
    y = m(x)
    # print("output shape:", y.shape)
    flops, params = profile(m, inputs=(torch.randn(1, 1, channel, patch_size, patch_size).to(device)))
    macs = get_model_complexity_info(m,
                                     (channel, patch_size, patch_size), as_strings=True, print_per_layer_stat=True,
                                     verbose=True)
    params_k = params / 1e3
    flops_m = flops / 1e6
    
    print(f"params: {params_k:.2f} K")
    print(f"flops: {flops_m:.2f} M")
