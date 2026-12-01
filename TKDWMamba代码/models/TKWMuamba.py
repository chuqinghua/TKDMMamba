import math
import torch.nn as nn
from mamba_ssm import Mamba
from models.GM6Uamba.GMUamba import G6MambaLayer
import math
import torch.nn.functional as F
def dwt_init(x):
    x01 = x[:, :, 0::2,
          :] / 2  # 100 96 12 12 -> 100 96 6 12
    x02 = x[:, :, 1::2,
          :] / 2  # 100 96 6 12
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]
    x_LL = x1 + x2 + x3 + x4
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4
    return torch.cat((x_LL, x_HL, x_LH, x_HH), 0)
class DWT(nn.Module):
    def __init__(self):
        super(DWT, self).__init__()
        self.requires_grad = False  # 信号处理，非卷积运算，不需要进行梯度求导

    def forward(self, x):  # 传入x.shape: 100 96 11 11
        return dwt_init(x)

def iwt_init(x):  # 输入x.shape:(400 96 6 6)
    r = 2
    in_batch, in_channel, in_height, in_width = x.size()  # in_batch: 400 in_channel: 96 in_height: 6 in_width: 6
    out_batch, out_channel, out_height, out_width = int(in_batch / (
                r ** 2)), in_channel, r * in_height, r * in_width  # out_batch: 100 out_channel: 96 out_height: 12 out_width: 12
    x1 = x[0:out_batch, :, :, :] / 2  # x1.shape: (100, 96, 6, 6)
    x2 = x[out_batch:out_batch * 2, :, :, :] / 2  # x2.shape: (100, 96, 6, 6)
    x3 = x[out_batch * 2:out_batch * 3, :, :, :] / 2  # # x3.shape: (100, 96, 6, 6)
    x4 = x[out_batch * 3:out_batch * 4, :, :, :] / 2  # x4.shape: (100, 96, 6, 6)

    h = torch.zeros([out_batch, out_channel, out_height,
                     out_width]).float().to(x.device)
    h[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
    h[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
    h[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
    h[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4
    return h

class IWT(nn.Module):
    def __init__(self):
        super(IWT, self).__init__()
        self.requires_grad = False

    def forward(self, x):
        return iwt_init(x)

def padding_feature(self, x):
    """Ensure the input feature map has the required number of channels."""
    B, C, H, W = x.shape
    if C < self.channel_num:
        pad_c = self.channel_num - C
        pad_features = torch.zeros((B, pad_c, H, W), device=x.device)
        return torch.cat([x, pad_features], dim=1)
    return x


class TopKDynamicCenatten(nn.Module):
    def __init__(self, in_channels, topk=8, fusion='mean'):
        super(TopKDynamicCenatten, self).__init__()
        self.in_channels = in_channels
        self.inter_channels = in_channels // 2
        self.topk = topk
        self.fusion = fusion

        self.theta1 = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(self.inter_channels)
        self.score_conv = nn.Conv2d(self.inter_channels, 1, kernel_size=1)

    def forward(self, x):
        b, c, h, w = x.shape
        n = h * w

        theta_x = torch.sigmoid(self.bn(self.theta1(x)))  # (B,C',H,W)
        score = self.score_conv(theta_x).view(b, -1)  # (B,HW)

        k = min(self.topk, n)
        topk_idx = torch.topk(score, k=k, dim=1).indices  # (B,K)

        c_mid = theta_x.shape[1]
        theta_flat = theta_x.view(b, c_mid, -1)  # (B,C',HW)
        norm_x = torch.norm(theta_flat, p=2, dim=1)  # (B,HW)

        gather_idx = topk_idx.unsqueeze(1).expand(-1, c_mid, -1)
        centers = torch.gather(theta_flat, 2, gather_idx)  # (B,C',K)
        centers = centers.permute(0, 2, 1)  # (B,K,C')

        norm_centers = torch.norm(centers, p=2, dim=2)  # (B,K)

        sim = torch.matmul(centers, theta_flat)  # (B,K,HW)
        denom = norm_centers.unsqueeze(-1) * norm_x.unsqueeze(1)
        attn_all = sim / (denom + 1e-6)

        if self.fusion == 'mean':
            attn = attn_all.mean(dim=1, keepdim=True)  # (B,1,HW)
        elif self.fusion == 'max':
            attn, _ = attn_all.max(dim=1, keepdim=True)
        else:
            raise ValueError(f'Unsupported fusion: {self.fusion}')

        attn = attn.view(b, 1, h, w)
        out = x * (1 + attn)  # 残差式增强
        return out


class ECALayer(nn.Module):
    """
    ECA: Efficient Channel Attention with Mamba
    """
    def __init__(self, channel):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mamba = Mamba(d_model=channel, d_state=16, d_conv=4, expand=2)

    def forward(self, x):
        # x: [B, C, H, W]
        # x = self.conv(x)
        y = self.avg_pool(x)  # [B, C, 1, 1]
        y = y.squeeze(-1).permute(0, 2, 1)  # [B, C, 1] -> [B, 1, C]

        y = self.mamba(y)

        y = y.permute(0, 2, 1).unsqueeze(-1)  # [B, 1, C] -> [B, C, 1] -> [B, C, 1, 1]
        return x * torch.sigmoid(y)



def find_hw(hw):
    s = int(math.sqrt(hw))
    for h in range(s, 0, -1):
        if hw % h == 0:
            w = hw // h
            return h, w
    return 1, hw


class WaveletGMumamba(nn.Module):
    def __init__(self, dim=128, d_state=16, d_conv=3, expand=2):
        super(WaveletGMumamba, self).__init__()
        self.DWT = DWT()
        self.IWT = IWT()
        self.norm1 = nn.LayerNorm(dim)

        self.conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels=dim,
                out_channels=dim * 2,
                groups=dim,
                kernel_size=3,
                stride=1,
                padding=1
            ),
            nn.BatchNorm2d(dim * 2),
            nn.ReLU(inplace=True),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(
                in_channels=dim * 2,
                out_channels=dim,
                groups=dim,
                kernel_size=3,
                stride=1,
                padding=1
            ),
            nn.BatchNorm2d(dim),   
            nn.ReLU(inplace=True),
        )

        self.GMumamba_H = G6MambaLayer(
            input_dim=dim,
            output_dim=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand
        )


    # def forward(self, x):
    #     """
    #     x: [B, HW, C]
    #     return: [B, HW, C]
    #     """
    #     B, HW, C = x.shape
    #     print(x.shape)
    #     # H = W = int(math.sqrt(HW))
    #     # if H * W != HW:
    #     #     raise ValueError(f"HW={HW} 不能还原成正方形 HxW，请手动传入 H, W")

    #     H, W = find_hw(HW)

    #     x = self.norm1(x)  # [B, HW, C]
    #     x = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
    #     pad_h = H % 2
    #     pad_w = W % 2
    #     if pad_h != 0 or pad_w != 0:
    #         x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')

    #     n, c, h, w = x.shape
    #     input_dwt = self.DWT(x)
    #     input_LL, input_high = input_dwt[:n, ...], input_dwt[n:, ...]

    #     x_ll = self.conv1(input_LL)
    #     x_ll = self.conv2(x_ll) + input_LL   # [B, C, h/2, w/2]
    #     Bh, Ch, Hh, Wh = input_high.shape
    #     x_high = input_high.flatten(2).transpose(1, 2).contiguous()  # [B, Hh*Wh, C]
    #     x_high = self.GMumamba_H(x_high)                              # [B, Hh*Wh, C]
    #     x_high = x_high.transpose(1, 2).contiguous().view(Bh, Ch, Hh, Wh)  # [B, C, Hh, Wh]

    #     # 小波重建
    #     output = self.IWT(torch.cat((x_ll, x_high), dim=0))  # [B, C, h, w]
    #     output = output[:, :, :H, :W]

    #     output = output.flatten(2).transpose(1, 2).contiguous()  # [B, HW, C]
    #     return output

    def forward(self, x):
        """
        x: [B, HW, C]
        return: [B, HW, C]
        """
        B, HW, C = x.shape
        # print(x.shape)

        H, W = find_hw(HW)

        x = self.norm1(x)  # [B, HW, C]
        x = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]

        pad_h = H % 2
        pad_w = W % 2

        if pad_h != 0 or pad_w != 0:
            _, _, cur_h, cur_w = x.shape

            # reflect 要求 pad < 对应维度
            use_reflect = True
            if pad_h > 0 and cur_h <= pad_h:
                use_reflect = False
            if pad_w > 0 and cur_w <= pad_w:
                use_reflect = False

            if use_reflect:
                x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
            else:
                x = F.pad(x, (0, pad_w, 0, pad_h), mode='replicate')

        n, c, h, w = x.shape
        input_dwt = self.DWT(x)
        input_LL, input_high = input_dwt[:n, ...], input_dwt[n:, ...]

        x_ll = self.conv1(input_LL)
        x_ll = self.conv2(x_ll) + input_LL   # [B, C, h/2, w/2]

        Bh, Ch, Hh, Wh = input_high.shape
        x_high = input_high.flatten(2).transpose(1, 2).contiguous()  # [B, Hh*Wh, C]
        x_high = self.GMumamba_H(x_high, hw_shape=(Hh, Wh))                              # [B, Hh*Wh, C]
        x_high = x_high.transpose(1, 2).contiguous().view(Bh, Ch, Hh, Wh)  # [B, C, Hh, Wh]

        # 小波重建
        output = self.IWT(torch.cat((x_ll, x_high), dim=0))  # [B, C, h, w]
        output = output[:, :, :H, :W]

        output = output.flatten(2).transpose(1, 2).contiguous()  # [B, HW, C]
        return output

class SpaMambaProcessor(nn.Module):
    def __init__(self, channels, MU6amba=True):
        super(SpaMambaProcessor, self).__init__()
        self.MU6amba = MU6amba

        if MU6amba == True:
            self.mamba = G6MambaLayer(input_dim=channels,output_dim=channels, d_state=16, d_conv=3, expand=2)
        else:
            self.mamba = Mamba(d_model=channels, d_state=16, d_conv=4, expand=2)

    def forward(self, x):
        B, H, W, C = x.shape
        x_flat = x.view(B, -1, x.shape[-1])  # Flatten to [B, H*W, C]
        if self.MU6amba==True:
            x_proc = self.mamba(x_flat, hw_shape=(H, W))
        else:
            x_proc = self.mamba(x_flat)

        x_flipped = torch.flip(x_flat, dims=[1])

        if self.MU6amba==True:
            x_proc_flipped = torch.flip(self.mamba(x_flipped, hw_shape=(H, W)), dims=[1])
        else:
            x_proc_flipped = torch.flip(self.mamba(x_flipped), dims=[1])
            
        return x_proc.view(*x.shape) + x_proc_flipped.view(*x.shape)

class SpeMambaProcessor(nn.Module):
    def __init__(self, group_channel_num,WaMU6amba=True):
        super(SpeMambaProcessor, self).__init__()

        if WaMU6amba == True:
            self.mamba = WaveletGMumamba(dim=group_channel_num, d_state=16, d_conv=3, expand=2)
        else:
            self.mamba = Mamba(d_model=group_channel_num, d_state=16, d_conv=4, expand=2)
        self.group_channel_num = group_channel_num

    def forward(self, x):
        B, H, W, C = x.shape
        x_flat = x.view(B * H * W, -1, self.group_channel_num)  # Flatten to [1, B*H*W, C]
        # x_flat = x.view(B * H * W, -1, 128)  # Flatten to [1, B*H*W, C]
        x_flipped = torch.flip(x_flat, dims=[1])
        x_proc = self.mamba(x_flat)
        x_proc_flipped = torch.flip(self.mamba(x_flipped), dims=[1])
        return x_proc.view(*x.shape) + x_proc_flipped.view(*x.shape)

# class SpeMamba(nn.Module):
#     def __init__(self, channels, token_num=8, use_residual=True, group_num=4, use_proj=True, use_att=True,WaMU6amba=True):
#         super(SpeMamba, self).__init__()
#         self.token_num = token_num
#         self.use_residual = use_residual
#         self.use_proj = use_proj
#         self.use_att = use_att
#         if self.use_att:
#             self.weights = nn.Parameter(torch.ones(2) / 2)
#             self.softmax = nn.Softmax(dim=0)
#         self.group_channel_num = math.ceil(channels / token_num)
#         self.channel_num = self.token_num * self.group_channel_num

#         self.mamba_col = SpeMambaProcessor(group_channel_num=self.group_channel_num,WaMU6amba=WaMU6amba)
#         self.mamba_row = SpeMambaProcessor(group_channel_num=self.group_channel_num,WaMU6amba=WaMU6amba)

#         self.eca = ECALayer(channel=self.channel_num)
#         if self.use_proj:
#             self.proj = nn.Sequential(
#                 nn.GroupNorm(group_num, self.channel_num),
#                 nn.SiLU(),
#             )
#     def padding_feature(self, x):
#         B, C, H, W = x.shape
#         if C < self.channel_num:
#             pad_c = self.channel_num - C
#             pad_features = torch.zeros((B, pad_c, H, W), device=x.device)
#             return torch.cat([x, pad_features], dim=1)
#         return x

#     def forward(self, x):
#         # Padding logic
#         x_pad = self.padding_feature(x)
#         # B, C, H, W -> B, H, W, C (row-major)

#         x_row = x_pad.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]
#         x_row = self.mamba_row(x_row.contiguous()).permute(0, 3, 1, 2)  # [B, C, H, W]

#         x_col = x_pad.permute(0, 3, 2, 1).contiguous()  # [B, W, H, C]
#         x_col = self.mamba_col(x_col.contiguous()).permute(0, 3, 2, 1)  # [B, C, H, W]

#         if self.use_att:
#             weights = self.softmax(self.weights)
#             x_recon = x_row * weights[0] + x_col * weights[1]
#         else:
#             x_recon = x_row + x_col

#         if self.use_proj:
#             x_recon = self.proj(x_recon)
#         # Apply ECA attention
#         x_recon = self.eca(x_recon)
#         if self.use_residual:
#             return x_recon + x_pad
#         else:
#             return x_recon


# class SpeMamba(nn.Module):
#     def __init__(self, channels, token_num=8, use_residual=True, group_num=4, use_proj=True, use_att=True, WaMU6amba=True):
#         super(SpeMamba, self).__init__()
#         self.in_channels = channels
#         self.token_num = token_num
#         self.use_residual = use_residual
#         self.use_proj = use_proj
#         self.use_att = use_att
#         if self.use_att:
#             self.weights = nn.Parameter(torch.ones(2) / 2)
#             self.softmax = nn.Softmax(dim=0)

#         self.group_channel_num = math.ceil(channels / token_num)
#         self.channel_num = self.token_num * self.group_channel_num

#         self.mamba_col = SpeMambaProcessor(group_channel_num=self.group_channel_num, WaMU6amba=WaMU6amba)
#         self.mamba_row = SpeMambaProcessor(group_channel_num=self.group_channel_num, WaMU6amba=WaMU6amba)

#         self.eca = ECALayer(channel=self.channel_num)
#         if self.use_proj:
#             self.proj = nn.Sequential(
#                 nn.GroupNorm(group_num, self.channel_num),
#                 nn.SiLU(),
#             )

#     def padding_feature(self, x):
#         B, C, H, W = x.shape
#         if C < self.channel_num:
#             pad_c = self.channel_num - C
#             pad_features = torch.zeros((B, pad_c, H, W), device=x.device, dtype=x.dtype)
#             return torch.cat([x, pad_features], dim=1)
#         return x

#     def forward(self, x):
#         x_pad = self.padding_feature(x)

#         x_row = x_pad.permute(0, 2, 3, 1).contiguous()
#         x_row = self.mamba_row(x_row).permute(0, 3, 1, 2)

#         x_col = x_pad.permute(0, 3, 2, 1).contiguous()
#         x_col = self.mamba_col(x_col).permute(0, 3, 2, 1)

#         if self.use_att:
#             weights = self.softmax(self.weights)
#             x_recon = x_row * weights[0] + x_col * weights[1]
#         else:
#             x_recon = x_row + x_col

#         if self.use_proj:
#             x_recon = self.proj(x_recon)

#         x_recon = self.eca(x_recon)

#         # 关键：裁回原始通道数
#         x_recon = x_recon[:, :self.in_channels, :, :]
#         x_pad = x_pad[:, :self.in_channels, :, :]

#         if self.use_residual:
#             return x_recon + x_pad
#         else:
#             return x_recon

class SpeMamba(nn.Module):
    def __init__(
        self,
        channels,
        token_num=8,
        use_residual=True,
        group_num=4,
        use_proj=True,
        use_att=True,
        WaMU6amba=True
    ):
        super(SpeMamba, self).__init__()

        self.in_channels = channels              # 原始输入通道数
        self.token_num = token_num
        self.use_residual = use_residual
        self.use_proj = use_proj
        self.use_att = use_att

        if self.use_att:
            self.weights = nn.Parameter(torch.ones(2) / 2)
            self.softmax = nn.Softmax(dim=0)

        # 为了让通道能被 token_num 分组，必要时向上补齐
        self.group_channel_num = math.ceil(channels / token_num)
        self.channel_num = self.token_num * self.group_channel_num

        self.mamba_col = SpeMambaProcessor(
            group_channel_num=self.group_channel_num,
            WaMU6amba=WaMU6amba
        )
        self.mamba_row = SpeMambaProcessor(
            group_channel_num=self.group_channel_num,
            WaMU6amba=WaMU6amba
        )

        self.eca = ECALayer(channel=self.channel_num)

        if self.use_proj:
            valid_group_num = self._get_valid_group_num(self.channel_num, group_num)
            self.proj = nn.Sequential(
                nn.GroupNorm(valid_group_num, self.channel_num),
                nn.SiLU(),
            )

    def _get_valid_group_num(self, num_channels, preferred_groups):
        """
        找到一个 <= preferred_groups 且能整除 num_channels 的 group 数
        找不到就退化成 1
        """
        for g in range(min(preferred_groups, num_channels), 0, -1):
            if num_channels % g == 0:
                return g
        return 1

    def padding_feature(self, x):
        """
        如果输入通道数不足 self.channel_num，则补零到 self.channel_num
        x: [B, C, H, W]
        """
        B, C, H, W = x.shape
        if C < self.channel_num:
            pad_c = self.channel_num - C
            pad_features = torch.zeros(
                (B, pad_c, H, W),
                device=x.device,
                dtype=x.dtype
            )
            x = torch.cat([x, pad_features], dim=1)
        return x

    def crop_feature(self, x):
        """
        将补齐后的特征裁回原始通道数
        x: [B, self.channel_num, H, W] -> [B, self.in_channels, H, W]
        """
        return x[:, :self.in_channels, :, :]

    def forward(self, x):
        """
        x: [B, C, H, W]
        return: [B, C, H, W]
        """
        identity = x  # 保留原始残差分支 [B, in_channels, H, W]

        # 先补齐通道，便于按 token_num 分组
        x_pad = self.padding_feature(x)   # [B, channel_num, H, W]

        # row 分支
        x_row = x_pad.permute(0, 2, 3, 1).contiguous()          # [B, H, W, C]
        x_row = self.mamba_row(x_row).permute(0, 3, 1, 2)       # [B, channel_num, H, W]

        # col 分支
        x_col = x_pad.permute(0, 3, 2, 1).contiguous()          # [B, W, H, C]
        x_col = self.mamba_col(x_col).permute(0, 3, 2, 1)       # [B, channel_num, H, W]

        # 融合 row / col
        if self.use_att:
            weights = self.softmax(self.weights)
            x_recon = x_row * weights[0] + x_col * weights[1]
        else:
            x_recon = x_row + x_col

        # proj
        if self.use_proj:
            x_recon = self.proj(x_recon)

        # ECA
        x_recon = self.eca(x_recon)

        # 裁回原始通道数，避免与 spa 分支相加时报 128 vs 132
        x_recon = self.crop_feature(x_recon)

        # 残差连接：这里必须和原始 identity 对齐，而不是和 x_pad 对齐
        if self.use_residual:
            return x_recon + identity
        else:
            return x_recon

class SpaMamba(nn.Module):
    def __init__(self, channels, use_residual=True, group_num=4, use_proj=True, use_att=True, GMU6amba=True):
        super(SpaMamba, self).__init__()
        self.use_residual = use_residual
        self.use_proj = use_proj
        self.use_att = use_att
        if self.use_att:
            self.weights = nn.Parameter(torch.ones(2) / 2)
            self.softmax = nn.Softmax(dim=0)

        self.mamba_col = SpaMambaProcessor(channels=channels, MU6amba=GMU6amba)
        self.mamba_row = SpaMambaProcessor(channels=channels, MU6amba=GMU6amba)

        self.eca = ECALayer(channel=channels)

        if self.use_proj:
            self.proj = nn.Sequential(
                nn.GroupNorm(group_num, channels),
                nn.SiLU(),
            )

    def forward(self, x):
        x_row = x.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]
        x_row = self.mamba_row(x_row.contiguous()).permute(0, 3, 1, 2)  # [B, H, W, C]

        x_col = x.permute(0, 3, 2, 1).contiguous()  # [B, W, H, C]
        x_col = self.mamba_col(x_col.contiguous()).permute(0, 3, 2, 1)  # [B, H, W, C]
        if self.use_att:
            weights = self.softmax(self.weights)
            x_recon = x_row * weights[0] + x_col * weights[1]
        else:

            x_recon = x_row + x_col

        if self.use_proj:
            x_recon = self.proj(x_recon)
        # ECA
        x_recon = self.eca(x_recon)
        if self.use_residual:
            return x_recon + x
        else:
            return x_recon

class BothMamba(nn.Module):
    def __init__(self, channels, token_num, use_residual=True, group_num=4, use_att=False, GMU6amba=True, WaMU6amba=True):
        super(BothMamba, self).__init__()
        self.use_att = use_att
        self.use_residual = use_residual

        if self.use_att:
            self.weights = nn.Parameter(torch.ones(2) / 2)
            self.softmax = nn.Softmax(dim=0)

        self.spa_mamba = SpaMamba(channels, use_residual=use_residual, group_num=group_num, GMU6amba=GMU6amba)
        self.spe_mamba = SpeMamba(channels, token_num=token_num, use_residual=use_residual, group_num=group_num,WaMU6amba=WaMU6amba)

    def forward(self, x):

        spa_x = self.spa_mamba(x)
        spe_x = self.spe_mamba(x)

        fusion_x = spa_x + spe_x

        if self.use_residual:
            return fusion_x + x
        else:
            return fusion_x

class TKWMamba(nn.Module):
    def __init__(
            self,
            in_channels=128,
            hidden_dim=128,
            num_classes=10,
            use_residual=True,
            mamba_type='both',
            token_num=4,
            group_num=2,
            use_att=True,
            tkatten=True,
            GMU6amba=True,
            WaMU6amba=True
    ):
        super(TKWMamba, self).__init__()
        self.mamba_type = mamba_type
        self.tkatten = tkatten

        self.patch_embedding = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=hidden_dim, kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(group_num, hidden_dim),
            nn.SiLU())

        self.mamba = nn.Sequential(
            BothMamba(channels=hidden_dim, token_num=token_num, use_residual=use_residual, group_num=group_num,
                      use_att=use_att, GMU6amba=GMU6amba, WaMU6amba=WaMU6amba),
            nn.AvgPool2d(kernel_size=2, stride=2),
            BothMamba(channels=hidden_dim, token_num=token_num, use_residual=use_residual, group_num=group_num,
                      use_att=use_att, GMU6amba=GMU6amba, WaMU6amba=WaMU6amba),
            nn.AvgPool2d(kernel_size=2, stride=2),
            BothMamba(channels=hidden_dim, token_num=token_num, use_residual=use_residual, group_num=group_num,
                      use_att=use_att, GMU6amba=GMU6amba, WaMU6amba=WaMU6amba),
        )

        self.cls_head = nn.Sequential(
            nn.Conv2d(in_channels=hidden_dim, out_channels=128, kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(group_num, 128),
            nn.SiLU(),
            nn.Conv2d(in_channels=128, out_channels=num_classes, kernel_size=1, stride=1, padding=0),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        if self.tkatten:
            self.tkDCA=TopKDynamicCenatten(in_channels, topk=4, fusion='mean')

    def forward(self, x):
        if x.dim() == 5 and x.size(1) == 1:
            x = x.squeeze(1)  # [B, 1, C, H, W] -> [B, C, H, W]

        if self.tkatten:
            x = self.tkDCA(x)

        x = self.patch_embedding(x)

        x = self.mamba(x)

        logits = self.cls_head(x)
        return logits

def tkdwmaba(dataset):
    model = None
    if dataset == 'pu':
        model = TKWMamba(
            in_channels=28,
            hidden_dim=128,
            num_classes=9,
            use_residual=True,
            mamba_type='both',
            token_num=4,
            group_num=4,
            use_att=True,

            GMU6amba=True,
            WaMU6amba=True,
            tkatten=True,
        ).to("cuda")
    elif dataset == 'hus':
        model = TKWMamba(
            in_channels=28,
            hidden_dim=128,
            num_classes=15,
            use_residual=True,
            mamba_type='both',
            token_num=4,
            group_num=4,
            use_att=True,

            GMU6amba=True,
            WaMU6amba=True,
            tkatten=True,
        ).to("cuda")
    elif dataset == 'Trento':
        model = TKWMamba(
            in_channels=28,
            hidden_dim=128,
            num_classes=6,
            use_residual=True,
            mamba_type='both',
            token_num=4,
            group_num=4,
            use_att=True,

            GMU6amba=True,
            WaMU6amba=True,
            tkatten=True,
        ).to("cuda")
    return model


import torch
import torch.nn as nn
from thop import profile

if __name__ == '__main__':
    t = torch.randn(1, 28, 9, 9).to("cuda")
    print("input shape:", t.shape)
    net = tkdwmaba(
        dataset='Trento',
    ).to("cuda")
    flops, params = profile(net, inputs=(t,), verbose=False)
    params_k = params / 1e3
    flops_m = flops / 1e6
    
    print(f"params: {params_k:.2f} K")
    print(f"flops: {flops_m:.2f} M")