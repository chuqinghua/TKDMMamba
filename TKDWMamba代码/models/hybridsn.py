import torch.nn as nn
import torch.nn.functional as F
import torch
from torch.nn import init
from thop import profile

import torch
import torch.nn as nn

class HybridSN(nn.Module):
    def __init__(self, num_classes, spectral_bands=30, patch_size=9, self_attention=False):
        super(HybridSN, self).__init__()

        self.self_attention = self_attention

        self.block_1_3D = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(7, 3, 3), stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv3d(8, 16, kernel_size=(5, 3, 3), stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), stride=1, padding=0),
            nn.ReLU(inplace=True)
        )

        # 先根据输入大小自动推导 2D 卷积输入通道
        with torch.no_grad():
            dummy = torch.zeros(1, 1, spectral_bands, patch_size, patch_size)
            y = self.block_1_3D(dummy)
            c, d, h, w = y.shape[1], y.shape[2], y.shape[3], y.shape[4]
            conv2d_in_channels = c * d

        self.block_2_2D = nn.Sequential(
            nn.Conv2d(conv2d_in_channels, 64, kernel_size=(3, 3)),
            nn.ReLU(inplace=True)
        )

        # 再自动推导 classifier 输入维度
        with torch.no_grad():
            dummy = torch.zeros(1, 1, spectral_bands, patch_size, patch_size)
            y = self.block_1_3D(dummy)
            y = y.view(1, y.shape[1] * y.shape[2], y.shape[3], y.shape[4])
            y = self.block_2_2D(y)
            flatten_dim = y.view(1, -1).shape[1]

        self.classifier = nn.Sequential(
            nn.Linear(flatten_dim, 256),
            nn.Dropout(p=0.4),
            nn.Linear(256, 128),
            nn.Dropout(p=0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        y = self.block_1_3D(x)
        y = y.view(y.size(0), y.shape[1] * y.shape[2], y.shape[3], y.shape[4])
        y = self.block_2_2D(y)
        y = y.view(y.size(0), -1)
        y = self.classifier(y)
        return y


def hybridsn(dataset, patch_size):
    model = None
    if dataset == 'Trento':
        model = HybridSN(num_classes=6)
    elif dataset == 'pu':
        model = HybridSN(num_classes=9)
    elif dataset == 'hus':
        model = HybridSN(num_classes=15)

    return model

if __name__ == '__main__':
    t = torch.randn(size=(1, 1, 30, 9, 9))
    print("input shape:", t.shape)
    net = hybridsn(dataset='Trento', patch_size=9)
    print("output shape:", net(t).shape)
    flops, params = profile(net, inputs=(t,))
    params_k = params / 1e3
    flops_m = flops / 1e6
    
    print(f"params: {params_k:.2f} K")
    print(f"flops: {flops_m:.2f} M")
