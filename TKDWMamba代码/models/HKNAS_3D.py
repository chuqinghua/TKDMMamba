import numpy as np
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from ptflops import get_model_complexity_info
from thop import profile
from torch.autograd import Variable
#from torchsummaryX import summary

device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

class hk3dlayer_srh(nn.Module):
    def __init__(self, in_channel):
        super(hk3dlayer_srh, self).__init__()

        self.W1 = nn.Parameter(torch.randn(1, 1, 9, 1, 1))
        self.W2 = nn.Parameter(torch.randn(in_channel // 4, 1, 9, 9))
        self.relu = nn.ReLU(inplace=True)

        self.bns = nn.BatchNorm2d(in_channel // 4)

        self.conv1 = nn.Conv2d(in_channel, in_channel//4, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channel//4, in_channel, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(in_channel//4)
        self.bn2 = nn.BatchNorm2d(in_channel)

    def forward(self,x):

        res = x

        x = self.bn1(self.conv1(x)) #b, c, h, w
        x_sa = x
        b, c, h, w = x.shape
        x = x.reshape(b, 1, c, h, w)

        ######### spectral

        ## circle

        self.mask_11 = torch.zeros(self.W1.shape).to(device)
        self.mask_11[:, :, 3:-3] = 1

        self.mask_12 = torch.zeros(self.W1.shape).to(device)
        self.mask_12[:, :, 2:-2] = 1

        self.mask_13 = torch.zeros(self.W1.shape).to(device)
        self.mask_13[:, :, 1:-1] = 1

        self.mask_14 = torch.ones(self.W1.shape).to(device)

        W1_circle1 = torch.mul(self.W1, self.mask_12 - self.mask_11)
        W1_circle2 = torch.mul(self.W1, self.mask_13 - self.mask_12)
        W1_circle3 = torch.mul(self.W1, self.mask_14 - self.mask_13)

        ## structure

        self.a1 = torch.zeros(4).to(device)

        self.a1[0] = torch.sum(torch.mul(self.W1, self.mask_11), (2,3,4,1,0)) / (torch.sum(self.mask_11,(2,3,4,1,0)) + 1e-10)
        self.a1[1] = torch.sum(W1_circle1, (2,3,4,1,0)) / (torch.sum(self.mask_12 - self.mask_11,(2,3,4,1,0)) + 1e-10)
        self.a1[2] = torch.sum(W1_circle2, (2,3,4,1,0)) / (torch.sum(self.mask_13 - self.mask_12, (2,3,4,1,0)) + 1e-10)
        self.a1[3] = torch.sum(W1_circle3, (2,3,4,1,0)) / (torch.sum(self.mask_14 - self.mask_13, (2,3,4,1,0)) + 1e-10)

        self.a1 = F.softmax(self.a1,dim=0)

        #a = a.detach()

        O1=[F.conv3d(x, torch.mul(self.W1, self.mask_11), stride=1, padding=(4,0,0)),
           F.conv3d(x, torch.mul(self.W1, self.mask_12), stride=1, padding=(4,0,0)),
           F.conv3d(x, torch.mul(self.W1, self.mask_13), stride=1, padding=(4,0,0)),
           F.conv3d(x, torch.mul(self.W1, self.mask_14), stride=1, padding=(4,0,0))]

        x = self.a1[0] * O1[0] + self.a1[1] * O1[1] + \
            self.a1[2] * O1[2] + self.a1[3] * O1[3]

        x = x.squeeze()

        ######### spatial

        ## circle

        self.mask_21 = torch.zeros(self.W2.shape).to(device)
        self.mask_21[:, :, 3:-3, 3:-3] = 1

        self.mask_22 = torch.zeros(self.W2.shape).to(device)
        self.mask_22[:, :, 2:-2, 2:-2] = 1

        self.mask_23 = torch.zeros(self.W2.shape).to(device)
        self.mask_23[:, :, 1:-1, 1:-1] = 1

        self.mask_24 = torch.ones(self.W2.shape).to(device)

        W2_circle1 = torch.mul(self.W2, self.mask_22 - self.mask_21)
        W2_circle2 = torch.mul(self.W2, self.mask_23 - self.mask_22)
        W2_circle3 = torch.mul(self.W2, self.mask_24 - self.mask_23)

        ## structure

        self.a2 = torch.zeros(4).to(device)

        self.a2[0] = torch.sum(torch.mul(self.W2, self.mask_21), (3, 2, 1, 0)) / (
                    torch.sum(self.mask_21, (3, 2, 1, 0)) + 1e-10)
        self.a2[1] = torch.sum(W2_circle1, (3, 2, 1, 0)) / (
                    torch.sum(self.mask_22 - self.mask_21, (3, 2, 1, 0)) + 1e-10)
        self.a2[2] = torch.sum(W2_circle2, (3, 2, 1, 0)) / (
                    torch.sum(self.mask_23 - self.mask_22, (3, 2, 1, 0)) + 1e-10)
        self.a2[3] = torch.sum(W2_circle3, (3, 2, 1, 0)) / (
                    torch.sum(self.mask_24 - self.mask_23, (3, 2, 1, 0)) + 1e-10)

        self.a2 = F.softmax(self.a2, dim=0)

        b,cc,h,w = x_sa.shape

        O2 = [F.conv2d(x_sa, torch.mul(self.W2, self.mask_21), stride=1, padding=(4, 4),groups=cc),
             F.conv2d(x_sa, torch.mul(self.W2, self.mask_22), stride=1, padding=(4, 4),groups=cc),
             F.conv2d(x_sa, torch.mul(self.W2, self.mask_23), stride=1, padding=(4, 4),groups=cc),
             F.conv2d(x_sa, torch.mul(self.W2, self.mask_24), stride=1, padding=(4, 4),groups=cc)]

        x_sa = self.a2[0] * O2[0] + self.a2[1] * O2[1] + \
               self.a2[2] * O2[2] + self.a2[3] * O2[3]

        x = self.relu(self.bns(x + x_sa))

        x = self.relu(self.bn2(self.conv2(x)))

        x = x + res

        return x

    def layer_structure(self):
        idx1 = torch.argmax(self.a1)
        idx2 = torch.argmax(self.a2)
        idx = 10*idx1 + idx2
        return idx.cpu().numpy()

class hk3dblock_srh(nn.Module):

    def __init__(self, in_channel, out_channel, layer_num):
        super(hk3dblock_srh, self).__init__()

        self.conv = nn.Conv2d(in_channel,out_channel,kernel_size=1,bias=False)
        self.layer_num = layer_num
        self.layers = nn.ModuleList()
        for i in range(layer_num):
            self.layers.append(hk3dlayer_srh(out_channel))

    def forward(self, x):

        x = self.conv(x)

        for i in range(self.layer_num):
            x = self.layers[i](x)

        return x

    def block_structure(self):
        block_arch = []
        for i in range(self.layer_num):
            block_arch.append(self.layers[i].layer_structure())
        return block_arch

class hk3dcls_srh(nn.Module):
    def __init__(self, spec_band, num_classes, block_num, layer_num, init_weights=True):
        super(hk3dcls_srh, self).__init__()

        depth=64

        self.conv0 = nn.Conv2d(spec_band, depth, kernel_size=1, stride=1, padding=0, bias=False)

        in_channel = depth
        out_channel = 32

        self.block_num = block_num
        self.blocks = nn.ModuleList()
        for i in range(block_num):
            out_channel = out_channel*2
            print(in_channel, out_channel)
            self.blocks.append(hk3dblock_srh(in_channel,out_channel,layer_num))
            in_channel = out_channel

        self.pool = nn.AvgPool2d(kernel_size=(2,2), stride=(2,2))
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Linear(out_channel, num_classes).float()

        if init_weights:
            self._initialize_weights()

    def forward(self, x):
        x = x.squeeze(1)

        x = self.conv0(x)

        for i in range(self.block_num):
            x = self.blocks[i](x)
            x = self.pool(x)

        x = self.avgpool(x).view(x.size(0), -1)

        score = self.fc(x)

        return score

    def network_structure(self):
        network_arch = []
        for i in range(self.block_num):
            network_arch.append(self.blocks[i].block_structure())
        return network_arch

        # fork from https://pytorch.org/docs/stable/_modules/torchvision/models/vgg.html#vgg11

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Parameter):
                nn.init.xavier_normal_(m.data, gain=1)
            elif isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv3d):
                nn.init.xavier_normal_(m.weight.data, gain=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias.data, 0)


def HKNAS_3D(dataset):
    model = None
    if dataset == 'hus':
        model = hk3dcls_srh(30, 15, 3, 1).to(device)

    elif dataset == 'Trento':
        model = hk3dcls_srh(30, 6, 3, 1).to(device)
    elif dataset == 'pu':
        model = hk3dcls_srh(30, 9, 3, 1).to(device)
    return model




if __name__ == '__main__':
    x = torch.randn(1, 30, 9, 9).to(device)
    # m = hk1dcls_srh(144, 15, 3, 1).to('cuda')
    m = HKNAS_3D("Trento").to(device)
    y = m(x)
    print("output shape:", y.shape)
    flops, params = profile(m, inputs=(x,))
    macs = get_model_complexity_info(m,
                                     (30, 9, 9), as_strings=True, print_per_layer_stat=True,
                                     verbose=True)
    print('macs', macs)
    params_k = params / 1e3
    flops_m = flops / 1e6
    
    print(f"params: {params_k:.2f} K")
    print(f"flops: {flops_m:.2f} M")
