import torch.nn as nn
import torch.nn.functional as F
import torch
import math
import numpy as np
import cv2 as cv
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import torch.fft
from torch.nn import Softmax

"""
    构造基础模块    
"""


class CA(nn.Module):
    def __init__(self, channel, b=1, gamma=2):
        super(CA, self).__init__()
        kernel_size = int(abs((math.log(channel, 2) + b) / gamma))
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y1 = self.avg_pool(x)
        y1 = self.conv(y1.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        y2 = self.max_pool(x)
        y2 = self.conv(y2.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y1 + y2)

        return y.expand_as(x)


class SA(nn.Module):
    def __init__(self, kernel_size=7):
        super(SA, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


def conv_relu_bn_dirate(in_channel, out_channel, dirate):
    return nn.Sequential(
        nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=3, stride=1, padding=dirate,
                  dilation=dirate),
        nn.BatchNorm2d(out_channel),
        nn.ReLU(inplace=True)
    )


class Res_CS_block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(Res_CS_block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dirate1_conv = conv_relu_bn_dirate(out_channels, out_channels, 1)
        self.dirate3_conv = conv_relu_bn_dirate(out_channels, out_channels, 3)
        # self.dirate5_conv = conv_relu_bn_dirate(out_channels, out_channels, 5)
        self.conv2 = nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None

        # self.ca = ChannelAttention(out_channels)
        self.ca = CA(out_channels)
        self.sa = SA()

    def forward(self, x):
        residual = x
        if self.shortcut is not None:
            residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out1 = self.dirate1_conv(out)
        out2 = self.dirate3_conv(out)
        # out3 = self.dirate5_conv(out)
        out = self.conv2(torch.cat((out1, out2), 1))
        # out = self.conv2(out)
        out = self.bn2(out)
        out = self.ca(out) * out
        out = self.sa(out) * out
        out += residual
        out = self.relu(out)
        return out


"""
    构造Bridge桥融合多尺度丰富特征
"""


###
def run_sobel(conv_x, conv_y, input):
    g_x = conv_x(input)
    g_y = conv_y(input)
    g = torch.sqrt(torch.pow(g_x, 2) + torch.pow(g_y, 2))
    return torch.sigmoid(g) * input


def get_sobel(in_chan, out_chan):
    '''
    filter_x = np.array([
        [3, 0, -3],
        [10, 0, -10],
        [3, 0, -3],
    ]).astype(np.float32)
    filter_y = np.array([
        [3, 10, 3],
        [0, 0, 0],
        [-3, -10, -3],
    ]).astype(np.float32)
    '''
    filter_x = np.array([
        [1, 0, -1],
        [2, 0, -2],
        [1, 0, -1],
    ]).astype(np.float32)
    filter_y = np.array([
        [1, 2, 1],
        [0, 0, 0],
        [-1, -2, -1],
    ]).astype(np.float32)
    filter_x = filter_x.reshape((1, 1, 3, 3))
    filter_x = np.repeat(filter_x, in_chan, axis=1)
    filter_x = np.repeat(filter_x, out_chan, axis=0)

    filter_y = filter_y.reshape((1, 1, 3, 3))
    filter_y = np.repeat(filter_y, in_chan, axis=1)
    filter_y = np.repeat(filter_y, out_chan, axis=0)

    filter_x = torch.from_numpy(filter_x)
    filter_y = torch.from_numpy(filter_y)
    filter_x = nn.Parameter(filter_x, requires_grad=False)
    filter_y = nn.Parameter(filter_y, requires_grad=False)
    conv_x = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
    conv_x.weight = filter_x
    conv_y = nn.Conv2d(in_chan, out_chan, kernel_size=3, stride=1, padding=1, bias=False)
    conv_y.weight = filter_y
    sobel_x = nn.Sequential(conv_x, nn.BatchNorm2d(out_chan))
    sobel_y = nn.Sequential(conv_y, nn.BatchNorm2d(out_chan))
    return sobel_x, sobel_y


def erosion_to_dilate(output):
    z = output.cpu().detach().numpy()
    z = np.where(z > 0.3, 1.0, 0.0)  # covert segmentation result
    z = torch.tensor(z)
    kernel = np.ones((4, 4), np.uint8)  # kernal matrix
    mask_interior = np.zeros_like(output.cpu().detach().numpy())  # result array
    mask_boundary = np.zeros_like(output.cpu().detach().numpy())  # result array
    for i in range(output.shape[0]):
        y = z[i].permute(1, 2, 0)
        erosion = y.cpu().detach().numpy()
        dilate = y.cpu().detach().numpy()
        dilate = np.array(dilate, dtype='uint8')
        erosion = np.array(erosion, dtype='uint8')
        erosion = cv.erode(erosion, kernel, 4)
        dilate = cv.dilate(dilate, kernel, 4)
        # print(erosion.shape, dilate.shape)
        mask1 = torch.tensor(dilate - erosion).unsqueeze(-1).permute(2, 0, 1)
        mask2 = torch.tensor(erosion).unsqueeze(-1).permute(2, 0, 1)
        mask_interior[i] = mask1
        mask_boundary[i] = mask2
    mask_interior = torch.tensor(mask_interior)
    mask_interior = mask_interior.cuda()
    mask_boundary = torch.tensor(mask_boundary)
    mask_boundary = mask_boundary.cuda()
    return mask_interior, mask_boundary


###
def conv_relu_bn(in_channel, out_channel, dirate):
    return nn.Sequential(
        nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=3, stride=1, padding=dirate,
                  dilation=dirate),
        nn.BatchNorm2d(out_channel),
        nn.ReLU(inplace=True)
    )


class ExternalAttention(nn.Module):
    def __init__(self, in_planes, S=8):
        super().__init__()

        self.mk = nn.Linear(in_planes, S, bias=False)
        self.mv = nn.Linear(S, in_planes, bias=False)
        self.softmax = nn.Softmax(dim=1)
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.Conv1d):
                n = m.kernel_size[0] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x):
        b, c, h, w = x.size()
        n = h * w
        queries = x.view(b, c, n)  # 即bs,n,d_model
        queries = queries.permute(0, 2, 1)
        attn = self.mk(queries)  # bs,n,S
        attn = self.softmax(attn)  # bs,n,S
        attn = attn / (1e-9 + torch.sum(attn, dim=2, keepdim=True))  # bs,n,S
        attn = self.mv(attn)  # bs,n,d_model
        attn = attn.permute(0, 2, 1)
        x_attn = attn.view(b, c, h, w)
        x = x + x_attn
        x = F.relu(x)
        return x


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=2):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        # mip = max(8, inp // reduction)
        mip = oup

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x

        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h

        return out


class C_E(nn.Module):
    def __init__(self, out_channel):
        super(C_E, self).__init__()

        self.c_ation = CoordAtt(out_channel, out_channel)
        # self.cc_ation = CrissCrossAttention(out_channel)
        self.e_ation = ExternalAttention(out_channel)

    def forward(self, x):
        residual = x
        x = self.c_ation(x)
        x = self.e_ation(x)
        out = residual + x

        return out


def get_freq_indices(method):
    assert method in ['top1', 'top2', 'top4', 'top8', 'top16', 'top32',
                      'bot1', 'bot2', 'bot4', 'bot8', 'bot16', 'bot32',
                      'low1', 'low2', 'low4', 'low8', 'low16', 'low32']
    num_freq = int(method[3:])
    if 'top' in method:
        all_top_indices_x = [0, 0, 6, 0, 0, 1, 1, 4, 5, 1, 3, 0, 0, 0, 3, 2, 4, 6, 3, 5, 5, 2, 6, 5, 5, 3, 3, 4, 2, 2,
                             6, 1]
        all_top_indices_y = [0, 1, 0, 5, 2, 0, 2, 0, 0, 6, 0, 4, 6, 3, 5, 2, 6, 3, 3, 3, 5, 1, 1, 2, 4, 2, 1, 1, 3, 0,
                             5, 3]
        mapper_x = all_top_indices_x[:num_freq]
        mapper_y = all_top_indices_y[:num_freq]
    elif 'low' in method:
        all_low_indices_x = [0, 0, 1, 1, 0, 2, 2, 1, 2, 0, 3, 4, 0, 1, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 1, 2,
                             3, 4]
        all_low_indices_y = [0, 1, 0, 1, 2, 0, 1, 2, 2, 3, 0, 0, 4, 3, 1, 5, 4, 3, 2, 1, 0, 6, 5, 4, 3, 2, 1, 0, 6, 5,
                             4, 3]
        mapper_x = all_low_indices_x[:num_freq]
        mapper_y = all_low_indices_y[:num_freq]
    elif 'bot' in method:
        all_bot_indices_x = [6, 1, 3, 3, 2, 4, 1, 2, 4, 4, 5, 1, 4, 6, 2, 5, 6, 1, 6, 2, 2, 4, 3, 3, 5, 5, 6, 2, 5, 5,
                             3, 6]
        all_bot_indices_y = [6, 4, 4, 6, 6, 3, 1, 4, 4, 5, 6, 5, 2, 2, 5, 1, 4, 3, 5, 0, 3, 1, 1, 2, 4, 2, 1, 1, 5, 3,
                             3, 3]
        mapper_x = all_bot_indices_x[:num_freq]
        mapper_y = all_bot_indices_y[:num_freq]
    else:
        raise NotImplementedError
    return mapper_x, mapper_y


class MultiFrequencyChannelAttention(nn.Module):
    def __init__(self,
                 in_channels,
                 dct_h, dct_w,
                 frequency_branches=16,
                 frequency_selection='top',
                 reduction=16):
        super(MultiFrequencyChannelAttention, self).__init__()

        assert frequency_branches in [1, 2, 4, 8, 16, 32]
        frequency_selection = frequency_selection + str(frequency_branches)

        self.num_freq = frequency_branches
        self.dct_h = dct_h
        self.dct_w = dct_w

        mapper_x, mapper_y = get_freq_indices(frequency_selection)
        self.num_split = len(mapper_x)
        mapper_x = [temp_x * (dct_h // 7) for temp_x in mapper_x]
        mapper_y = [temp_y * (dct_w // 7) for temp_y in mapper_y]

        assert len(mapper_x) == len(mapper_y)

        for freq_idx in range(frequency_branches):
            self.register_buffer('dct_weight_{}'.format(freq_idx),
                                 self.get_dct_filter(dct_h, dct_w, mapper_x[freq_idx], mapper_y[freq_idx], in_channels))

        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, stride=1, padding=0, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, stride=1, padding=0, bias=False))

        self.average_channel_pooling = nn.AdaptiveAvgPool2d(1)
        self.max_channel_pooling = nn.AdaptiveMaxPool2d(1)

    def forward(self, x):
        batch_size, C, H, W = x.shape

        x_pooled = x

        if H != self.dct_h or W != self.dct_w:
            x_pooled = torch.nn.functional.adaptive_avg_pool2d(x, (self.dct_h, self.dct_w))

        multi_spectral_feature_avg, multi_spectral_feature_max, multi_spectral_feature_min = 0, 0, 0
        for name, params in self.state_dict().items():
            if 'dct_weight' in name:
                x_pooled_spectral = x_pooled * params
                multi_spectral_feature_avg += self.average_channel_pooling(x_pooled_spectral)
                multi_spectral_feature_max += self.max_channel_pooling(x_pooled_spectral)
                multi_spectral_feature_min += -self.max_channel_pooling(-x_pooled_spectral)
        multi_spectral_feature_avg = multi_spectral_feature_avg / self.num_freq
        multi_spectral_feature_max = multi_spectral_feature_max / self.num_freq
        multi_spectral_feature_min = multi_spectral_feature_min / self.num_freq

        multi_spectral_avg_map = self.fc(multi_spectral_feature_avg).view(batch_size, C, 1, 1)
        multi_spectral_max_map = self.fc(multi_spectral_feature_max).view(batch_size, C, 1, 1)
        multi_spectral_min_map = self.fc(multi_spectral_feature_min).view(batch_size, C, 1, 1)

        multi_spectral_attention_map = F.sigmoid(
            multi_spectral_avg_map + multi_spectral_max_map + multi_spectral_min_map)

        return x * multi_spectral_attention_map.expand_as(x)

    def get_dct_filter(self, tile_size_x, tile_size_y, mapper_x, mapper_y, in_channels):
        dct_filter = torch.zeros(in_channels, tile_size_x, tile_size_y)

        for t_x in range(tile_size_x):
            for t_y in range(tile_size_y):
                dct_filter[:, t_x, t_y] = self.build_filter(t_x, mapper_x, tile_size_x) * self.build_filter(t_y,
                                                                                                            mapper_y,
                                                                                                            tile_size_y)

        return dct_filter

    def build_filter(self, pos, freq, POS):
        result = math.cos(math.pi * freq * (pos + 0.5) / POS) / math.sqrt(POS)
        if freq == 0:
            return result
        else:
            return result * math.sqrt(2)


class EA_MF(nn.Module):
    def __init__(self, out_channel, frequency_branches=16, frequency_selection='top'):
        super(EA_MF, self).__init__()
        self.frequency_branches = frequency_branches

        self.relu = nn.ReLU(True)

        self.ea = nn.Sequential(*[
            conv_relu_bn(out_channel, out_channel, dirate=1),
            ExternalAttention(out_channel)
        ])

        c2wh = dict([(64, 64), (128, 32)])

        self.multi_frequency_branches = MultiFrequencyChannelAttention(out_channel, c2wh[out_channel],
                                                                       c2wh[out_channel], frequency_branches,
                                                                       frequency_selection)
        self.multi_frequency_branches_conv = conv_relu_bn(out_channel, out_channel, dirate=1)

    def forward(self, x):
        x = self.multi_frequency_branches_conv(self.multi_frequency_branches(self.ea(x)))

        return x


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class Refinement_Module_s(nn.Module):
    def __init__(self, out_channel):
        super(Refinement_Module_s, self).__init__()

        self.conv_1 = conv_relu_bn(out_channel, out_channel, dirate=1)
        self.ea = ExternalAttention(out_channel)
        self.conv = nn.Conv2d(out_channel, 1, 1)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU(inplace=True)

        ###
        self.sobel_x, self.sobel_y = get_sobel(out_channel, 1)
        self.channel = out_channel
        self.conv_query = nn.Sequential(conv_relu_bn(out_channel, out_channel, dirate=1))
        self.conv_key = nn.Sequential(conv_relu_bn(out_channel, out_channel, dirate=1))
        self.conv_value = nn.Sequential(conv_relu_bn(out_channel, out_channel, dirate=1))  ###

    def forward(self, g, x):
        fusion = self.conv_1(g + x)
        fusion = self.ea(fusion)
        # scale = self.sigmoid(fusion)
        # x_coarse = self.relu(x * scale)

        ###
        x_ee = run_sobel(self.sobel_x, self.sobel_y, fusion)
        fg = self.sigmoid(self.conv(x_ee))
        p = fg - .5
        fg = torch.clip(p, 0, 1)  # foreground
        cg = .5 - torch.abs(p)  # confusion area
        prob = torch.cat([fg, cg], dim=1)
        # reshape feature & prob
        b, c, h, w = x.shape
        f = x.view(b, h * w, -1)
        prob = prob.view(b, 2, h * w)

        # compute context vector
        context = torch.bmm(prob, f).permute(0, 2, 1).unsqueeze(3)  # b, 3, c

        # k q v compute
        query = self.conv_query(x).view(b, self.channel, -1).permute(0, 2, 1)
        key = self.conv_key(context).view(b, self.channel, -1)
        value = self.conv_value(context).view(b, self.channel, -1).permute(0, 2, 1)

        # compute similarity map
        sim = torch.bmm(query, key)  # b, hw, c x b, c, 2
        sim = (self.channel ** -.5) * sim
        sim = F.softmax(sim, dim=-1)

        # compute refined feature
        context = torch.bmm(sim, value).permute(0, 2, 1).contiguous().view(b, -1, h, w)
        x_refine_scale = self.sigmoid(self.conv_1(context))

        out = self.relu(x * x_refine_scale)  ###

        return out


class Refinement_Module_c(nn.Module):
    def __init__(self, out_channel):
        super(Refinement_Module_c, self).__init__()

        self.relu = nn.ReLU(inplace=True)

        self.ea_mf = EA_MF(out_channel)

    def forward(self, g, x):
        fusion = g + x
        fusion = self.ea_mf(fusion)
        scale = torch.sigmoid(fusion)
        out = self.relu(x * scale)

        return out


"""
    构造上采样基础模块    
"""


class up_conv(nn.Module):
    """
    Up Convolution Block
    """

    def __init__(self, in_ch, out_ch):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.up(x)
        return x


"""
    模型主架构
"""


class Network(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, img_size=256, dim=16, deep_supervision=True, **kwargs):
        super(Network, self).__init__()
        self.deep_supervision = deep_supervision

        # 卷积参数设置
        n1 = dim
        filters = [n1, n1 * 2, n1 * 4, n1 * 8, n1 * 16]
        num_blocks = [2, 2, 2, 2]
        block = Res_CS_block

        # 最大池化层
        self.Maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 左边特征提取卷积层
        self.Conv1 = self._make_layer(block, in_ch, filters[0])
        self.Conv2 = self._make_layer(block, filters[0], filters[1], num_blocks[0])
        self.Conv3 = self._make_layer(block, filters[1], filters[2], num_blocks[1])
        self.Conv4 = self._make_layer(block, filters[2], filters[3], num_blocks[2])
        self.Conv5 = self._make_layer(block, filters[3], filters[4], num_blocks[3])

        ### bridge conv
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.down = nn.Upsample(scale_factor=0.5, mode='bilinear', align_corners=True)
        self.RM1 = Refinement_Module_s(filters[0])
        self.RM2 = Refinement_Module_s(filters[1])
        self.RM3 = Refinement_Module_c(filters[2])
        self.RM4 = Refinement_Module_c(filters[3])
        self.ce5 = nn.Conv2d(filters[4], 1, kernel_size=1, stride=1)
        self.cd5 = nn.Conv2d(filters[3], 1, kernel_size=1, stride=1)
        self.cd4 = nn.Conv2d(filters[2], 1, kernel_size=1, stride=1)
        self.cd3 = nn.Conv2d(filters[1], 1, kernel_size=1, stride=1)  ###

        # 右边特征融合反卷积层
        self.Up5 = up_conv(filters[4], filters[3])
        self.Up_conv5 = self._make_layer(block, filters[3] * 2, filters[3], num_blocks[0])

        self.Up4 = up_conv(filters[3], filters[2])
        self.Up_conv4 = self._make_layer(block, filters[2] * 2, filters[2], num_blocks[0])

        self.Up3 = up_conv(filters[2], filters[1])
        self.Up_conv3 = self._make_layer(block, filters[1] * 2, filters[1], num_blocks[0])

        self.Up2 = up_conv(filters[1], filters[0])
        self.Up_conv2 = self._make_layer(block, filters[1], filters[0])

        self.Conv = nn.Conv2d(filters[0], out_ch, kernel_size=1, stride=1, padding=0)

    def _make_layer(self, block, input_channels, output_channels, num_blocks=1):
        layers = []
        layers.append(block(input_channels, output_channels))
        for i in range(num_blocks - 1):
            layers.append(block(output_channels, output_channels))
        return nn.Sequential(*layers)

    # 前向计算，输出一张与原图相同尺寸的图片矩阵
    def forward(self, x):
        ###
        x_size = x.size()  ###
        e1 = self.Conv1(x)
        e2 = self.Conv2(self.Maxpool1(e1))
        e3 = self.Conv3(self.Maxpool2(e2))
        e4 = self.Conv4(self.Maxpool3(e3))
        e5 = self.Conv5(self.Maxpool4(e4))

        ###
        out5 = F.interpolate(self.ce5(e5), x_size[2:], mode='bilinear', align_corners=False)  ###

        d5 = self.Up5(e5)
        d5 = torch.cat((self.RM4(g=d5, x=e4), d5), dim=1)  # 将e4特征图与d5特征图横向拼接
        d5 = self.Up_conv5(d5)

        ###
        out4 = F.interpolate(self.cd5(d5), x_size[2:], mode='bilinear', align_corners=False)  ###

        d4 = self.Up4(d5)
        d4 = torch.cat((self.RM3(g=d4, x=e3), d4), dim=1)  # 将e3特征图与d4特征图横向拼接
        d4 = self.Up_conv4(d4)

        ###
        out3 = F.interpolate(self.cd4(d4), x_size[2:], mode='bilinear', align_corners=False)  ###

        d3 = self.Up3(d4)
        d3 = torch.cat((self.RM2(g=d3, x=e2), d3), dim=1)  # 将e2特征图与d3特征图横向拼接
        d3 = self.Up_conv3(d3)

        ###
        out2 = F.interpolate(self.cd3(d3), x_size[2:], mode='bilinear', align_corners=False)  ###

        d2 = self.Up2(d3)
        d2 = torch.cat((self.RM1(g=d2, x=e1), d2), dim=1)  # 将e1特征图与d1特征图横向拼接
        d2 = self.Up_conv2(d2)

        out1 = self.Conv(d2)

        return [out5, out4, out3, out2, out1]


if __name__ == '__main__':
    model = Network(img_size=256, dim=16)
