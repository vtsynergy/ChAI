"""PyTorch models that match the ChAI models layer for layer (same structure,
shapes and named_parameters() order), for the throughput benchmarks and the
shared-weight loss-parity tests. Does not need torchvision."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# Vision

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=False):
        super().__init__()
        outplanes = planes * 4
        self.conv1 = nn.Conv2d(inplanes, planes, 1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, outplanes, 1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(outplanes)
        self.has_downsample = downsample
        if downsample:
            self.ds_conv = nn.Conv2d(inplanes, outplanes, 1, stride=stride, padding=0, bias=False)
            self.ds_bn = nn.BatchNorm2d(outplanes)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        idt = self.ds_bn(self.ds_conv(x)) if self.has_downsample else x
        return F.relu(out + idt)


class ResNet50(nn.Module):
    def __init__(self, num_classes=10, cifar=True):
        super().__init__()
        if cifar:
            self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        else:
            self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.cifar = cifar
        self.layer1 = self._make_layer(64, 64, 3, 1)
        self.layer2 = self._make_layer(256, 128, 4, 2)
        self.layer3 = self._make_layer(512, 256, 6, 2)
        self.layer4 = self._make_layer(1024, 512, 3, 2)
        self.fc = nn.Linear(512 * 4, num_classes)

    def _make_layer(self, inplanes, planes, blocks, stride):
        outplanes = planes * 4
        needs_ds = (stride != 1) or (inplanes != outplanes)
        layers = [Bottleneck(inplanes, planes, stride, needs_ds)]
        for _ in range(1, blocks):
            layers.append(Bottleneck(outplanes, planes, 1, False))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        if not self.cifar:
            x = F.max_pool2d(x, 3, stride=2, padding=1)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.fc(x)


class AlexNet(nn.Module):
    def __init__(self, num_classes=10, adaptive_pool_size=6, dropout_p=0.5):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 11, stride=4, padding=2)
        self.conv2 = nn.Conv2d(64, 192, 5, stride=1, padding=2)
        self.conv3 = nn.Conv2d(192, 384, 3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(384, 256, 3, stride=1, padding=1)
        self.conv5 = nn.Conv2d(256, 256, 3, stride=1, padding=1)
        self.pool_size = adaptive_pool_size
        self.fc1 = nn.Linear(256 * adaptive_pool_size * adaptive_pool_size, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, num_classes)
        self.dropout_p = dropout_p

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 3, stride=2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 3, stride=2)
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.max_pool2d(F.relu(self.conv5(x)), 3, stride=2)
        x = F.adaptive_avg_pool2d(x, (self.pool_size, self.pool_size))
        x = torch.flatten(x, 1)
        x = F.dropout(x, self.dropout_p, self.training)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, self.dropout_p, self.training)
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# RNN

class RNNLM(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_size, num_layers=1, use_gru=False):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        if use_gru:
            self.rnn = nn.GRU(emb_dim, hidden_size, num_layers, batch_first=True)
        else:
            self.rnn = nn.LSTM(emb_dim, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, idx):
        e = self.emb(idx)
        out, _ = self.rnn(e)
        return self.head(out)


# GPT

def sinusoidal_pe(max_len, d_model, device=None):
    # computed in float64 and rounded to float32, as in lib/BridgeLM.chpl, so both sides add the same table
    pe = torch.zeros(max_len, d_model)
    pos = torch.arange(0, max_len).unsqueeze(1).double()
    i = torch.arange(0, d_model).double()
    div = torch.exp(-(2 * (i // 2)) / d_model * math.log(10000.0))
    angle = pos * div
    pe[:, 0::2] = torch.sin(angle[:, 0::2]).float()
    pe[:, 1::2] = torch.cos(angle[:, 1::2]).float()
    if device is not None:
        pe = pe.to(device)
    return pe


class MHA(nn.Module):
    """Matches ChAI BridgeMultiHeadAttention: separate q/k/v/out projections,
    split into heads, F.scaled_dot_product_attention(is_causal)."""
    def __init__(self, d_model, n_head, is_causal=True):
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.is_causal = is_causal
        self.qProj = nn.Linear(d_model, d_model)
        self.kProj = nn.Linear(d_model, d_model)
        self.vProj = nn.Linear(d_model, d_model)
        self.outProj = nn.Linear(d_model, d_model)

    def _split(self, t, B, L):
        return t.reshape(B, L, self.n_head, self.d_head).transpose(1, 2)

    def forward(self, x):
        B, L, _ = x.shape
        q = self._split(self.qProj(x), B, L)
        k = self._split(self.kProj(x), B, L)
        v = self._split(self.vProj(x), B, L)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        a = a.transpose(1, 2).contiguous().reshape(B, L, self.d_model)
        return self.outProj(a)


class GPTBlock(nn.Module):
    def __init__(self, d_model, n_head, dim_ff, dropout_p=0.1):
        super().__init__()
        self.selfAttn = MHA(d_model, n_head, is_causal=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d_model)
        self.dropout_p = dropout_p

    def forward(self, x):
        a = self.selfAttn(self.norm1(x))
        a = F.dropout(a, self.dropout_p, self.training)
        x = x + a
        h = F.relu(self.linear1(self.norm2(x)))
        h = self.linear2(h)
        h = F.dropout(h, self.dropout_p, self.training)
        return x + h


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_head, num_layers, dim_ff,
                 max_len=512, dropout_p=0.1):
        super().__init__()
        self.tokEmb = nn.Embedding(vocab_size, d_model)
        self.register_buffer("posEnc", sinusoidal_pe(max_len, d_model))
        self.layers = nn.ModuleList([
            GPTBlock(d_model, n_head, dim_ff, dropout_p) for _ in range(num_layers)])
        self.finalNorm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, L = idx.shape
        x = self.tokEmb(idx) + self.posEnc[:L]
        for layer in self.layers:
            x = layer(x)
        return self.head(self.finalNorm(x))


# Zoo models
# Mirror lib/BridgeZoo.chpl exactly (bias conventions, pool sizes, block order).

_VGG_CFG = {
    "vgg11": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "vgg13": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "vgg16": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],
    "vgg19": [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],
}


class VGG(nn.Module):
    def __init__(self, variant="vgg16", num_classes=10, adaptive_pool_size=7,
                 dropout_p=0.5, use_bn=True):
        super().__init__()
        self.use_bn = use_bn
        self.pool_size = adaptive_pool_size
        self.dropout_p = dropout_p
        feats = []
        in_ch = 3
        for v in _VGG_CFG[variant]:
            if v == "M":
                feats.append(nn.MaxPool2d(2, 2))
            else:
                feats.append(nn.Conv2d(in_ch, v, 3, padding=1, bias=not use_bn))
                if use_bn:
                    feats.append(nn.BatchNorm2d(v))
                feats.append(nn.ReLU(inplace=True))
                in_ch = v
        self.features = nn.Sequential(*feats)
        self.fc1 = nn.Linear(512 * adaptive_pool_size * adaptive_pool_size, 4096)
        self.fc2 = nn.Linear(4096, 4096)
        self.fc3 = nn.Linear(4096, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (self.pool_size, self.pool_size))
        x = torch.flatten(x, 1)
        x = F.dropout(F.relu(self.fc1(x)), self.dropout_p, self.training)
        x = F.dropout(F.relu(self.fc2(x)), self.dropout_p, self.training)
        return self.fc3(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=False):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.has_downsample = downsample
        if downsample:
            self.ds_conv = nn.Conv2d(inplanes, planes, 1, stride=stride, padding=0, bias=False)
            self.ds_bn = nn.BatchNorm2d(planes)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        idt = self.ds_bn(self.ds_conv(x)) if self.has_downsample else x
        return F.relu(out + idt)


class ResNet(nn.Module):
    """Generic ResNet over BasicBlock or Bottleneck. counts = (n1,n2,n3,n4)."""
    def __init__(self, block, counts, num_classes=10, cifar=True):
        super().__init__()
        self.cifar = cifar
        self.exp = block.expansion
        if cifar:
            self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        else:
            self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.inplanes = 64
        self.layer1 = self._make(block, 64, counts[0], 1)
        self.layer2 = self._make(block, 128, counts[1], 2)
        self.layer3 = self._make(block, 256, counts[2], 2)
        self.layer4 = self._make(block, 512, counts[3], 2)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make(self, block, planes, blocks, stride):
        outplanes = planes * block.expansion
        needs_ds = (stride != 1) or (self.inplanes != outplanes)
        layers = [block(self.inplanes, planes, stride, needs_ds)]
        self.inplanes = outplanes
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, 1, False))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        if not self.cifar:
            x = F.max_pool2d(x, 3, stride=2, padding=1)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.fc(x)


class LeNet5(nn.Module):
    def __init__(self, num_classes=10, in_ch=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 6, 5, stride=1, padding=0, bias=True)
        self.conv2 = nn.Conv2d(6, 16, 5, stride=1, padding=0, bias=True)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2, 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


_RESNET_COUNTS = {"resnet18": (2, 2, 2, 2), "resnet34": (3, 4, 6, 3),
                  "resnet101": (3, 4, 23, 3), "resnet152": (3, 8, 36, 3)}


# DenseNet121 (mirrors lib/BridgeDenseNet.chpl)
class _DenseLayer(nn.Module):
    def __init__(self, in_ch, growth):
        super().__init__()
        inter = 4 * growth
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, inter, 1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(inter)
        self.conv2 = nn.Conv2d(inter, growth, 3, stride=1, padding=1, bias=False)

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        return torch.cat([x, out], dim=1)


class _Transition(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_ch)
        self.conv = nn.Conv2d(in_ch, out_ch, 1, stride=1, padding=0, bias=False)

    def forward(self, x):
        x = self.conv(F.relu(self.bn(x)))
        return F.avg_pool2d(x, 2, stride=2, padding=0)


class DenseNet121(nn.Module):
    def __init__(self, num_classes=10, cifar=True):
        super().__init__()
        self.cifar = cifar
        self.growth = 32
        self.block_cfg = [6, 12, 24, 16]
        if cifar:
            self.stemConv = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        else:
            self.stemConv = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.stemBn = nn.BatchNorm2d(64)
        self.layers = nn.ModuleList()
        self.trans = nn.ModuleList()
        in_ch = 64
        for bi, num_layers in enumerate(self.block_cfg):
            for _ in range(num_layers):
                self.layers.append(_DenseLayer(in_ch, self.growth))
                in_ch += self.growth
            if bi < len(self.block_cfg) - 1:
                out_ch = in_ch // 2
                self.trans.append(_Transition(in_ch, out_ch))
                in_ch = out_ch
        self.finalBn = nn.BatchNorm2d(in_ch)
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, x):
        x = F.relu(self.stemBn(self.stemConv(x)))
        if not self.cifar:
            x = F.max_pool2d(x, 3, stride=2, padding=1)
        li = 0
        for bi, num_layers in enumerate(self.block_cfg):
            for _ in range(num_layers):
                x = self.layers[li](x); li += 1
            if bi < len(self.block_cfg) - 1:
                x = self.trans[bi](x)
        x = F.relu(self.finalBn(x))
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.fc(x)


# SqueezeNet 1.1 (mirrors lib/BridgeSqueezeNet.chpl)
class Fire(nn.Module):
    def __init__(self, in_ch, squeeze, e1x1, e3x3):
        super().__init__()
        self.squeeze = nn.Conv2d(in_ch, squeeze, 1, stride=1, padding=0, bias=True)
        self.expand1 = nn.Conv2d(squeeze, e1x1, 1, stride=1, padding=0, bias=True)
        self.expand3 = nn.Conv2d(squeeze, e3x3, 3, stride=1, padding=1, bias=True)

    def forward(self, x):
        s = F.relu(self.squeeze(x))
        return torch.cat([F.relu(self.expand1(s)), F.relu(self.expand3(s))], dim=1)


class SqueezeNet(nn.Module):
    def __init__(self, num_classes=10, cifar=True, dropout_p=0.5):
        super().__init__()
        self.cifar = cifar
        self.dropout_p = dropout_p
        if cifar:
            self.stem_conv = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=True)
        else:
            self.stem_conv = nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=True)
        self.fires = nn.ModuleList([
            Fire(64, 16, 64, 64), Fire(128, 16, 64, 64),
            Fire(128, 32, 128, 128), Fire(256, 32, 128, 128),
            Fire(256, 48, 192, 192), Fire(384, 48, 192, 192),
            Fire(384, 64, 256, 256), Fire(512, 64, 256, 256),
        ])
        self.class_conv = nn.Conv2d(512, num_classes, 1, stride=1, padding=0, bias=True)

    def forward(self, x):
        x = F.relu(self.stem_conv(x))
        x = F.max_pool2d(x, 3, stride=2, padding=0)
        x = self.fires[0](x); x = self.fires[1](x)
        x = F.max_pool2d(x, 3, stride=2, padding=0)
        x = self.fires[2](x); x = self.fires[3](x)
        x = F.max_pool2d(x, 3, stride=2, padding=0)
        x = self.fires[4](x); x = self.fires[5](x)
        x = self.fires[6](x); x = self.fires[7](x)
        x = F.dropout(x, self.dropout_p, self.training)
        x = F.relu(self.class_conv(x))
        x = F.adaptive_avg_pool2d(x, (1, 1))
        return torch.flatten(x, 1)


# GoogLeNet / Inception-v1 main path, BN-Inception (mirrors lib/BridgeGoogLeNet.chpl)
class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, k, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class Inception(nn.Module):
    def __init__(self, in_ch, n1, n3red, n3, n5red, n5, poolproj):
        super().__init__()
        self.b1 = ConvBNReLU(in_ch, n1, 1, 1, 0)
        self.b2a = ConvBNReLU(in_ch, n3red, 1, 1, 0)
        self.b2b = ConvBNReLU(n3red, n3, 3, 1, 1)
        self.b3a = ConvBNReLU(in_ch, n5red, 1, 1, 0)
        self.b3b = ConvBNReLU(n5red, n5, 5, 1, 2)
        self.b4 = ConvBNReLU(in_ch, poolproj, 1, 1, 0)

    def forward(self, x):
        o1 = self.b1(x)
        o2 = self.b2b(self.b2a(x))
        o3 = self.b3b(self.b3a(x))
        o4 = self.b4(F.max_pool2d(x, 3, stride=1, padding=1))
        return torch.cat([o1, o2, o3, o4], dim=1)


class GoogLeNet(nn.Module):
    def __init__(self, num_classes=10, cifar=True, dropout_p=0.4):
        super().__init__()
        self.cifar = cifar
        self.has_imagenet_stem = not cifar
        self.dropout_p = dropout_p
        if cifar:
            self.stem1 = ConvBNReLU(3, 64, 3, 1, 1)
        else:
            self.stem1 = ConvBNReLU(3, 64, 7, 2, 3)
            self.stem2 = ConvBNReLU(64, 64, 1, 1, 0)
            self.stem3 = ConvBNReLU(64, 192, 3, 1, 1)
        stem_out = 64 if cifar else 192
        self.inc3a = Inception(stem_out, 64, 96, 128, 16, 32, 32)
        self.inc3b = Inception(256, 128, 128, 192, 32, 96, 64)
        self.inc4a = Inception(480, 192, 96, 208, 16, 48, 64)
        self.inc4b = Inception(512, 160, 112, 224, 24, 64, 64)
        self.inc4c = Inception(512, 128, 128, 256, 24, 64, 64)
        self.inc4d = Inception(512, 112, 144, 288, 32, 64, 64)
        self.inc4e = Inception(528, 256, 160, 320, 32, 128, 128)
        self.inc5a = Inception(832, 256, 160, 320, 32, 128, 128)
        self.inc5b = Inception(832, 384, 192, 384, 48, 128, 128)
        self.fc = nn.Linear(1024, num_classes)

    def _stem(self, x):
        x = self.stem1(x)
        if not self.has_imagenet_stem:
            return x
        x = F.max_pool2d(x, 3, stride=2, padding=1)
        x = self.stem2(x); x = self.stem3(x)
        return F.max_pool2d(x, 3, stride=2, padding=1)

    def forward(self, x):
        x = self._stem(x)
        x = self.inc3a(x); x = self.inc3b(x)
        x = F.max_pool2d(x, 3, stride=2, padding=1)
        x = self.inc4a(x); x = self.inc4b(x); x = self.inc4c(x)
        x = self.inc4d(x); x = self.inc4e(x)
        x = F.max_pool2d(x, 3, stride=2, padding=1)
        x = self.inc5a(x); x = self.inc5b(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = F.dropout(x, self.dropout_p, self.training)
        x = torch.flatten(x, 1)
        return self.fc(x)


# NiN / Network-in-Network (mirrors lib/BridgeNiN.chpl)
class NiNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k, stride, padding):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=padding, bias=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 1, stride=1, padding=0, bias=True)
        self.conv3 = nn.Conv2d(out_ch, out_ch, 1, stride=1, padding=0, bias=True)

    def forward(self, x):
        return F.relu(self.conv3(F.relu(self.conv2(F.relu(self.conv1(x))))))


class NiN(nn.Module):
    def __init__(self, num_classes=10, cifar=True, dropout_p=0.5):
        super().__init__()
        self.cifar = cifar
        self.dropout_p = dropout_p
        if cifar:
            self.blocks = nn.ModuleList([
                NiNBlock(3, 192, 5, 1, 2), NiNBlock(192, 192, 5, 1, 2),
                NiNBlock(192, num_classes, 3, 1, 1)])
        else:
            self.blocks = nn.ModuleList([
                NiNBlock(3, 96, 11, 4, 0), NiNBlock(96, 256, 5, 1, 2),
                NiNBlock(256, 384, 3, 1, 1), NiNBlock(384, num_classes, 3, 1, 1)])

    def forward(self, x):
        pool_pad = 1 if self.cifar else 0
        n = len(self.blocks)
        x = self.blocks[0](x)
        x = F.max_pool2d(x, 3, stride=2, padding=pool_pad)
        x = F.dropout(x, self.dropout_p, self.training)
        for i in range(1, n - 1):
            x = self.blocks[i](x)
            x = F.max_pool2d(x, 3, stride=2, padding=pool_pad)
            x = F.dropout(x, self.dropout_p, self.training)
        x = self.blocks[n - 1](x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        return torch.flatten(x, 1)


# MLP (mirrors lib/BridgeMLP.chpl)
class MLP(nn.Module):
    def __init__(self, in_dim, hidden=512, num_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# Pre-LN transformer encoder layer/stack (mirrors lib/BridgeLayers.chpl::
# BridgeTransformerEncoderLayer / BridgeTransformerEncoder). Reuses the module
# MHA (qProj/kProj/vProj/outProj). Used by BERT and ViT.
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_head, dim_ff, dropout_p=0.0):
        super().__init__()
        self.selfAttn = MHA(d_model, n_head, is_causal=False)
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout_p = dropout_p

    def forward(self, x):
        a = self.selfAttn(self.norm1(x))
        a = F.dropout(a, self.dropout_p, self.training)
        x = x + a
        h = F.relu(self.linear1(self.norm2(x)))
        h = self.linear2(h)
        h = F.dropout(h, self.dropout_p, self.training)
        return x + h


class TransformerEncoder(nn.Module):
    def __init__(self, d_model, n_head, num_layers, dim_ff, dropout_p=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_head, dim_ff, dropout_p) for _ in range(num_layers)])
        self.finalNorm = nn.LayerNorm(d_model)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.finalNorm(x)


# BERT: bidirectional encoder LM (mirrors lib/BridgeBERT.chpl)
class BERT(nn.Module):
    def __init__(self, vocab_size, d_model, n_head, num_layers, dim_ff,
                 max_len=512, dropout_p=0.0):
        super().__init__()
        self.tokEmb = nn.Embedding(vocab_size, d_model)
        self.register_buffer("posEnc", sinusoidal_pe(max_len, d_model))
        self.encoder = TransformerEncoder(d_model, n_head, num_layers, dim_ff, dropout_p)
        self.finalNorm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, L = idx.shape
        x = self.tokEmb(idx) + self.posEnc[:L]
        x = self.encoder(x)
        x = self.finalNorm(x)
        return self.head(x)


# ViT (mirrors lib/BridgeViT.chpl): patch-embed + encoder + global avg pool
class ViT(nn.Module):
    def __init__(self, img_size=32, patch=4, in_ch=3, d_model=192, n_head=6,
                 num_layers=6, dim_ff=384, num_classes=10):
        super().__init__()
        g = img_size // patch
        self.num_patches = g * g
        self.d_model = d_model
        self.patchConv = nn.Conv2d(in_ch, d_model, patch, stride=patch, padding=0, bias=True)
        self.pos = nn.Parameter(torch.randn(self.num_patches, d_model))
        self.encoder = TransformerEncoder(d_model, n_head, num_layers, dim_ff, dropout_p=0.0)
        self.normf = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        B = x.shape[0]
        c = self.patchConv(x)
        tokens = c.reshape(B, self.d_model, self.num_patches).transpose(1, 2).contiguous()
        x = tokens + self.pos
        x = self.encoder(x)
        x = self.normf(x)
        x = x.mean(dim=1)
        return self.head(x)


# MLP-Mixer (mirrors lib/BridgeMLPMixer.chpl)
class MixerBlock(nn.Module):
    def __init__(self, num_patches, d_model, token_hidden, channel_hidden):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(num_patches, token_hidden)
        self.fc2 = nn.Linear(token_hidden, num_patches)
        self.norm2 = nn.LayerNorm(d_model)
        self.fc3 = nn.Linear(d_model, channel_hidden)
        self.fc4 = nn.Linear(channel_hidden, d_model)

    def forward(self, x):
        t = self.norm1(x).transpose(1, 2).contiguous()
        t = F.relu(self.fc1(t))
        t = self.fc2(t).transpose(1, 2).contiguous()
        x = x + t
        c = F.relu(self.fc3(self.norm2(x)))
        return x + self.fc4(c)


class MLPMixer(nn.Module):
    def __init__(self, img_size=32, patch=4, in_ch=3, d_model=256, num_layers=8,
                 token_hidden=128, channel_hidden=512, num_classes=10):
        super().__init__()
        self.d_model = d_model
        self.num_patches = (img_size // patch) * (img_size // patch)
        self.patchConv = nn.Conv2d(in_ch, d_model, patch, stride=patch, padding=0, bias=True)
        self.blocks = nn.ModuleList([
            MixerBlock(self.num_patches, d_model, token_hidden, channel_hidden)
            for _ in range(num_layers)])
        self.normf = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        B = x.shape[0]
        x = self.patchConv(x).reshape(B, self.d_model, self.num_patches).transpose(1, 2).contiguous()
        for blk in self.blocks:
            x = blk(x)
        x = self.normf(x)
        x = x.transpose(1, 2).contiguous().reshape(B, self.d_model, self.num_patches, 1)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.head(x)


def build_model(args):
    m = args.model
    if m in _VGG_CFG:
        return VGG(m, num_classes=args.num_classes,
                   adaptive_pool_size=getattr(args, "vgg_pool", 7),
                   use_bn=bool(getattr(args, "vgg_bn", 1)))
    if m in _RESNET_COUNTS:
        block = BasicBlock if m in ("resnet18", "resnet34") else Bottleneck
        return ResNet(block, _RESNET_COUNTS[m], num_classes=args.num_classes,
                      cifar=bool(args.cifar))
    if m == "lenet5":
        return LeNet5(num_classes=args.num_classes, in_ch=3)
    if m == "densenet121":
        return DenseNet121(num_classes=args.num_classes, cifar=bool(args.cifar))
    if m == "squeezenet":
        return SqueezeNet(num_classes=args.num_classes, cifar=bool(args.cifar))
    if m == "googlenet":
        return GoogLeNet(num_classes=args.num_classes, cifar=bool(args.cifar))
    if m == "nin":
        return NiN(num_classes=args.num_classes, cifar=bool(args.cifar))
    if m == "mlp":
        in_dim = 3 * args.img_h * args.img_w
        return MLP(in_dim, 512, num_classes=args.num_classes)
    if m == "vit":
        return ViT(img_size=args.img_h, patch=4, in_ch=3, d_model=args.emb_dim,
                   n_head=args.n_head, num_layers=args.num_layers, dim_ff=args.dim_ff,
                   num_classes=args.num_classes)
    if m == "mlpmixer":
        return MLPMixer(img_size=args.img_h, patch=4, in_ch=3, d_model=args.emb_dim,
                        num_layers=args.num_layers, token_hidden=128,
                        channel_hidden=args.dim_ff, num_classes=args.num_classes)
    if m == "bert":
        return BERT(args.vocab, args.emb_dim, args.n_head, args.num_layers, args.dim_ff,
                    max_len=args.max_len, dropout_p=0.0)
    if m == "resnet50":
        return ResNet50(num_classes=args.num_classes, cifar=bool(args.cifar))
    if m == "alexnet":
        return AlexNet(num_classes=args.num_classes, adaptive_pool_size=args.alex_pool,
                       dropout_p=0.5)
    if m == "lstm":
        return RNNLM(args.vocab, args.emb_dim, args.hidden, args.num_layers, use_gru=False)
    if m == "gru":
        return RNNLM(args.vocab, args.emb_dim, args.hidden, args.num_layers, use_gru=True)
    if m == "gpt":
        return GPT(args.vocab, args.emb_dim, args.n_head, args.num_layers, args.dim_ff,
                   max_len=args.max_len, dropout_p=0.0)
    raise ValueError(f"unknown model {m}")
