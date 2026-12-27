"""ESVT-GAN networks.

* ``EdgeEnhancementModule``: fixed 3D Sobel (z, y, x) and Laplacian filters on every input channel, followed
  by a learned convolution; fused with network features by concatenation and a 1×1×1 convolution.
* ``LCABlock``: lightweight convolutional-attention decoder block (transposed-conv upsampling, depthwise-
  separable convolutions, channel and spatial attention).
* ``SwinEdgeNet``: Swin-Transformer encoder (MONAI) + EEM + LCA decoder. Used as the Phase I generator and,
  optionally, as a Phase II segmentation backbone.
* ``PatchDiscriminator3D``: conditional 3D PatchGAN used only to train Phase I.
* ``build_segmenter``: Phase II network (3D U-Net or SwinEdgeNet) with a nested, sigmoid or softmax head.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from esvt_extensions.nested import nested_probs


# ----------------------------------------------------------------------------------- building blocks
def _norm(ch):
    return nn.InstanceNorm3d(ch, affine=True)


class ConvBlock(nn.Module):
    """Two 3×3×3 convolutions with instance norm, LeakyReLU and a residual connection."""

    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1, bias=False), _norm(cout), nn.LeakyReLU(0.01, True),
                                  nn.Conv3d(cout, cout, 3, padding=1, bias=False), _norm(cout))
        self.skip = nn.Identity() if cin == cout else nn.Conv3d(cin, cout, 1, bias=False)
        self.act = nn.LeakyReLU(0.01, True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class DSConv(nn.Module):
    """Depthwise-separable 3×3×3 convolution + instance norm + LeakyReLU."""

    def __init__(self, cin, cout):
        super().__init__()
        self.dw = nn.Conv3d(cin, cin, 3, padding=1, groups=cin, bias=False)
        self.pw = nn.Conv3d(cin, cout, 1, bias=False)
        self.norm, self.act = _norm(cout), nn.LeakyReLU(0.01, True)

    def forward(self, x):
        return self.act(self.norm(self.pw(self.dw(x))))


class ChannelAttention(nn.Module):
    def __init__(self, ch, reduction=4):
        super().__init__()
        hid = max(ch // reduction, 4)
        self.fc = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Conv3d(ch, hid, 1), nn.ReLU(True), nn.Conv3d(hid, ch, 1),
                                nn.Sigmoid())

    def forward(self, x):
        return x * self.fc(x)


class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv = nn.Conv3d(2, 1, k, padding=k // 2)

    def forward(self, x):
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.conv(s))


class LCABlock(nn.Module):
    """Upsample ×2, concatenate the skip, two depthwise-separable convolutions, channel + spatial attention."""

    def __init__(self, cin, cskip, cout, dropout=0.0):
        super().__init__()
        self.up = nn.ConvTranspose3d(cin, cout, 2, stride=2)
        self.conv = nn.Sequential(DSConv(cout + cskip, cout), DSConv(cout, cout))
        self.ca, self.sa = ChannelAttention(cout), SpatialAttention()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        return self.drop(self.sa(self.ca(self.conv(torch.cat([x, skip], 1)))))


def edge_kernels() -> torch.Tensor:
    """(4, 1, 3, 3, 3): Sobel derivative along z, y, x and the 3D 6-neighbour Laplacian."""
    d = torch.tensor([-1.0, 0.0, 1.0])
    s = torch.tensor([1.0, 2.0, 1.0])
    kz = d[:, None, None] * s[None, :, None] * s[None, None, :]
    ky = s[:, None, None] * d[None, :, None] * s[None, None, :]
    kx = s[:, None, None] * s[None, :, None] * d[None, None, :]
    lap = torch.zeros(3, 3, 3)
    lap[1, 1, 1] = -6.0
    for a, b, c in ((0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2)):
        lap[a, b, c] = 1.0
    return torch.stack([kz, ky, kx, lap])[:, None]


class EdgeEnhancementModule(nn.Module):
    """Fixed Sobel/Laplacian responses of each input channel -> learned edge features (full resolution)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.register_buffer("kernels", edge_kernels(), persistent=False)
        self.proj = ConvBlock(4 * in_ch, out_ch)

    def responses(self, x):
        b, c = x.shape[:2]
        r = F.conv3d(F.pad(x.reshape(b * c, 1, *x.shape[2:]), (1,) * 6, mode="replicate"), self.kernels.to(x.dtype))
        return r.reshape(b, 4 * c, *x.shape[2:])

    def forward(self, x):
        return self.proj(self.responses(x))


# ------------------------------------------------------------------------------------- Swin + EEM + LCA
class SwinEdgeNet(nn.Module):
    """Swin-Transformer encoder (4 stages, patch 2, window w), Edge-Enhancement Module and LCA decoder.

    Input spatial size must be divisible by 32.
    """

    def __init__(self, in_ch, out_ch, embed_dim=24, depths=(2, 2, 2, 2), num_heads=(3, 6, 12, 24), window=7,
                 use_eem=True, edge_channels=16, dropout=0.0, grad_checkpoint=False):
        super().__init__()
        from monai.networks.nets.swin_unetr import SwinTransformer
        e = embed_dim
        self.swin = SwinTransformer(in_chans=in_ch, embed_dim=e, window_size=(window,) * 3, patch_size=(2, 2, 2),
                                    depths=tuple(depths), num_heads=tuple(num_heads), spatial_dims=3,
                                    use_checkpoint=grad_checkpoint)
        self.stem = ConvBlock(in_ch, e)
        self.dec4 = LCABlock(16 * e, 8 * e, 8 * e, dropout)
        self.dec3 = LCABlock(8 * e, 4 * e, 4 * e, dropout)
        self.dec2 = LCABlock(4 * e, 2 * e, 2 * e, dropout)
        self.dec1 = LCABlock(2 * e, e, e, dropout)
        self.dec0 = LCABlock(e, e, e, dropout)
        self.use_eem = use_eem
        if use_eem:
            self.eem = EdgeEnhancementModule(in_ch, edge_channels)
            self.fuse0 = nn.Conv3d(e + edge_channels, e, 1)       # full resolution
            self.fuse1 = nn.Conv3d(e + edge_channels, e, 1)       # 1/2 resolution
        self.out = nn.Conv3d(e, out_ch, 1)

    def forward(self, x):
        h = self.swin(x, normalize=True)          # [e @ 1/2, 2e @ 1/4, 4e @ 1/8, 8e @ 1/16, 16e @ 1/32]
        s0, s1 = self.stem(x), h[0]
        if self.use_eem:
            edges = self.eem(x)
            s0 = self.fuse0(torch.cat([s0, edges], 1))
            s1 = self.fuse1(torch.cat([s1, F.avg_pool3d(edges, 2)], 1))
        d = self.dec4(h[4], h[3])
        d = self.dec3(d, h[2])
        d = self.dec2(d, h[1])
        d = self.dec1(d, s1)
        d = self.dec0(d, s0)
        return self.out(d)


def build_generator(c1: dict, n_mod: int = 4) -> SwinEdgeNet:
    """Phase I generator: (2C + 1)-channel conditioning -> C completed sequences."""
    return SwinEdgeNet(2 * n_mod + 1, n_mod, c1["embed_dim"], c1["depths"], c1["num_heads"], c1["window"],
                       c1["use_eem"], c1["edge_channels"], 0.0, c1["grad_checkpoint"])


class PatchDiscriminator3D(nn.Module):
    """Conditional 3D PatchGAN: judges (conditioning, volume) pairs patch by patch."""

    def __init__(self, in_ch, base=32, n_layers=3):
        super().__init__()
        layers = [nn.Conv3d(in_ch, base, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        ch = base
        for i in range(1, n_layers + 1):
            nxt = base * min(2 ** i, 8)
            stride = 2 if i < n_layers else 1
            layers += [nn.Conv3d(ch, nxt, 4, stride, 1, bias=False), _norm(nxt), nn.LeakyReLU(0.2, True)]
            ch = nxt
        layers.append(nn.Conv3d(ch, 1, 4, 1, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, cond, x):
        return self.net(torch.cat([cond, x], 1))


def build_discriminator(c1: dict, n_mod: int = 4) -> PatchDiscriminator3D:
    return PatchDiscriminator3D(3 * n_mod + 1, c1["disc_channels"])


# --------------------------------------------------------------------------------------- Phase II
HEAD_CHANNELS = {"nested": 3, "sigmoid": 3, "softmax": 4}


class Segmenter(nn.Module):
    """Phase II network. ``forward`` returns logits; ``region_probs`` turns them into (ET, TC, WT) probabilities.

    Heads: nested (logits WT, TC|WT, ET|TC composed so that ET ⊆ TC ⊆ WT), sigmoid (independent ET, TC, WT
    logits; nesting not guaranteed), softmax (exclusive classes background, NCR, ED, ET).
    """

    def __init__(self, c2: dict, in_ch: int = 4):
        super().__init__()
        self.head = c2["head"]
        out_ch = HEAD_CHANNELS[self.head]
        if c2["arch"] == "unet":
            from monai.networks.nets import UNet
            ch = tuple(c2["channels"])
            self.backbone = UNet(spatial_dims=3, in_channels=in_ch, out_channels=out_ch, channels=ch,
                                 strides=(2,) * (len(ch) - 1), num_res_units=c2["num_res_units"], dropout=c2["dropout"])
        elif c2["arch"] == "swin":
            self.backbone = SwinEdgeNet(in_ch, out_ch, c2["embed_dim"], c2["depths"], c2["num_heads"], c2["window"],
                                        c2["use_eem"], c2["edge_channels"], c2["dropout"], c2["grad_checkpoint"])
        else:
            raise ValueError(f"unknown phase2.arch {c2['arch']!r}")

    def forward(self, x):
        return self.backbone(x)

    def region_probs(self, logits):
        return region_probs(logits, self.head)


def region_probs(logits: torch.Tensor, head: str) -> torch.Tensor:
    if head == "nested":
        return nested_probs(logits)
    if head == "sigmoid":
        return torch.sigmoid(logits)
    if head == "softmax":
        p = torch.softmax(logits, 1)
        return torch.cat([p[:, 3:4], p[:, 1:2] + p[:, 3:4], p[:, 1:4].sum(1, keepdim=True)], 1)
    raise ValueError(head)


def build_segmenter(c2: dict) -> Segmenter:
    return Segmenter(c2)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Total parameters and those that are non-zero (the effective size after pruning)."""
    total = sum(p.numel() for p in model.parameters())
    nonzero = sum(int((p != 0).sum()) for p in model.parameters())
    return {"total": total, "nonzero": nonzero}
