"""SimVP-v2 (gSTA translator), vendored from OpenSTL (D-22).

Source: https://github.com/chengtan9907/OpenSTL, branch OpenSTL-Lightning, files openstl/models/simvp_model.py,
openstl/modules/simvp_modules.py and openstl/modules/layers/van.py. Copyright the OpenSTL authors, Apache
License 2.0 (http://www.apache.org/licenses/LICENSE-2.0). The classes below are copied with these changes:

1. One-shot T_in -> T_out (9 -> 20 here): the last translator block outputs T_out * hid_S channels instead of
   T_in * hid_S (`MidMetaNet(channel_out=...)`), and the decoder's skip connection is the encoder feature of
   the LAST input frame, repeated for every output frame. With T_out == T_in and the per-frame skip this is
   the original model. OpenSTL itself rolls out autoregressively when the lengths differ.
2. Only the gSTA translator is kept (the other `model_type`s are not used here).
3. timm's DropPath / trunc_normal_ are replaced by the minimal equivalents below (timm is not installed on
   the GPU host; torch.nn.init.trunc_normal_ has the same semantics).
4. Optional activation checkpointing of the full-resolution encoder and decoder (`grad_checkpoint`), in chunks of
   CKPT_FRAMES frames: both act on each frame alone (GroupNorm per sample), so the chunks give the same result.
   Forecasts (no gradient) always run them in these chunks, for every model.
5. Optional 1x1 projection of the T_in encoded frames to t_mid frames before the translator (`t_mid`).
6. `forward(return_features=True)` also returns the last decoder features (B4's exceedance head).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.init import trunc_normal_
from torch.utils.checkpoint import checkpoint

# frames per chunk: the backward pass recomputes one chunk at a time, so its peak holds one chunk's activations, not
# all B x T frames' (27/10: B3/B4 ran out of 12 GB at batch 2 with the encoder and decoder each checkpointed whole,
# since recomputing the 40-frame decoder needs as much memory as not checkpointing it). Forecasts on the 512² grid
# run in the same chunks, without checkpointing, for every model (the 20-frame decoder at 512² did not fit next to
# B3's training state, nor in a 6 GB GPU for B1).
CKPT_FRAMES = 8


def _film_map(f: torch.Tensor, hid: torch.Tensor) -> torch.Tensor:
    """A FiLM term for the translator output hid (B, C, h, w): channel-wise (B, C), or per pixel (B, C, h', w')
    resized to (h, w) (C-film, D-59)."""
    if f.dim() == 2:
        return f[:, :, None, None].to(hid.dtype)
    if f.shape[-2:] != hid.shape[-2:]:
        f = nn.functional.interpolate(f.float(), size=hid.shape[-2:], mode="bilinear", align_corners=False)
    return f.to(hid.dtype)


def _chunked(fn, *frames: torch.Tensor, extra: tuple = (), ckpt: bool = True) -> tuple[torch.Tensor, ...]:
    """fn over the leading (frame) axis in chunks, checkpointed when ckpt; fn returns a tuple of per-frame tensors."""
    outs = [checkpoint(fn, *(f[i:i + CKPT_FRAMES] for f in frames), *extra, use_reentrant=False) if ckpt
            else fn(*(f[i:i + CKPT_FRAMES] for f in frames), *extra)
            for i in range(0, frames[0].shape[0], CKPT_FRAMES)]
    return tuple(torch.cat(parts) for parts in zip(*outs, strict=True))


class DropPath(nn.Module):
    """Stochastic depth per sample (as timm.layers.DropPath)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1 - self.drop_prob
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


def _init_conv_fan_out(m):  # GASubBlock / MixMlp init of OpenSTL
    if isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
        m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            m.bias.data.zero_()


class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, dilation=1,
                 upsampling=False, act_norm=False, act_inplace=True):
        super().__init__()
        self.act_norm = act_norm
        if upsampling is True:
            self.conv = nn.Sequential(nn.Conv2d(in_channels, out_channels * 4, kernel_size=kernel_size, stride=1,
                                                padding=padding, dilation=dilation), nn.PixelShuffle(2))
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride,
                                  padding=padding, dilation=dilation)
        self.norm = nn.GroupNorm(2, out_channels)
        self.act = nn.SiLU(inplace=act_inplace)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=0.02)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        y = self.conv(x)
        if self.act_norm:
            y = self.act(self.norm(y))
        return y


class ConvSC(nn.Module):
    def __init__(self, c_in, c_out, kernel_size=3, downsampling=False, upsampling=False, act_norm=True,
                 act_inplace=True):
        super().__init__()
        stride = 2 if downsampling is True else 1
        padding = (kernel_size - stride + 1) // 2
        self.conv = BasicConv2d(c_in, c_out, kernel_size=kernel_size, stride=stride, upsampling=upsampling,
                                padding=padding, act_norm=act_norm, act_inplace=act_inplace)

    def forward(self, x):
        return self.conv(x)


class AttentionModule(nn.Module):
    """Large Kernel Attention for SimVP."""

    def __init__(self, dim, kernel_size, dilation=3):
        super().__init__()
        d_k = 2 * dilation - 1
        d_p = (d_k - 1) // 2
        dd_k = kernel_size // dilation + ((kernel_size // dilation) % 2 - 1)
        dd_p = dilation * (dd_k - 1) // 2
        self.conv0 = nn.Conv2d(dim, dim, d_k, padding=d_p, groups=dim)
        self.conv_spatial = nn.Conv2d(dim, dim, dd_k, stride=1, padding=dd_p, groups=dim, dilation=dilation)
        self.conv1 = nn.Conv2d(dim, 2 * dim, 1)

    def forward(self, x):
        attn = self.conv_spatial(self.conv0(x))
        f_x, g_x = torch.split(self.conv1(attn), attn.shape[1], dim=1)
        return torch.sigmoid(g_x) * f_x


class SpatialAttention(nn.Module):
    def __init__(self, d_model, kernel_size=21, attn_shortcut=True):
        super().__init__()
        self.proj_1 = nn.Conv2d(d_model, d_model, 1)
        self.activation = nn.GELU()
        self.spatial_gating_unit = AttentionModule(d_model, kernel_size)
        self.proj_2 = nn.Conv2d(d_model, d_model, 1)
        self.attn_shortcut = attn_shortcut

    def forward(self, x):
        shortcut = x.clone() if self.attn_shortcut else None
        x = self.proj_2(self.spatial_gating_unit(self.activation(self.proj_1(x))))
        return x + shortcut if self.attn_shortcut else x


class DWConv(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x):
        return self.dwconv(x)


class MixMlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)
        self.apply(_init_conv_fan_out)

    def forward(self, x):
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


class GASubBlock(nn.Module):
    """A gSTA block for SimVP."""

    def __init__(self, dim, kernel_size=21, mlp_ratio=4.0, drop=0.0, drop_path=0.1, init_value=1e-2,
                 act_layer=nn.GELU):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim)
        self.attn = SpatialAttention(dim, kernel_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.BatchNorm2d(dim)
        self.mlp = MixMlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        self.layer_scale_1 = nn.Parameter(init_value * torch.ones(dim), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(init_value * torch.ones(dim), requires_grad=True)
        self.apply(_init_conv_fan_out)

    def forward(self, x):
        x = x + self.drop_path(self.layer_scale_1[:, None, None] * self.attn(self.norm1(x)))
        return x + self.drop_path(self.layer_scale_2[:, None, None] * self.mlp(self.norm2(x)))


class MetaBlock(nn.Module):
    def __init__(self, in_channels, out_channels, mlp_ratio=8.0, drop=0.0, drop_path=0.0):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.block = GASubBlock(in_channels, kernel_size=21, mlp_ratio=mlp_ratio, drop=drop, drop_path=drop_path)
        if in_channels != out_channels:
            self.reduction = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        z = self.block(x)
        return z if self.in_channels == self.out_channels else self.reduction(z)


class MidMetaNet(nn.Module):
    """The gSTA translator; `channel_out` (change 1) defaults to `channel_in` as in OpenSTL."""

    def __init__(self, channel_in, channel_hid, n2, mlp_ratio=4.0, drop=0.0, drop_path=0.1, channel_out=None):
        super().__init__()
        assert n2 >= 2 and mlp_ratio > 1
        channel_out = channel_out or channel_in
        dpr = [x.item() for x in torch.linspace(1e-2, drop_path, n2)]
        layers = [MetaBlock(channel_in, channel_hid, mlp_ratio, drop, drop_path=dpr[0])]
        layers += [MetaBlock(channel_hid, channel_hid, mlp_ratio, drop, drop_path=dpr[i]) for i in range(1, n2 - 1)]
        layers.append(MetaBlock(channel_hid, channel_out, mlp_ratio, drop, drop_path=drop_path))
        self.enc = nn.Sequential(*layers)

    def forward(self, x):  # (B, T*C, H, W) -> (B, channel_out, H, W)
        return self.enc(x)


def sampling_generator(n, reverse=False):
    samplings = [False, True] * (n // 2)
    return list(reversed(samplings[:n])) if reverse else samplings[:n]


class Encoder(nn.Module):
    def __init__(self, c_in, c_hid, n_s, spatio_kernel, act_inplace=True):
        super().__init__()
        s = sampling_generator(n_s)
        self.enc = nn.Sequential(
            ConvSC(c_in, c_hid, spatio_kernel, downsampling=s[0], act_inplace=act_inplace),
            *[ConvSC(c_hid, c_hid, spatio_kernel, downsampling=d, act_inplace=act_inplace) for d in s[1:]])

    def forward(self, x):
        enc1 = self.enc[0](x)
        latent = enc1
        for layer in self.enc[1:]:
            latent = layer(latent)
        return latent, enc1


class Decoder(nn.Module):
    def __init__(self, c_hid, c_out, n_s, spatio_kernel, act_inplace=True):
        super().__init__()
        s = sampling_generator(n_s, reverse=True)
        self.dec = nn.Sequential(
            *[ConvSC(c_hid, c_hid, spatio_kernel, upsampling=u, act_inplace=act_inplace) for u in s[:-1]],
            ConvSC(c_hid, c_hid, spatio_kernel, upsampling=s[-1], act_inplace=act_inplace))
        self.readout = nn.Conv2d(c_hid, c_out, 1)

    def forward(self, hid, enc1, return_features=False):
        for layer in self.dec[:-1]:
            hid = layer(hid)
        feat = self.dec[-1](hid + enc1)
        return (self.readout(feat), feat) if return_features else self.readout(feat)


class SimVP(nn.Module):
    """(B, t_in, C, H, W) -> (B, t_out, C, H, W); H, W divisible by 2**(n_s/2)."""

    def __init__(self, t_in=9, t_out=20, c_in=1, hid_s=64, hid_t=256, n_s=4, n_t=8, mlp_ratio=8.0, drop=0.0,
                 drop_path=0.0, spatio_kernel_enc=3, spatio_kernel_dec=3, grad_checkpoint=False, t_mid=None):
        super().__init__()
        # change 4: optional activation checkpointing of the full-resolution encoder and decoder (recomputed in
        # the backward pass): B3 encodes 29 frames instead of 9, which does not fit 12 GB at crop 256² otherwise
        self.t_in, self.t_out, self.grad_checkpoint = t_in, t_out, grad_checkpoint
        self.enc = Encoder(c_in, hid_s, n_s, spatio_kernel_enc, act_inplace=False)
        self.dec = Decoder(hid_s, c_in, n_s, spatio_kernel_dec, act_inplace=False)
        # change 5: with t_mid, a 1x1 conv maps the t_in encoded frames to t_mid before the translator, whose size
        # grows with its input (29 frames instead of 9: 80 M instead of 17 M parameters); B3/B4/C use t_mid = 9 to
        # keep B0's translator, so the ablation changes the inputs, not the capacity
        self.proj = nn.Conv2d(t_in * hid_s, t_mid * hid_s, 1) if t_mid and t_mid != t_in else None
        self.hid = MidMetaNet((t_mid or t_in) * hid_s, hid_t, n_t, mlp_ratio=mlp_ratio, drop=drop,
                              drop_path=drop_path, channel_out=t_out * hid_s)

    def forward(self, x, return_features=False, film=None):
        """With return_features, also the last decoder layer before the readout: (B, t_out, hid_s, H, W), the
        input of B4's exceedance head (D-34). film = (gamma, beta), each (B, t_out·hid_s): the translator's output
        becomes hid·(1 + gamma) + beta, channel-wise (B4-ctx's time context, D-50), or each (B, t_out·hid_s, h', w'):
        per pixel, resized to the translator's grid (C-film's velocity, D-59); None leaves SimVP unchanged."""
        b, t, c, h, w = x.shape
        # frame chunks: B3/B4 always (checkpointed while training); every model when forecasting, which needs no
        # gradient (28/10: B1's 20-frame decoder at 512² spilled out of a 6 GB GPU into shared memory, ~7x slower)
        training = self.training and torch.is_grad_enabled()
        chunk = self.grad_checkpoint or not training
        ckpt = self.grad_checkpoint and training
        enc_in = x.reshape(b * t, c, h, w)
        embed, skip = _chunked(self.enc, enc_in, ckpt=ckpt) if chunk else self.enc(enc_in)
        _, c_, h_, w_ = embed.shape
        z = embed.reshape(b, t * c_, h_, w_)
        hid = self.hid(z if self.proj is None else self.proj(z))
        if film is not None:
            gamma, beta = (_film_map(f, hid) for f in film)
            hid = hid * (1 + gamma) + beta
        hid = hid.reshape(b * self.t_out, c_, h_, w_)
        skip_last = skip.reshape(b, t, *skip.shape[1:])[:, -1]  # change 1: last input frame's skip
        skip_out = skip_last[:, None].expand(b, self.t_out, *skip_last.shape[1:]).reshape(b * self.t_out,
                                                                                            *skip_last.shape[1:])
        if chunk:
            out, feat = _chunked(self.dec, hid, skip_out, extra=(True,), ckpt=ckpt)
        else:
            out, feat = self.dec(hid, skip_out, return_features=True)
        if not return_features:
            return out.reshape(b, self.t_out, c, h, w)
        return out.reshape(b, self.t_out, c, h, w), feat.reshape(b, self.t_out, *feat.shape[1:])
