"""Our networks: a U-Net decoder on a pretrained encoder, with one of two kinds of output.

* ``DirectNet`` predicts the fascicle orientation at every pixel and, for every image column, a probability distribution of
  the row in which the inner edge of the upper and of the lower aponeurosis lies.
* ``SegmentationNet`` predicts three masks: upper aponeurosis, lower aponeurosis and fascicles.

Both can be extended by two kinds of global context, because locally an aponeurosis looks like any other bright band:
self-attention on the coarsest feature map (``ContextBlock``) and a few global tokens that are read from and written back
to early feature maps (``GlobalTokens``). The names of the modules are those of the stored weights.
"""

import math
import os
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------------------------- building blocks
def _interpolation_matrix(n_in, n_out, device, dtype):
    """(n_out, n_in) weights of linear interpolation along one axis, as ``F.interpolate`` with ``align_corners=False``."""
    source = ((torch.arange(n_out, dtype=torch.float64) + 0.5) * (n_in / n_out) - 0.5).clamp(min=0.0)
    low = source.floor().long().clamp(max=n_in - 1)
    high = (low + 1).clamp(max=n_in - 1)
    fraction = source - low.double()
    m = torch.zeros(n_out, n_in, dtype=torch.float64)
    m[torch.arange(n_out), low] += 1 - fraction
    m[torch.arange(n_out), high] += fraction
    return m.to(device=device, dtype=dtype)


def resize(x, size):
    """Bilinear resize as two matrix products. Unlike that of ``F.interpolate``, its gradient in the training is reproducible on the GPU."""
    rows = _interpolation_matrix(x.shape[2], size[0], x.device, x.dtype)
    cols = _interpolation_matrix(x.shape[3], size[1], x.device, x.dtype)
    return torch.einsum("ph,bchw,qw->bcpq", rows, x, cols)


class ConvBlock(nn.Module):
    """3 x 3 convolution, batch normalisation, activation."""

    def __init__(self, in_channels, out_channels, activation):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), activation)

    def forward(self, x):
        return self.conv(x)


class DoubleConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block1 = ConvBlock(in_channels, out_channels, nn.ReLU(inplace=True))
        self.block2 = ConvBlock(out_channels, out_channels, nn.ReLU(inplace=True))

    def forward(self, x):
        return self.block2(self.block1(x))


class Head(nn.Module):
    """One convolution block and a 1 x 1 convolution to the output channels."""

    def __init__(self, in_channels, out_channels, hidden=32):
        super().__init__()
        self.net = nn.Sequential(ConvBlock(in_channels, hidden, nn.GELU()), nn.Conv2d(hidden, out_channels, 1))

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------------------------- global context
def _position_encoding(height, width, dim, device):
    """(height * width, dim) sine / cosine encoding of the pixel position."""
    frequency = 1.0 / (10000 ** (torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4)))
    y, x = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32),
                          torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
    ay, ax = y.reshape(-1, 1) * frequency, x.reshape(-1, 1) * frequency
    return torch.cat([ay.sin(), ay.cos(), ax.sin(), ax.cos()], dim=1)


class ContextBlock(nn.Module):
    """Transformer layers on a feature map. The output projection starts at zero, so the block starts as the identity."""

    def __init__(self, channels, n_layers, dim=256, heads=8):
        super().__init__()
        self.dim = dim
        self.proj_in = nn.Conv2d(channels, dim, 1)
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=2 * dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.proj_out = nn.Conv2d(dim, channels, 1)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x):
        b, _, h, w = x.shape
        tokens = self.proj_in(x).flatten(2).transpose(1, 2)
        tokens = tokens + _position_encoding(h, w, self.dim, x.device).to(tokens.dtype)
        tokens = self.norm(self.encoder(tokens))
        return x + self.proj_out(tokens.transpose(1, 2).reshape(b, self.dim, h, w))


class FourierPosition(nn.Module):
    """Linear map of Fourier features of (x, y) coordinates."""

    def __init__(self, dim, n_frequencies=8):
        super().__init__()
        self.register_buffer("freq", (2.0 ** torch.arange(n_frequencies)) * math.pi / 2, persistent=False)
        self.lin = nn.Linear(4 * n_frequencies + 2, dim)

    def forward(self, position):
        a = position.unsqueeze(-1) * self.freq
        features = torch.cat([a.sin(), a.cos()], dim=-1).flatten(-2)
        return self.lin(torch.cat([features, position], dim=-1))


class GlobalTokens(nn.Module):
    """A few learned queries collect global tokens from the feature map, and every pixel then reads from these tokens.

    Each token also has a position, the attention-weighted mean of the pixel positions it was collected from. When a pixel
    reads a token it sees its own position relative to the token, for example "above the token on the lower aponeurosis".
    The output projection starts at zero, so the block starts as the identity.
    """

    def __init__(self, channels, n_tokens=8, dim=64):
        super().__init__()
        self.dim = dim
        self.queries = nn.Parameter(torch.randn(n_tokens, dim) / math.sqrt(dim))
        self.key = nn.Conv2d(channels, dim, 1)
        self.val = nn.Conv2d(channels, dim, 1)
        self.abs_pos = FourierPosition(dim)
        self.pix_q = nn.Conv2d(channels, dim, 1)
        self.rel_pos = FourierPosition(dim)
        self.tok_k = nn.Linear(dim, dim)
        self.tok_v = nn.Linear(dim, dim)
        self.out = nn.Conv2d(dim, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        b, _, h, w = x.shape
        features = x.float()
        ys, xs = torch.linspace(-1, 1, h, device=x.device), torch.linspace(-1, 1, w, device=x.device)
        position = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), dim=-1).reshape(-1, 2)
        scale = math.sqrt(self.dim)
        with torch.autocast(device_type="cuda", enabled=False):  # the softmax needs full precision
            # collect: each token attends over all pixels
            key = self.key(features).flatten(2) + self.abs_pos(position).T.unsqueeze(0)
            attention = torch.softmax(torch.einsum("kd,bdn->bkn", self.queries, key) / scale, dim=-1)
            tokens = torch.einsum("bkn,bdn->bkd", attention, self.val(features).flatten(2))
            centre = torch.einsum("bkn,nc->bkc", attention, position)
            # distribute: each pixel attends over all tokens
            relative = self.rel_pos(position.view(1, 1, -1, 2) - centre.unsqueeze(2))
            token_key = self.tok_k(tokens).unsqueeze(2) + relative
            attention = torch.softmax(torch.einsum("bdn,bknd->bkn", self.pix_q(features).flatten(2), token_key) / scale, dim=1)
            message = torch.einsum("bkn,bknd->bdn", attention, self.tok_v(tokens).unsqueeze(2) + relative)
        return x + self.out(message.view(b, self.dim, h, w).to(x.dtype))


# ---------------------------------------------------------------------------------------------- backbone
def _create_encoder(name, pretrained):
    """Encoder from timm. If the folder in the environment variable ENCODER_DIR contains ``<name>.pth``, the pretrained
    weights are read from there instead of the internet (used by the training notebooks)."""
    local = Path(os.environ.get("ENCODER_DIR", "")) / f"{name}.pth"
    use_local = pretrained and "ENCODER_DIR" in os.environ and local.exists()
    encoder = timm.create_model(name, pretrained=pretrained and not use_local, features_only=True, in_chans=1)
    if use_local:
        encoder.load_state_dict(torch.load(local, map_location="cpu"))
    return encoder


class Backbone(nn.Module):
    """U-Net with a timm encoder. A small block at full resolution (``stem``) provides the first skip connection."""

    def __init__(self, encoder, pretrained, context_layers, global_tokens_at, decoder_channels, stem_channels=16):
        super().__init__()
        self.encoder = _create_encoder(encoder, pretrained)
        channels = self.encoder.feature_info.channels()
        self.ctx = ContextBlock(channels[-1], context_layers) if context_layers else nn.Identity()
        self.gt_branches = nn.ModuleList([GlobalTokens(channels[stage]) for stage in global_tokens_at])
        for stage, branch in zip(global_tokens_at, self.gt_branches):  # applied to the output of the encoder stage
            module = self.encoder.get_submodule(self.encoder.feature_info.module_name()[stage].replace(".", "_"))
            module.register_forward_hook(lambda _module, _input, output, branch=branch: branch(output))

        self.stem = DoubleConvBlock(1, stem_channels)
        skip_channels = [stem_channels] + channels[:-1]
        n = len(skip_channels)
        if decoder_channels is None:
            decoder_channels = [max(16, min(256, channels[-1] // 2 ** (i + 1))) for i in range(n - 1)] + [stem_channels]
        self.decoder_blocks = nn.ModuleList()
        previous = channels[-1]
        for skip, out in zip(reversed(skip_channels), decoder_channels):
            self.decoder_blocks.append(DoubleConvBlock(previous + skip, out))
            previous = out
        self.out_channels = decoder_channels[-1]
        self.aux_channels = list(decoder_channels[:-1])

    def forward(self, x):
        """Image in [-1, 1] -> (features at full resolution, features of the earlier decoder blocks)."""
        features = self.encoder((x + 1) / 2 * (1 / 0.226) - 0.449 / 0.226)  # ImageNet mean and standard deviation for one grey channel
        skips = [self.stem(x)] + features[:-1]
        current = self.ctx(features[-1])
        outputs = []
        for block, skip in zip(self.decoder_blocks, reversed(skips)):
            current = block(torch.cat([resize(current, skip.shape[2:]), skip], dim=1))
            outputs.append(current)
        return current, outputs[:-1]


# ---------------------------------------------------------------------------------------------- complete networks
def orientation_from_raw(raw):
    """Three raw channels -> (cos 2a, sin 2a) * sqrt(kappa), with the orientation a and its confidence kappa.

    The direction of the first two channels is the doubled angle 2a; kappa = softplus of the third, shifted to 1 at zero.
    """
    raw = raw.float()
    kappa = F.softplus(raw[:, 2:3] + math.log(math.expm1(1.0)))
    direction = raw[:, :2] * torch.rsqrt((raw[:, :2] ** 2).sum(1, keepdim=True) + 1e-6)
    return direction * torch.sqrt(kappa)


def aponeurosis_maps(logits):
    """Row logits (B, 2, H, W) -> for every pixel the probabilities that each edge lies above it, and its relative depth."""
    p = torch.softmax(logits.float(), dim=2)
    rows = torch.arange(p.shape[2], device=p.device, dtype=torch.float32).view(1, 1, -1, 1)
    mean = (p * rows).sum(2, keepdim=True)
    depth = (rows - mean[:, :1]) / (mean[:, 1:] - mean[:, :1]).abs().clamp(min=8.0)
    return torch.cat([torch.cumsum(p, dim=2), depth.clamp(-1.0, 2.0)], dim=1)


class DirectNet(nn.Module):
    """Output: ``uv`` (B, 2, H, W), see ``orientation_from_raw``, and ``apo`` (B, 2, H, W), logits over the rows of each column.

    With ``condition_on_aponeuroses`` the orientation head also receives ``aponeurosis_maps``. In training mode the output
    contains ``aux``, the same predictions from the earlier decoder blocks (deep supervision).
    """

    def __init__(self, backbone, condition_on_aponeuroses):
        super().__init__()
        self.backbone = backbone
        self.condition_on_aponeuroses = condition_on_aponeuroses
        self.orient_head = Head(backbone.out_channels + (3 if condition_on_aponeuroses else 0), 3)
        self.apo_head = Head(backbone.out_channels, 2)
        self.aux_heads = nn.ModuleList([nn.Conv2d(c, 5, 1) for c in backbone.aux_channels])

    def forward(self, x):
        features, aux_features = self.backbone(x)
        apo = self.apo_head(features)
        if self.condition_on_aponeuroses:
            features = torch.cat([features, aponeurosis_maps(apo.detach()).to(features.dtype)], dim=1)
        out = {"uv": orientation_from_raw(self.orient_head(features)), "apo": apo}
        if self.training:
            raw = [resize(head(f), x.shape[2:]) for head, f in zip(self.aux_heads, aux_features)]
            out["aux"] = [{"uv": orientation_from_raw(r[:, :3]), "apo": r[:, 3:]} for r in raw]
        return out


class SegmentationNet(nn.Module):
    """Output: ``seg`` (B, 3, H, W), independent logits of upper aponeurosis, lower aponeurosis and fascicles."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.seg_head = Head(backbone.out_channels, 3)
        with torch.no_grad():  # start of the training near the typical area fractions
            self.seg_head.net[-1].bias.copy_(torch.tensor((-2.0, -2.0, -4.0)))
        self.aux_heads = nn.ModuleList([nn.Conv2d(c, 3, 1) for c in backbone.aux_channels])

    def forward(self, x):
        features, aux_features = self.backbone(x)
        out = {"seg": self.seg_head(features)}
        if self.training:
            out["aux"] = [{"seg": resize(head(f), x.shape[2:])} for head, f in zip(self.aux_heads, aux_features)]
        return out


def build_network(config, pretrained=False):
    """Network from an entry of ``settings.ARCHITECTURES``."""
    backbone = Backbone(config["encoder"], pretrained, config.get("context_layers", 0), config.get("global_tokens_at", ()),
                        config.get("decoder_channels"))
    if config["task"] == "segmentation":
        return SegmentationNet(backbone)
    return DirectNet(backbone, config.get("condition_on_aponeuroses", False))
