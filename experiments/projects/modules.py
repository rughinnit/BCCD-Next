#!/usr/bin/env python3
"""Custom modules for the two UAS projects.

Project 25: Adaptive Multi-Scale Feature Fusion (ASFF).
Project 26: Density-Aware YOLO (a frozen density estimator adds a density
channel to the detector input).

Both build on the stock Ultralytics Detect head, so the rest of the YOLO model
and the training pipeline stay unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel


class ASFF(nn.Module):
    """Adaptive multi-scale feature fusion.

    For each target level l, project every level to a common width c, resize it
    to level l, compute softmax weights with a 1x1 conv, and fuse. The output
    projection is zero-initialised, so the block starts as the identity and the
    model begins at the baseline.
    """

    def __init__(self, ch, c=64, mode="adaptive"):
        super().__init__()
        self.ch = list(ch)
        self.c = c
        self.mode = mode
        self.proj = nn.ModuleList([nn.Conv2d(ch[i], c, 1) for i in range(3)])
        self.weight = (
            nn.ModuleList([nn.Conv2d(3 * c, 3, 1) for _ in range(3)])
            if mode == "adaptive" else None
        )
        self.out = nn.ModuleList([nn.Conv2d(c, ch[i], 1) for i in range(3)])
        for conv in self.out:
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)

    def forward(self, x):
        p = [self.proj[i](x[i]) for i in range(3)]
        outs = []
        for level in range(3):
            size = x[level].shape[-2:]
            feats = [
                F.interpolate(p[i], size=size, mode="nearest") if i != level else p[i]
                for i in range(3)
            ]
            if self.mode == "adaptive":
                w = torch.softmax(self.weight[level](torch.cat(feats, 1)), dim=1)
            else:
                w = torch.full(
                    (x[level].shape[0], 3, *size),
                    1.0 / 3.0,
                    device=x[level].device,
                    dtype=x[level].dtype,
                )
            fused = sum(w[:, i:i + 1] * feats[i] for i in range(3))
            outs.append(self.out[level](fused) + x[level])
        return outs


class ASFFDetect(nn.Module):
    """Wrap the stock Detect head with an ASFF block in front of it."""

    def __init__(self, head, mode="adaptive", c=64):
        super().__init__()
        self.head = head
        self.ch = [head.cv2[i][0].conv.in_channels for i in range(len(head.cv2))]
        self.asff = ASFF(self.ch, c=c, mode=mode) if mode in ("adaptive", "fixed") else None
        self.nc = head.nc
        self.reg_max = head.reg_max
        self.no = head.no
        self.stride = head.stride
        self.end2end = getattr(head, "end2end", False)
        self.legacy = getattr(head, "legacy", False)
        # Attributes used by DetectionModel._predict_once.
        self.f = head.f
        self.i = head.i
        self.type = head.type
        self.np = getattr(head, "np", None)

    def forward(self, x):
        if self.asff is not None:
            x = self.asff(x)
        return self.head(x)


class DensityEstimator(nn.Module):
    """Small CNN that predicts a 1-channel cell-density map at 1/8 resolution."""

    def __init__(self, in_ch=3, width=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(width, width * 2, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(width * 2, width * 4, 3, 2, 1), nn.SiLU(),
            nn.Conv2d(width * 4, width * 2, 3, 1, 1), nn.SiLU(),
            nn.Conv2d(width * 2, 1, 1),
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x))


class DensityDetectionModel(DetectionModel):
    """DetectionModel whose input is RGB + a frozen density map (4 channels).

    The density estimator is pretrained and frozen. Its output is upsampled to
    the image size and concatenated with the RGB input. The first YOLO conv is
    expanded from 3 to 4 input channels.
    """

    def __init__(self, cfg="yolov8n.yaml", ch=3, nc=3, verbose=False):
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        self.density = None

    def add_density(self, density_weights=None):
        self.density = DensityEstimator()
        if density_weights:
            state = torch.load(density_weights, map_location="cpu")
            self.density.load_state_dict(state)
        for p in self.density.parameters():
            p.requires_grad = False
        self._expand_first_conv()

    def _expand_first_conv(self):
        first = self.model[0]
        old = first.conv
        new = nn.Conv2d(
            old.in_channels + 1, old.out_channels, old.kernel_size, old.stride,
            old.padding, old.dilation, old.groups, old.bias is not None,
        )
        with torch.no_grad():
            new.weight[:, :old.in_channels] = old.weight
            new.weight[:, old.in_channels:] = 0.0
            if old.bias is not None:
                new.bias.copy_(old.bias)
        first.conv = new

    def _with_density(self, img):
        if img.shape[1] != 3:
            return img
        d = self.density(img)
        d = F.interpolate(d, size=img.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([img, d], dim=1)

    def forward(self, x, *args, **kwargs):
        if getattr(self, "density", None) is None:
            return super().forward(x, *args, **kwargs)
        if isinstance(x, dict):
            batch = dict(x)
            batch["img"] = self._with_density(batch["img"])
            return super().forward(batch, *args, **kwargs)
        return super().forward(self._with_density(x), *args, **kwargs)
