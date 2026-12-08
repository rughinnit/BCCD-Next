#!/usr/bin/env python3
"""Build the Project 25/26 model variants and their trainers."""
import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel, load_checkpoint

from modules import ASFFDetect, DensityDetectionModel

VARIANTS = ("baseline", "fixed", "adaptive", "density")


def build(variant, nc=3, weights=None, density_weights=None):
    """Return a DetectionModel (or a density wrapper) for the given variant."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")

    base = DetectionModel("yolov8n.yaml", nc=nc, ch=3, verbose=False)
    if weights is not None:
        if isinstance(weights, str):
            weights, _ = load_checkpoint(weights)
        base.load(weights)

    if variant == "density":
        model = DensityDetectionModel("yolov8n.yaml", nc=nc, ch=3, verbose=False)
        if weights is not None:
            if isinstance(weights, str):
                weights, _ = load_checkpoint(weights)
            model.load(weights)
        model.add_density(density_weights)
        return model
    if variant in ("fixed", "adaptive"):
        base.model[-1] = ASFFDetect(base.model[-1], mode=variant)
    return base


def make_trainer(variant, density_weights=None):
    """Return a DetectionTrainer subclass that builds the requested variant."""

    class VariantTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            w = weights if weights is not None else "yolov8n.pt"
            model = build(
                variant, nc=self.data["nc"], weights=w,
                density_weights=density_weights,
            )
            model.args = self.args
            return model

    return VariantTrainer
