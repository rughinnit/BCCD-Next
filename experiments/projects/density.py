#!/usr/bin/env python3
"""Density-map generation and training for the Density-Aware YOLO (Project 26).

The density estimator is trained separately on Gaussian maps built from the
bounding boxes, then frozen and used as a fourth input channel by the detector.
"""
import glob
import math
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from modules import DensityEstimator


def density_map(label_path, w, h, stride=8, sigma_scale=0.25):
    """Build a [0,1] Gaussian density map at 1/stride resolution."""
    gw, gh = max(1, w // stride), max(1, h // stride)
    dm = np.zeros((gh, gw), np.float32)
    if not os.path.exists(label_path):
        return dm[None]
    for line in open(label_path):
        t = line.split()
        if len(t) != 5:
            continue
        cx, cy, bw, bh = map(float, t[1:])
        cx, cy = cx * gw, cy * gh
        bw, bh = bw * gw, bh * gh
        sigma = max(1.0, sigma_scale * math.sqrt(max(bw * bh, 1.0)))
        r = int(3 * sigma)
        x0, x1 = max(0, int(cx) - r), min(gw, int(cx) + r + 1)
        y0, y1 = max(0, int(cy) - r), min(gh, int(cy) + r + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        xs = np.arange(x0, x1)
        ys = np.arange(y0, y1)
        gx = np.exp(-((xs - cx) ** 2) / (2 * sigma ** 2))
        gy = np.exp(-((ys - cy) ** 2) / (2 * sigma ** 2))
        dm[y0:y1, x0:x1] += np.outer(gy, gx)
    m = dm.max()
    if m > 0:
        dm /= m
    return dm[None]


class DensityDataset(Dataset):
    def __init__(self, images_dir, labels_dir, imgsz=320, stride=8):
        self.images = sorted(glob.glob(os.path.join(images_dir, "*.jpg")))
        self.labels_dir = labels_dir
        self.imgsz = imgsz
        self.stride = stride

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        path = self.images[i]
        stem = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path)
        h, w = img.shape[:2]
        img = cv2.resize(img, (self.imgsz, self.imgsz))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        dm = density_map(
            os.path.join(self.labels_dir, stem + ".txt"), w, h, self.stride
        )
        dm = cv2.resize(
            dm[0], (self.imgsz // self.stride, self.imgsz // self.stride),
            interpolation=cv2.INTER_AREA,
        )[None]
        return torch.from_numpy(img).permute(2, 0, 1), torch.from_numpy(dm)


def train_density_estimator(data_root, out_path, epochs=20, imgsz=320, batch=16,
                            workers=4, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds = DensityDataset(
        os.path.join(data_root, "images/train"),
        os.path.join(data_root, "labels/train"),
        imgsz=imgsz, stride=8,
    )
    loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers,
                        pin_memory=(device == "cuda"))
    model = DensityEstimator().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for img, dm in loader:
            img, dm = img.to(device), dm.to(device)
            pred = model(img)
            loss = loss_fn(pred, dm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * img.size(0)
        print(f"density epoch {epoch + 1}/{epochs} mse={total / len(ds):.6f}", flush=True)
    torch.save(model.state_dict(), out_path)
    print("saved", out_path, flush=True)
