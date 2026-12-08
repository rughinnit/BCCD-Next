#!/usr/bin/env python3
"""Train one Project 25/26 variant on the corrected BCCD+BCD set."""
import argparse

from ultralytics import YOLO

from build import make_trainer

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True,
                    choices=["baseline", "fixed", "adaptive", "density"])
    ap.add_argument("--data", default="/home/archryzen/bccd/configs/merged.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--project", default="/mnt/Ext/runs/projects")
    ap.add_argument("--name", default=None)
    ap.add_argument("--density-weights", default=None)
    args = ap.parse_args()

    trainer = make_trainer(args.variant, args.density_weights)
    model = YOLO("yolov8n.pt")
    model.train(
        trainer=trainer,
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        amp=args.amp,
        seed=0,
        project=args.project,
        name=args.name or args.variant,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
