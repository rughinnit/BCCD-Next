#!/usr/bin/env python3
"""Evaluate a Project 25/26 checkpoint on the BCCD test split."""
import argparse
import json

from ultralytics import YOLO

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", default="/home/archryzen/bccd/configs/merged.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model = YOLO(args.weights)
    r = model.val(
        data=args.data, split="test", imgsz=args.imgsz,
        batch=args.batch, device=args.device, plots=False, verbose=False,
    )
    out = {
        "weights": args.weights,
        "mAP50": float(r.box.map50),
        "mAP50-95": float(r.box.map),
        "P": float(r.box.mp),
        "R": float(r.box.mr),
        "per_class": {
            r.names[i]: {
                "AP50": float(r.box.ap50[i]),
                "AP50-95": float(r.box.ap[i]),
            }
            for i in range(len(r.names))
        },
    }
    print(json.dumps(out, indent=2))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
