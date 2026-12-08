#!/usr/bin/env python3
"""Run Projects 25 and 26 on a Colab T4.

Assumes /content/projects-bundle.zip is uploaded. Trains:
  baseline  - stock YOLOv8n
  fixed     - equal-weight multi-scale fusion
  adaptive  - ASFF (learnable softmax weights)
  density   - Density-Aware YOLO (frozen density estimator -> 4th input channel)
and evaluates each on the 72-image test split.
"""
import os
import shutil
import subprocess

os.environ["MPLBACKEND"] = "Agg"

BASE = "/content/projects-bundle"
ZIP = "/content/projects-bundle.zip"
VENV = "/content/venv"


def run(cmd, **kwargs):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kwargs)


# 1. Unpack.
run(["unzip", "-q", "-o", ZIP, "-d", "/content"])

# 2. Data config with Colab paths.
os.makedirs(f"{BASE}/configs", exist_ok=True)
os.makedirs(f"{BASE}/runs", exist_ok=True)
os.makedirs(f"{BASE}/results", exist_ok=True)
with open(f"{BASE}/configs/merged.yaml", "w") as fh:
    fh.write(
        f"path: {BASE}/datasets/merged\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 3\n"
        "names:\n- RBC\n- WBC\n- Platelets\n"
    )

# 3. Python 3.10 + torch 1.13.1 + ultralytics.
run(["pip", "install", "-q", "uv"])
if not os.path.exists(f"{VENV}/bin/python"):
    run(["uv", "venv", "--python", "3.10", VENV])
run([
    "uv", "pip", "install", "--python", f"{VENV}/bin/python",
    "--index-url", "https://download.pytorch.org/whl/cu117",
    "torch==1.13.1+cu117", "torchvision==0.14.1+cu117",
])
run([
    "uv", "pip", "install", "--python", f"{VENV}/bin/python",
    "ultralytics==8.4.199", "--no-deps",
])
run([
    "uv", "pip", "install", "--python", f"{VENV}/bin/python",
    "numpy<2", "opencv-python", "pyyaml", "requests", "scipy", "seaborn",
    "tensorboard", "pandas", "tqdm", "matplotlib", "psutil", "thop",
    "py-cpuinfo", "ultralytics-thop", "pillow", "polars",
])
run([f"{VENV}/bin/python", "-c", "import torch, ultralytics; "
     "print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), "
     "'ultralytics', ultralytics.__version__)"])

# 4. Train the density estimator (Project 26 branch), once.
if not os.path.exists(f"{BASE}/density.pt"):
    run([
        f"{VENV}/bin/python", "-c",
        "from density import train_density_estimator; "
        f"train_density_estimator('{BASE}/datasets/merged', '{BASE}/density.pt', "
        "epochs=20, imgsz=320, batch=16, workers=2)",
    ], cwd=f"{BASE}/projects")

# 5. Train and evaluate each variant.
for variant in ("baseline", "fixed", "adaptive", "density"):
    shutil.rmtree(f"{BASE}/runs/{variant}", ignore_errors=True)
    cmd = [
        f"{VENV}/bin/python", "train_all.py",
        "--variant", variant,
        "--data", f"{BASE}/configs/merged.yaml",
        "--epochs", "100",
        "--batch", "16",
        "--imgsz", "640",
        "--device", "0",
        "--workers", "2",
        "--amp",
        "--project", f"{BASE}/runs",
        "--name", variant,
    ]
    if variant == "density":
        cmd += ["--density-weights", f"{BASE}/density.pt"]
    run(cmd, cwd=f"{BASE}/projects")
    run([
        f"{VENV}/bin/python", "eval_all.py",
        "--weights", f"{BASE}/runs/{variant}/weights/best.pt",
        "--data", f"{BASE}/configs/merged.yaml",
        "--imgsz", "640", "--batch", "16", "--device", "0",
        "--out", f"{BASE}/results/{variant}.json",
    ], cwd=f"{BASE}/projects")

# 6. Package results.
out = "/content/projects-out"
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out, exist_ok=True)
shutil.copytree(f"{BASE}/runs", f"{out}/runs")
shutil.copytree(f"{BASE}/results", f"{out}/results")
shutil.make_archive("/content/projects-results", "zip", out)
print("done: /content/projects-results.zip", flush=True)
