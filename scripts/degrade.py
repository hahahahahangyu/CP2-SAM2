#!/usr/bin/env python3
"""Blur, fog, rain and mild darkening of Pothole Mix, with RobustSAM's own settings.

The five effect functions are copied from third_party/RobustSAM/data/augment.py
(Chen et al., CVPR 2024; generator of Robust-Seg). That file cannot be imported: it
parses arguments and writes files at module level. Parameters are unchanged.

Differences from the original, to be stated in the report:
  * every random source is seeded per (image, effect), so outputs are reproducible;
    this also replaces Fog's fixed seed=1234, so that the fog differs between images
  * outputs are PNG (the original re-saves JPEG), so only the effect itself changes

The effects do not move objects on purpose, so daylight masks and boxes are reused.
Blur does smear edges (motion-blur kernel up to 35 px at native resolution).

Needs the old library versions in .venv-degrade (the benchmark's .venv is not used):
    uv venv --python 3.10 .venv-degrade
    uv pip install --python .venv-degrade/bin/python numpy==1.23.5 albumentations==1.3.1 \
        imgaug==0.4.0 opencv-python-headless==4.8.1.78 "scipy<1.12" "scikit-image<0.22" pillow

    .venv-degrade/bin/python scripts/degrade.py --root data/raw/pothole-mix --out data/degraded
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import albumentations as A
import cv2
import imgaug as ia
import imgaug.augmenters as iaa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from darken import seed_for  # noqa: E402
from potholemix import find_pair, read_rgb, root_dir  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


# ---- from third_party/RobustSAM/data/augment.py -----------------------------
def fog(image, seed):
    image = iaa.Fog(seed=seed).augment_image(image)
    return A.Compose([A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.2, alpha_coef=0.08, p=1)])(image=image)["image"]


def rain(image, seed):
    return iaa.Rain(drop_size=(0.40, 0.50), speed=(0.05, 0.1), seed=seed).augment_image(image)


def motion_blur(image, seed):
    return A.Compose([A.MotionBlur(blur_limit=35, p=1)])(image=image)["image"]


def resampling_blur(image, seed):
    h, w = image.shape[:2]
    small = cv2.resize(image, (int(w / 4), int(h / 4)))
    return cv2.resize(small, (w, h))


def brightness(image, seed):
    return np.clip(image * random.uniform(0.6, 0.8), 0, 255).astype(np.uint8)
# -----------------------------------------------------------------------------


EFFECTS = {"rs_motion_blur": motion_blur, "rs_resample_blur": resampling_blur, "rs_fog": fog,
           "rs_rain": rain, "rs_brightness": brightness}


def degrade(rgb: np.ndarray, effect: str, key: str, base_seed: int = 0) -> np.ndarray:
    """Deterministic for (key, effect, base_seed)."""
    seed = seed_for(key, effect, base_seed) % (2**31 - 1)
    random.seed(seed)      # albumentations 1.3 draws from `random`
    np.random.seed(seed)
    ia.seed(seed)
    return EFFECTS[effect](rgb.copy(), seed)


def work(item, out: Path, effects, base_seed: int) -> None:
    name, path = item
    cv2.setNumThreads(1)
    rgb = None
    for e in effects:
        dst = out / e / f"{Path(name).stem}.png"
        if dst.exists():
            continue
        if rgb is None:
            rgb = read_rgb(path)
        img = degrade(rgb, e, name, base_seed)
        if img.shape != rgb.shape or img.dtype != np.uint8:
            raise ValueError(f"{name} {e}: got {img.shape} {img.dtype}")
        tmp = dst.with_name(dst.stem + ".part.png")   # an interrupted run leaves no half file
        if not cv2.imwrite(str(tmp), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
            raise OSError(f"could not write {tmp}")
        tmp.rename(dst)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=REPO / "data" / "manifests" / "potholemix_all.csv")
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "data" / "degraded")
    ap.add_argument("--effects", nargs="+", default=list(EFFECTS), choices=list(EFFECTS))
    ap.add_argument("--images", nargs="+", help="only these manifest names")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    # Paths only: load_samples would hold every mask in memory, and no mask is needed here.
    root = Path(args.root or root_dir()).expanduser()
    with open(args.manifest, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if int(r["n_potholes"]) > 0][:args.limit]
    if args.images:
        rows = [r for r in rows if r["image"] in set(args.images)]
    items = [(r["image"], find_pair(root, r["image"], r.get("split") or "testing")[0]) for r in rows]
    if lost := [n for n, p in items if p is None]:
        ap.error(f"{len(lost)} raw images missing, e.g. {lost[0]}")
    for e in args.effects:
        (args.out / e).mkdir(parents=True, exist_ok=True)
    f = partial(work, out=args.out, effects=args.effects, base_seed=args.seed)
    with ProcessPoolExecutor(args.workers) as ex:
        for i, _ in enumerate(ex.map(f, items), 1):
            if i % 50 == 0 or i == len(items):
                print(f"[{i}/{len(items)}]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
