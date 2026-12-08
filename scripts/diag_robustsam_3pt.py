"""Diagnostic: is RobustSAM's empty-mask problem caused by the 1-point prompt?

RobustSAM's official training (train_ddp.py --num_points 3, dataset.py get_prompt) and its
eval.py demo use 3 random positive pixels inside the object mask, never a single point.
This compares 1-point (median of the GT mask) and 3-point prompts for SAM and RobustSAM on
the same 60 images as diag_robustsam_prompts.py, in daylight and at Severe darkness.

Fairness: SAM and RobustSAM get exactly the same points. The 3 points are random pixels
inside the daylight GT mask, seeded per pothole with crc32("<image name>#<pothole_id>"),
and are reused at every darkness level. Blobs with < 3 pixels repeat pixels as get_prompt does.

Output: printed table (mean IoU, % empty per level x prompt x model) and per-pothole rows in
results/diag_3pt.csv. Does not touch methods.py, benchmark.py or any existing result.

    python scripts/diag_robustsam_3pt.py [--device cuda] [--limit 60]
"""
from __future__ import annotations

import argparse
import csv
import sys
import warnings
import zlib
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import darken as dk  # noqa: E402
from methods import REPO, RobustSAM, UltralyticsSAM  # noqa: E402
from potholemix import load_samples, read_rgb  # noqa: E402

LEVELS = ("day", "severe")
N_POINTS = 3


def three_points(mask: np.ndarray, name: str, pid: int) -> list[tuple[float, float]]:
    """3 random (x, y) pixels inside the mask, like RobustSAM's dataset.get_prompt."""
    ys, xs = np.nonzero(mask)
    if len(xs) < N_POINTS:  # get_prompt: take every pixel, then repeat the last one
        pts = [(float(x), float(y)) for x, y in zip(xs, ys)]
        while len(pts) < N_POINTS:
            pts.append(pts[-1])
        return pts
    rng = np.random.default_rng(zlib.crc32(f"{name}#{pid}".encode()))
    idx = rng.choice(len(xs), N_POINTS, replace=False)
    return [(float(xs[i]), float(ys[i])) for i in idx]


def median_point(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    return float(np.median(xs)), float(np.median(ys))


def robustsam_points(R: RobustSAM, rgb: np.ndarray, pts) -> np.ndarray:
    """Same transforms as methods.RobustSAM._predict, with point_coords (1, N, 2)."""
    t = torch
    img = t.from_numpy(np.ascontiguousarray(rgb)).to(R.device).permute(2, 0, 1).unsqueeze(0)
    size = img.shape[-2:]
    p = t.tensor(pts, dtype=t.float32, device=R.device)                   # (N, 2)
    d = {"image": R.tf.apply_image_torch(img.float()), "original_size": size,
         "point_coords": R.tf.apply_coords_torch(p, size).unsqueeze(0),    # (1, N, 2)
         "point_labels": t.ones((1, len(pts)), device=R.device)}           # (1, N)
    with t.no_grad():
        out = R.model.predict(R.opt, [d], multimask_output=False, return_logits=False)
    m = out[0]["masks"]
    assert m.shape[:2] == (1, 1), f"RobustSAM returned masks of shape {tuple(m.shape)}"
    return m[0, 0].cpu().numpy().astype(bool)


def sam_points(S: UltralyticsSAM, rgb: np.ndarray, pts) -> np.ndarray:
    """One object, several positive points: triple-nested list -> exactly one mask."""
    masks = S._run(rgb, points=[[[float(x), float(y)] for x, y in pts]],
                   labels=[[1] * len(pts)], conf=0.0)
    if len(masks) != 1:
        raise RuntimeError(f"ultralytics returned {len(masks)} masks for one {len(pts)}-point prompt")
    return masks[0]


def iou(m: np.ndarray, g: np.ndarray) -> float:
    return float((m & g).sum() / max(1, (m | g).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--out", default=str(REPO / "results" / "diag_3pt.csv"))
    a = ap.parse_args()

    R, S, cfg = RobustSAM(a.device), UltralyticsSAM(a.device), dk.load_config()
    samples = load_samples(limit=a.limit)
    src = Counter(s.source for s in samples)
    print(f"{len(samples)} images, {sum(len(s.instances) for s in samples)} potholes; "
          "images per source: " + ", ".join(f"{k} {v}" for k, v in sorted(src.items())))

    rows = []
    for s in samples:
        day = read_rgb(s.image_path)
        for lv in LEVELS:
            img = day if lv == "day" else dk.darken_uint8(day, lv, cfg, s.name)
            for g in s.instances:
                prompts = {"1pt": [median_point(g.mask)], "3pt": three_points(g.mask, s.name, g.pothole_id)}
                for pname, pts in prompts.items():
                    for model in ("sam", "robustsam"):
                        m = robustsam_points(R, img, pts) if model == "robustsam" else sam_points(S, img, pts)
                        rows.append(dict(image=s.name, source=s.source, pothole_id=g.pothole_id,
                                         area=g.area, level=lv, prompt=pname, model=model,
                                         points=";".join(f"{x:.0f},{y:.0f}" for x, y in pts),
                                         iou=round(iou(m, g.mask), 6), empty=int(m.sum() == 0),
                                         mask_px=int(m.sum())))

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'level':7s} {'prompt':6s} {'model':10s} {'n':>5s} {'mean IoU':>9s} {'% empty':>8s}")
    for lv in LEVELS:
        for pname in ("1pt", "3pt"):
            for model in ("sam", "robustsam"):
                sel = [r for r in rows if (r["level"], r["prompt"], r["model"]) == (lv, pname, model)]
                print(f"{lv:7s} {pname:6s} {model:10s} {len(sel):5d} "
                      f"{np.mean([r['iou'] for r in sel]):9.3f} {100 * np.mean([r['empty'] for r in sel]):7.1f}%")
    print(f"\nper-pothole rows -> {out.relative_to(REPO) if out.is_relative_to(REPO) else out}")


if __name__ == "__main__":
    main()
