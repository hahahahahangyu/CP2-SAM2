#!/usr/bin/env python3
"""60-image check: SAM vs RobustSAM with the 3-point prompt, darkness AND RobustSAM's own effects.

Images: 20 per source (pothole600, CPRID, web), at most one image per duplicate group
(data/groups/potholemix_groups.csv), drawn with a fixed seed. Every pothole in an image is used.

Conditions (same images, same prompt points everywhere):
  day, mild, medium, severe            our darkening (darken.py), made on the fly
  rs_brightness, rs_fog, rs_motion_blur, rs_rain, rs_resample_blur
                                       RobustSAM's own effects, read from data/degraded
                                       (made by scripts/degrade.py for the Dec 6 run)

Prompt: 3 random pixels inside the daylight GT mask, seeded per pothole
(diag_robustsam_3pt.three_points), identical to benchmark_3pt.py.

Per (image, pothole, condition): IoU and empty flag for SAM and RobustSAM, plus RobustSAM's
raw-logit diagnostics (max logit, IoU if the cut-off were -1/-2/-4; the cut-off used for
every reported number stays 0). Overlays of RobustSAM's empty masks per condition.

    POTHOLEMIX_ROOT=data/raw/pothole-mix python scripts/diag_3pt_conditions.py
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import darken as dk  # noqa: E402
from diag_robustsam_3pt import sam_points, three_points  # noqa: E402
from diag_robustsam_empty import Probe, iou, luma, overlay_grid  # noqa: E402
from methods import REPO, RobustSAM, UltralyticsSAM  # noqa: E402
from potholemix import load_samples, read_rgb  # noqa: E402

DARK = ["day", "mild", "medium", "severe"]
EFFECTS = ["rs_brightness", "rs_fog", "rs_motion_blur", "rs_rain", "rs_resample_blur"]
THRESH = [0.0, -1.0, -2.0, -4.0]


def pick_images(per_source: int, seed: int) -> list[str]:
    man = pd.read_csv(REPO / "data" / "manifests" / "potholemix_all.csv")
    man = man[man.n_potholes > 0].merge(pd.read_csv(REPO / "data" / "groups" / "potholemix_groups.csv")[["image", "group"]])
    out = []
    for src, g in man.groupby("source"):
        one = g.sample(frac=1, random_state=seed).drop_duplicates("group")   # one image per group
        out += list(one.image[:per_source])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--per-source", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--effects-dir", type=Path, default=REPO / "data" / "degraded")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "diag_3pt_conditions")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    names = pick_images(a.per_source, a.seed)
    man = pd.read_csv(REPO / "data" / "manifests" / "potholemix_all.csv")
    tmp = Path(tempfile.mkdtemp(prefix="diag3pt_"))
    man[man.image.isin(names)].to_csv(tmp / "m.csv", index=False)
    samples = load_samples(tmp / "m.csv")
    print(f"{len(samples)} images, {sum(len(s.instances) for s in samples)} potholes")

    R, S, cfg = RobustSAM(a.device), UltralyticsSAM(a.device), dk.load_config()
    P = Probe(R)
    rows, keep = [], {}
    for i, s in enumerate(samples):
        day = read_rgb(s.image_path)
        H, W = day.shape[:2]
        pts = {g.pothole_id: three_points(g.mask, s.name, g.pothole_id) for g in s.instances}
        for cond in DARK + EFFECTS:
            if cond in DARK:
                img = day if cond == "day" else dk.darken_uint8(day, cond, cfg, s.name)
            else:
                img = read_rgb(a.effects_dir / cond / f"{Path(s.name).stem}.png")
                assert img.shape == day.shape, f"{s.name} {cond}: {img.shape} != {day.shape}"
            L = luma(img)
            P.encode(img)
            for g in s.instances:
                p = pts[g.pothole_id]
                sm = sam_points(S, img, p)
                P.prompt(pts=p)
                lg = P.decode(False, clear=False)[0][0]
                r = dict(image=s.name, source=s.source, pothole_id=g.pothole_id, level=cond,
                         prompt="3pt", points=";".join(f"{x:.0f},{y:.0f}" for x, y in p),
                         gt_area=g.area, img_area=H * W, gt_frac=g.area / (H * W),
                         box_x1=g.box[0], box_y1=g.box[1], box_x2=g.box[2], box_y2=g.box[3],
                         luma_in=float(L.mean()),
                         sam_iou=iou(sm, g.mask), sam_empty=int(sm.sum() == 0),
                         rs_iou=iou(lg > 0, g.mask), rs_empty=int((lg > 0).sum() == 0),
                         max_logit_img=float(lg.max()), max_logit_gt=float(lg[g.mask].max()),
                         clear_iou=float("nan"))
                for t in THRESH[1:]:
                    r[f"iou_t{t:g}"] = iou(lg > t, g.mask)
                keep[len(rows)] = (img, g.mask, lg)
                rows.append(r)
        print(f"[{i + 1}/{len(samples)}]", flush=True) if (i + 1) % 10 == 0 else None

    df = pd.DataFrame(rows)
    df.to_csv(a.out / "rows.csv", index=False)
    rng = np.random.default_rng(0)
    for cond, g in df.groupby("level"):
        idx = [j for j in g.index if g.loc[j, "rs_empty"]]
        idx = sorted(rng.choice(idx, min(16, len(idx)), replace=False)) if idx else []
        overlay_grid([df.loc[j] for j in idx], [keep[j] for j in idx], a.out / f"overlays_{cond}.png",
                     f"RobustSAM empty masks, 3-point prompt, {cond} (left: brightened for display, "
                     "green=GT, red=points; right: logits, black=mask>0)")
    print(f"wrote {a.out}/rows.csv and overlays")


if __name__ == "__main__":
    main()
