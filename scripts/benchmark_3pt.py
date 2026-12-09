#!/usr/bin/env python3
"""Extra table: SAM vs RobustSAM with RobustSAM's own 3-point training prompt.

Box prompts stay the main result (benchmark.py / results/benchmark_all.csv). This run exists
because RobustSAM was trained only with 3 random positive points inside the mask
(train_ddp.py --num_points 3, dataset.py get_prompt) and returns mostly empty masks for a
single point (scripts/diag_robustsam_prompts.py, scripts/diag_robustsam_3pt.py).

Prompt per pothole: 3 random pixels inside the daylight GT mask, seeded with
crc32("<image name>#<pothole_id>") (diag_robustsam_3pt.three_points). SAM and RobustSAM get
the same points, and the same points are used at every darkness level.

Output: results/benchmark_3pt.csv with benchmark.py's columns (box_* = the GT box, kept for
reference; it is NOT given to the model) plus `prompt` and `points`. Resumable like benchmark.py.

    POTHOLEMIX_ROOT=data/raw/pothole-mix python scripts/benchmark_3pt.py
    python scripts/analyze.py --bench results/benchmark_3pt.csv \
        --groups data/groups/potholemix_groups.csv --by-source --out results/tables_3pt

RobustSAM's own effects (images from scripts/degrade.py), same points:
    POTHOLEMIX_ROOT=data/raw/pothole-mix python scripts/benchmark_3pt.py --effects-dir data/degraded \
        --levels day rs_brightness rs_fog rs_motion_blur rs_rain rs_resample_blur \
        --out results/benchmark_3pt_effects.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import darken as dk  # noqa: E402
from benchmark import FIELDS, done_keys, iou_dice  # noqa: E402
from diag_robustsam_3pt import robustsam_points, sam_points, three_points  # noqa: E402
from methods import REPO, RobustSAM, UltralyticsSAM, mean_luma, sync  # noqa: E402
from potholemix import load_samples, read_rgb  # noqa: E402

OUT_FIELDS = FIELDS + ["prompt", "points"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=REPO / "data" / "manifests" / "potholemix_all.csv")
    ap.add_argument("--root", type=Path, help="Pothole Mix root (or env POTHOLEMIX_ROOT)")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "benchmark_3pt.csv")
    ap.add_argument("--levels", nargs="+", default=["day", "mild", "medium", "severe"])
    ap.add_argument("--effects-dir", type=Path,
                    help="folder of pre-generated effects (scripts/degrade.py); a level named like a "
                         "subfolder is read from there instead of being darkened")
    ap.add_argument("--limit", type=int, help="first N images only (smoke test)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    cfg = dk.load_config()
    effects = sorted(d.name for d in a.effects_dir.iterdir() if d.is_dir()) if a.effects_dir else []
    for lv in a.levels:
        if lv != "day" and lv not in cfg.levels and lv not in effects:
            ap.error(f"unknown level {lv}")
    samples = load_samples(a.manifest, a.root, a.limit)
    missing = [p for s in samples for lv in a.levels if lv in effects
               if not (p := a.effects_dir / lv / f"{Path(s.name).stem}.png").exists()]
    if missing:
        ap.error(f"{len(missing)} effect images missing, e.g. {missing[0]}")
    print(f"{len(samples)} images, {sum(len(s.instances) for s in samples)} potholes, levels {a.levels}")
    segs = {"sam": UltralyticsSAM(a.device), "robustsam": RobustSAM(a.device)}
    run = {"sam": lambda img, pts: sam_points(segs["sam"], img, pts),
           "robustsam": lambda img, pts: robustsam_points(segs["robustsam"], img, pts)}

    done = done_keys(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not a.out.exists()
    fh = open(a.out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=OUT_FIELDS)
    if new_file:
        w.writeheader()

    t0 = time.time()
    for i, s in enumerate(samples):
        day = read_rgb(s.image_path)
        H, W = day.shape[:2]
        pts = {g.pothole_id: three_points(g.mask, s.name, g.pothole_id) for g in s.instances}
        for lv in a.levels:
            if lv in effects:
                img = read_rgb(a.effects_dir / lv / f"{Path(s.name).stem}.png")
                if img.shape != day.shape:   # daylight masks and points are reused
                    raise ValueError(f"{s.name} {lv}: {img.shape} != {day.shape}")
            else:
                img = day if lv == "day" else dk.darken_uint8(day, lv, cfg, s.name)
            luma = mean_luma(img)
            for m in ("sam", "robustsam"):
                if (s.name, lv, m) in done or not s.instances:
                    continue
                rows = []
                for g in s.instances:
                    sync(a.device); t = time.perf_counter()
                    p = run[m](img, pts[g.pothole_id])
                    sync(a.device); dt = time.perf_counter() - t
                    if p.shape != (H, W):
                        raise ValueError(f"{s.name}: mask {p.shape} != image {(H, W)}")
                    iou, dice = iou_dice(p, g.mask)
                    rows.append({
                        "image": s.name, "source": s.source, "pothole_id": g.pothole_id,
                        "level": lv, "method": m, "iou": f"{iou:.5f}", "dice": f"{dice:.5f}",
                        "gt_area": g.area, "pred_area": int(p.sum()), "img_area": H * W,
                        "box_x1": g.box[0], "box_y1": g.box[1], "box_x2": g.box[2], "box_y2": g.box[3],
                        "luma_in": f"{luma:.5f}", "luma_enh": f"{luma:.5f}",
                        "sec_enhance": "0.0000", "sec_segment": f"{dt:.4f}",
                        "n_in_image": len(s.instances), "device": a.device,
                        "prompt": "3pt", "points": ";".join(f"{x:.0f},{y:.0f}" for x, y in pts[g.pothole_id]),
                    })
                tot = sum(float(r["sec_segment"]) for r in rows)   # per image, as benchmark.py records it
                for r in rows:
                    r["sec_segment"] = f"{tot:.4f}"
                w.writerows(rows)   # whole (image, level, method) at once, so a resume never half-writes one
                fh.flush()
        if (i + 1) % 25 == 0 or i + 1 == len(samples):
            el = time.time() - t0
            print(f"[{i + 1}/{len(samples)}] {el / 60:.1f} min, eta {el / (i + 1) * (len(samples) - i - 1) / 60:.1f} min",
                  flush=True)
    fh.close()
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
