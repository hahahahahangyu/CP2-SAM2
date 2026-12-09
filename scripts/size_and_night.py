#!/usr/bin/env python3
"""SAM vs RobustSAM by pothole size, and on real night photos (NPD), from finished runs.

No model is run: everything is read from the per-pothole CSVs.

1. Size: potholes are split by width as a share of image width, sqrt(gt_area / img_area),
   into under 5%, 5-10%, 10-20%, over 20% (the groups of the empty-mask chart). Per
   prompt x condition x size group: mean IoU of both models, RobustSAM minus SAM on the
   same potholes with a grouped-bootstrap 95% CI, and empty-mask rates. The *_group columns
   repeat the comparison with each repeat-image group counted once (mean of group means),
   so a pothole photographed 40 times weighs as much as one photographed once. Also per source
   within each size group, to tell "small potholes" apart from "something else about CPRID".
2. NPD real night, box prompt: paired RobustSAM minus SAM box IoU with a grouped CI,
   empty-mask rates, and the same split by box size (box width share of the 640x640 image).

    python scripts/size_and_night.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methods import REPO  # noqa: E402

EDGES = [0, 5, 10, 20, 101]
LABELS = ["under 5%", "5-10%", "10-20%", "over 20%"]
SRC = {"pothole600": "pothole600", "cracks-and-potholes-in-road": "CPRID", "cnr-road-dataset": "Web images"}
RUNS = [("box", "benchmark_all.csv"), ("3-point", "benchmark_3pt.csv"),
        ("box", "benchmark_effects.csv"), ("3-point", "benchmark_3pt_effects.csv")]
B = 4000


def grouped_ci(diff: pd.Series, groups: pd.Series, seed: int = 0):
    """Cluster bootstrap of the mean paired difference: resample whole groups."""
    g = pd.DataFrame({"d": diff.values, "g": groups.values}).groupby("g")["d"].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (B, len(s)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(s)


def group_mean_ci(diff: pd.Series, groups: pd.Series, seed: int = 0):
    """Each group counts once: mean of per-group means, bootstrap over groups."""
    m = pd.DataFrame({"d": diff.values, "g": groups.values}).groupby("g")["d"].mean().values
    rng = np.random.default_rng(seed)
    bs = m[rng.integers(0, len(m), (B, len(m)))].mean(1)
    return float(m.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired(df, score, keys):
    w = df.pivot_table(index=keys, columns="method", values=score).reset_index()
    e = df.assign(empty=df.pred_area == 0).pivot_table(index=keys, columns="method", values="empty").reset_index()
    return w.merge(e, on=keys, suffixes=("", "_empty"))


def summarise(w, by, group_col):
    rows = []
    for k, g in w.groupby(by, sort=False):
        lo, hi, ng = grouped_ci(g.robustsam - g.sam, g[group_col])
        gd, glo, ghi = group_mean_ci(g.robustsam - g.sam, g[group_col])
        gm = g.groupby(group_col)[["sam", "robustsam"]].mean().mean()
        k = k if isinstance(k, tuple) else (k,)
        rows.append({**dict(zip(by, k)), "n": len(g), "groups": ng,
                     "sam_iou": round(g.sam.mean(), 3), "robustsam_iou": round(g.robustsam.mean(), 3),
                     "diff": round((g.robustsam - g.sam).mean(), 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3),
                     "sam_pct_empty": round(100 * g.sam_empty.mean(), 1),
                     "robustsam_pct_empty": round(100 * g.robustsam_empty.mean(), 1),
                     # the same comparison with each group (real pothole or scene) counted once
                     "sam_iou_group": round(gm.sam, 3), "robustsam_iou_group": round(gm.robustsam, 3),
                     "diff_group": round(gd, 3), "ci_lo_group": round(glo, 3), "ci_hi_group": round(ghi, 3)})
    out = pd.DataFrame(rows)
    order = {lab: i for i, lab in enumerate(LABELS + ["all"])}
    return out.sort_values([c for c in by], key=lambda c: c.map(order) if c.name == "size" else c).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results" / "tables_size_night")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    # ---- 1. size, Pothole Mix
    grp = pd.read_csv(REPO / "data" / "groups" / "potholemix_groups.csv")[["image", "group"]]
    parts = []
    for prompt, f in RUNS:
        d = pd.read_csv(REPO / "results" / f)
        d = d[d.method.isin(["sam", "robustsam"])].copy()
        if "effects" in f:
            d = d[d.level != "day"]      # day rows are the same as in the darkness runs
        d["prompt"] = prompt
        parts.append(d)
    d = pd.concat(parts).merge(grp, on="image")
    d["size"] = pd.cut(np.sqrt(d.gt_area / d.img_area) * 100, EDGES, labels=LABELS, right=False).astype(str)
    d["source"] = d.source.map(SRC)
    w = paired(d, "iou", ["prompt", "level", "image", "pothole_id", "source", "size", "group"])
    size = summarise(w, ["prompt", "level", "size"], "group")
    size.insert(0, "key", size.prompt + "|" + size.level + "|" + size["size"].astype(str))
    size.to_csv(a.out / "size_gap.csv", index=False)
    src = summarise(w[w.level == "day"], ["prompt", "size", "source"], "group")
    src.insert(0, "key", src.prompt + "|" + src["size"].astype(str) + "|" + src.source)
    src.to_csv(a.out / "size_gap_by_source_day.csv", index=False)

    # ---- 2. NPD real night, box prompt
    n = pd.read_csv(REPO / "results" / "night_check_box_all.csv")
    n = n[n.method.isin(["sam", "robustsam"]) & (n.prompt == "box")]
    n = n.merge(pd.read_csv(REPO / "data" / "groups" / "npd_groups.csv")[["image", "group"]], on="image")
    n["size"] = pd.cut(np.sqrt(n.gt_box_area / (640 * 640)) * 100, EDGES, labels=LABELS, right=False).astype(str)
    nw = paired(n, "box_iou", ["image", "ann_id", "size", "group"])
    nw["all"] = "all"
    night = pd.concat([summarise(nw, ["all"], "group").rename(columns={"all": "size"}),
                       summarise(nw, ["size"], "group")])
    night.insert(0, "key", "night|" + night["size"].astype(str))
    night.to_csv(a.out / "night_box.csv", index=False)

    pd.set_option("display.width", 220)
    print("== size gap (RobustSAM - SAM), Pothole Mix ==")
    print(size.drop(columns="key").to_string(index=False))
    print("\n== daylight, size x source ==")
    print(src.drop(columns="key").to_string(index=False))
    print("\n== NPD real night, box ==")
    print(night.drop(columns="key").to_string(index=False))
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
