#!/usr/bin/env python3
"""Build data/manifests/potholemix_all.csv: every Pothole Mix image of the pothole sources, all splits.

SAM, RobustSAM and Zero-DCE were never trained on Pothole Mix and the enhancer settings
are fixed defaults, so the training and validation splits are unseen test data here.

Only the sources that contain potholes are listed (pothole600, cracks-and-potholes-in-road,
cnr-road-dataset); crack500, gaps384 and edmcrack600 have none. n_potholes uses the
loader's own rule (red blobs >= MIN_AREA px), so load_samples() can check the counts.
The testing rows keep the baseline names, so they line up with potholemix_test.csv.

    python scripts/make_manifest.py --root data/raw/pothole-mix
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from potholemix import (IMAGE_EXTS, REPO, SPLITS, find_pair, instances_from_mask,  # noqa: E402
                        load_binary_mask, manifest_name, root_dir)

SOURCES = ("pothole600", "cracks-and-potholes-in-road", "cnr-road-dataset")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, help="Pothole Mix root (or env POTHOLEMIX_ROOT)")
    ap.add_argument("--out", type=Path, default=REPO / "data" / "manifests" / "potholemix_all.csv")
    args = ap.parse_args(argv)
    root = Path(args.root or root_dir()).expanduser()

    rows = []
    for split in SPLITS:
        for source in SOURCES:
            folder = root / split / source / "images"
            if not folder.is_dir():
                sys.exit(f"missing {folder}: unzip the full Pothole Mix first")
            for img in sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS):
                name = manifest_name(split, source, img.stem)
                img_p, mask_p = find_pair(root, name, split)
                if mask_p is None:
                    print(f"no mask for {img}; skipped", file=sys.stderr)
                    continue
                mask = load_binary_mask(mask_p, "255,0,0")
                full = cv2.imread(str(img_p)).shape[:2]
                if mask.shape != full:
                    mask = cv2.resize(mask, (full[1], full[0]), interpolation=cv2.INTER_NEAREST)
                rows.append({"image": name, "source": source, "split": split,
                             "n_potholes": len(instances_from_mask(mask))})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "source", "split", "n_potholes"])
        w.writeheader()
        w.writerows(rows)
    used = [r for r in rows if r["n_potholes"] > 0]
    print(f"{len(rows)} rows, {len(used)} images with potholes, "
          f"{sum(r['n_potholes'] for r in used)} potholes -> {args.out}")
    for split in SPLITS:
        s = [r for r in used if r["split"] == split]
        print(f"  {split}: {len(s)} images, {sum(r['n_potholes'] for r in s)} potholes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
