#!/usr/bin/env python3
"""Group test images that show the same pothole or scene, for cluster-bootstrap CIs.

Several test images are repeat shots of one pothole (pothole600) or burst frames of
one scene (NPD, CPRID). Treating them as independent makes the CIs too narrow, so
analyze.py --groups resamples these groups instead of single images.

How two images are judged "same place":
  1. SIFT keypoints on a contrast-normalised greyscale copy (CLAHE, so dark NPD
     images still give features), longest side 640 px.
  2. Candidates: every image's descriptors vote for the images holding their nearest
     neighbours (FLANN); the top --candidates images per query are checked.
  3. Check: Lowe ratio test (0.75), then a RANSAC homography. The road is close to a
     plane, so photos of the same patch from another position fit one homography.
     >= --min-inliers consistent matches = same place.
  4. Groups = connected components of the "same place" graph (A~B and B~C -> one group).
     Images are compared only within one source (Pothole Mix) or within NPD.

Outputs (data/groups/ is committed; the review sheets are not):
  data/groups/<name>_groups.csv   image, group, group_size
  data/groups/<name>_pairs.csv    every matched pair with its inlier count (audit trail)
  runs/groups_review/<name>/      one contact sheet per multi-image group, for checking by eye

Corrections from the by-eye review go in data/groups/<name>_not_same.csv
(image_a,image_b,reason): those links are removed before grouping; image_b = * cuts
image_a off from every match. If the two images
are still joined through other photos, the script says so. After editing it, rebuild
the groups without re-matching:  ... --reuse-pairs

    python scripts/group_duplicates.py potholemix --manifest data/manifests/potholemix_all.csv
    python scripts/group_duplicates.py npd --npd data/raw/NPD --split test valid train --train-sample 333
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from potholemix import REPO, find_pair, root_dir  # noqa: E402

SIDE, NFEAT, RATIO = 640, 800, 0.75


def features(path: str):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    s = SIDE / max(g.shape)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)
    kp, des = cv2.SIFT_create(nfeatures=NFEAT).detectAndCompute(g, None)
    pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
    return pts, (des if des is not None else np.zeros((0, 128), np.float32))


_F: list = []


def _init(feats):
    global _F
    _F = feats


def verify(pair):
    """Number of RANSAC-homography inliers between two images (0 if too few matches)."""
    i, j = pair
    (pi, di), (pj, dj) = _F[i], _F[j]
    if len(di) < 8 or len(dj) < 8:
        return i, j, 0
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(di, dj, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < RATIO * b.distance]
    if len(good) < 8:
        return i, j, 0
    src = pi[[g.queryIdx for g in good]]
    dst = pj[[g.trainIdx for g in good]]
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return i, j, int(inl.sum()) if H is not None else 0


def nearest_fn(alld: np.ndarray, k: int = 6):
    """query descriptors -> indices of their k nearest descriptors in alld (exact on GPU, FLANN on CPU)."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False     # SIFT values reach ~250: keep full fp32
            a = torch.from_numpy(alld).cuda()
            a2 = (a ** 2).sum(1)

            def nn_gpu(q):
                q = torch.from_numpy(q).cuda()
                d = a2[None, :] - 2 * (q @ a.T)                   # |q|^2 is constant per row
                return d.topk(k, dim=1, largest=False).indices.cpu().numpy()
            return nn_gpu
    except ImportError:
        pass
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
    flann.add([alld])
    flann.train()                       # build the index once, then query every image against it
    return lambda q: np.array([[h.trainIdx for h in row] for row in flann.knnMatch(q, k=k)])


def candidates(feats, members, k: int):
    """Top-k images per query by nearest-neighbour votes (within one subset)."""
    des = [feats[i][1] for i in members]
    owner = np.concatenate([np.full(len(d), n) for n, d in enumerate(des)])
    alld = np.concatenate(des).astype(np.float32)
    nn = nearest_fn(alld)
    out = set()
    for n, d in enumerate(des):
        if len(d) == 0:
            continue
        votes = np.bincount(owner[nn(d.astype(np.float32)).ravel()], minlength=len(des))
        votes[n] = 0
        for o in np.argsort(-votes)[:k]:
            if votes[o] > 0:
                a, b = members[n], members[o]
                out.add((min(a, b), max(a, b)))
    return out


def components(n: int, edges):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        parent[find(a)] = find(b)
    return [find(i) for i in range(n)]


def contact_sheets(out_dir: Path, names, paths, labels, tile: int = 160, cols: int = 8):
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    groups = defaultdict(list)
    for i, g in enumerate(labels):
        groups[g].append(i)
    multi = sorted((v for v in groups.values() if len(v) > 1), key=len, reverse=True)
    for gi, idx in enumerate(multi):
        shown = idx[:48]
        rows = (len(shown) + cols - 1) // cols
        sheet = np.zeros((rows * tile, min(cols, len(shown)) * tile, 3), np.uint8)
        for k, i in enumerate(shown):
            im = cv2.imread(paths[i])
            if im.mean() < 90:                                   # brighten dark images for viewing only
                im = cv2.convertScaleAbs(im, alpha=min(4.0, 110 / max(im.mean(), 1)))
            im = cv2.resize(im, (tile, tile))
            cv2.putText(im, names[i][-24:], (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1)
            r, c = divmod(k, cols)
            sheet[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = im
        more = f"_of{len(idx)}" if len(idx) > len(shown) else ""
        cv2.imwrite(str(out_dir / f"group{gi:03d}_n{len(idx)}{more}.jpg"), sheet)
    return len(multi)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["potholemix", "npd"])
    ap.add_argument("--manifest", type=Path, default=REPO / "data" / "manifests" / "potholemix_all.csv")
    ap.add_argument("--root", type=Path, help="Pothole Mix root (or env POTHOLEMIX_ROOT)")
    ap.add_argument("--npd", type=Path, default=REPO / "data" / "raw" / "NPD")
    ap.add_argument("--split", nargs="+", default=["test", "valid", "train"])
    ap.add_argument("--train-sample", type=int, default=333)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-luma", type=float, default=0.35)
    ap.add_argument("--min-inliers", type=int, default=25)
    ap.add_argument("--candidates", type=int, default=15)
    ap.add_argument("--name", help="output name (default: the dataset)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reuse-pairs", action="store_true",
                    help="skip matching; rebuild groups from data/groups/<name>_pairs.csv (after editing _not_same.csv)")
    args = ap.parse_args(argv)
    name = args.name or args.dataset

    if args.dataset == "potholemix":
        root = Path(args.root or root_dir()).expanduser()
        with open(args.manifest, newline="") as f:
            rows = [r for r in csv.DictReader(f) if int(r["n_potholes"]) > 0]
        names = [r["image"] for r in rows]
        paths = [str(find_pair(root, r["image"], r.get("split") or "testing")[0]) for r in rows]
        subset = [r["source"] for r in rows]
    else:
        from night_check import select_images
        picked = select_images(args.npd, args.split, args.max_luma, args.train_sample, args.seed)
        names = [im["file_name"] for _, im, *_ in picked]
        paths = [str(p) for _, _, p, *_ in picked]
        subset = ["npd"] * len(picked)

    out = REPO / "data" / "groups"
    index = {n: i for i, n in enumerate(names)}
    if args.reuse_pairs:
        with open(out / f"{name}_pairs.csv", newline="") as f:
            checked = [(index[r["image_a"]], index[r["image_b"]], int(r["inliers"])) for r in csv.DictReader(f)
                       if r["image_a"] in index and r["image_b"] in index]
        print(f"{len(names)} images; reusing {len(checked)} matched pairs", flush=True)
    else:
        print(f"{len(names)} images; extracting SIFT features ...", flush=True)
        with Pool(args.workers) as pool:
            feats = pool.map(features, paths, chunksize=8)
        pairs = set()
        for s in sorted(set(subset)):
            members = [i for i, x in enumerate(subset) if x == s]
            if len(members) > 1:
                pairs |= candidates(feats, members, args.candidates)
        print(f"verifying {len(pairs)} candidate pairs ...", flush=True)
        with Pool(args.workers, initializer=_init, initargs=(feats,)) as pool:
            checked = pool.map(verify, sorted(pairs), chunksize=64)

    edges = [(i, j) for i, j, n in checked if n >= args.min_inliers]
    not_same = set()
    ns_file = out / f"{name}_not_same.csv"
    if ns_file.exists():
        with open(ns_file, newline="") as f:
            for r in csv.DictReader(f):
                a = index.get(r["image_a"])
                if r["image_b"] == "*" and a is not None:     # cut this image off from every match
                    not_same |= {(min(i, j), max(i, j)) for i, j in edges if a in (i, j)}
                    continue
                b = index.get(r["image_b"])
                if a is None or b is None:
                    print(f"not_same: unknown image in {r}", file=sys.stderr)
                    continue
                not_same.add((min(a, b), max(a, b)))
        before = len(edges)
        edges = [e for e in edges if (min(e), max(e)) not in not_same]
        print(f"not_same: {len(not_same)} corrections, {before - len(edges)} links removed")
    labels = components(len(names), edges)
    for a, b in sorted(not_same):
        if labels[a] == labels[b]:
            print(f"WARNING: {names[a]} and {names[b]} are still in one group through other photos",
                  file=sys.stderr)
    gname = {}
    for i, l in enumerate(labels):
        gname.setdefault(l, f"{name}_g{len(gname):04d}")
    size = defaultdict(int)
    for l in labels:
        size[l] += 1

    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}_groups.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "group", "group_size"])
        for i, n in enumerate(names):
            w.writerow([n, gname[labels[i]], size[labels[i]]])
    if not args.reuse_pairs:                 # the matcher's own output; corrections stay in _not_same.csv
        with open(out / f"{name}_pairs.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_a", "image_b", "inliers"])
            for i, j, n in sorted(checked, key=lambda t: -t[2]):
                if n >= args.min_inliers:
                    w.writerow([names[i], names[j], n])
    n_multi = contact_sheets(REPO / "runs" / "groups_review" / name, names, paths, labels)

    sizes = sorted(size.values(), reverse=True)
    print(f"{len(names)} images -> {len(sizes)} groups ({n_multi} with >1 image, "
          f"{sum(1 for s in sizes if s == 1)} single). Largest: {sizes[:10]}")
    print(f"-> {out / f'{name}_groups.csv'}; review sheets in runs/groups_review/{name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
