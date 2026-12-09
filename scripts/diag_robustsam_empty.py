#!/usr/bin/env python3
"""Diagnostic: why does RobustSAM return empty masks? (cheapest checks first)

Takes RobustSAM cases from the finished runs (results/benchmark_all.csv = box prompt,
results/benchmark_3pt.csv = 3-point prompt). For each source and prompt it draws up to
--n-empty cases with an empty mask (pred_area == 0) and --n-ok cases that were not empty
(controls), seeded, spread over the four darkness levels. Each case is re-run with:

  1. raw logits of the slot we use (robust token, slot 0, multimask=False, as eval.py and
     training): max logit in the image / inside the GT / inside the box, predicted IoU, and
     area + IoU if the cut-off were 0, -1, -2, -4 or -8 instead of 0.
  2. all candidate masks: multimask=True (robust slots 1-3, never trained) and the
     clear=True path (SAM's own token, which SamPredictor in the repo uses by default).
  3. official eval.py code, verbatim, on the image saved to PNG and read back with cv2.
  4. prompt coordinates after ResizeLongestSide(1024): scale check, prompt inside GT/box,
     and whether the mask file had to be resized to the image size.
  5. darkness: image luma, luma inside the box, GT-vs-surround contrast, % near-black px.
  6. overlays: per source and prompt, a grid of failures (image as the model sees it,
     GT outline, prompt, logit heat map with the 0 contour).

Also re-runs eval.py on RobustSAM's own demo_images as a sanity check of the weights.
Writes results/diag_empty/cases.csv, demo_check.csv and overlays_*.png. Changes nothing else.

    POTHOLEMIX_ROOT=data/raw/pothole-mix python scripts/diag_robustsam_empty.py
"""
from __future__ import annotations

import argparse
import csv
import sys
import tempfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import darken as dk  # noqa: E402
from methods import REPO, THIRD_PARTY, RobustSAM  # noqa: E402
from potholemix import load_samples  # noqa: E402

THRESH = [0.0, -1.0, -2.0, -4.0, -8.0]
LEVELS = ["day", "mild", "medium", "severe"]
SRC_SHORT = {"pothole600": "pothole600", "cracks-and-potholes-in-road": "CPRID", "cnr-road-dataset": "web"}


def luma(rgb):
    return (rgb.astype(np.float32) / 255.0) @ np.array([0.299, 0.587, 0.114], np.float32)


def iou(m, g):
    return float((m & g).sum() / max(1, (m | g).sum()))


class Probe:
    """Runs RobustSAM's decoder by hand (mirrors Sam.predict) to get logits and every slot."""

    def __init__(self, R: RobustSAM):
        self.R, self.m, self.tf, self.dev = R, R.model, R.tf, R.device

    def encode(self, rgb):
        t = torch
        img = t.from_numpy(np.ascontiguousarray(rgb)).to(self.dev).permute(2, 0, 1).unsqueeze(0)
        self.size = img.shape[-2:]
        self.x = self.tf.apply_image_torch(img.float())
        with t.no_grad():
            emb, feats = self.m.image_encoder(self.m.preprocess(self.x))
        self.emb, self.feats = emb[0], feats[0][0]

    def prompt(self, box=None, pts=None):
        t = torch
        kw = {"points": None, "boxes": None, "masks": None}
        if box is not None:
            b = t.tensor([box], dtype=t.float32, device=self.dev)
            kw["boxes"] = self.tf.apply_boxes_torch(b, self.size)
            self.coords_in = kw["boxes"].reshape(-1, 2).cpu().numpy()
        else:
            p = t.tensor(pts, dtype=t.float32, device=self.dev)
            c = self.tf.apply_coords_torch(p, self.size).unsqueeze(0)
            kw["points"] = (c, t.ones((1, len(pts)), device=self.dev))
            self.coords_in = c[0].cpu().numpy()
        with t.no_grad():
            self.sparse, self.dense = self.m.prompt_encoder(**kw)

    def decode(self, multimask: bool, clear: bool):
        with torch.no_grad():
            low, iou_pred, _, _ = self.m.mask_decoder(
                image_embeddings=self.emb.unsqueeze(0), image_pe=self.m.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=self.sparse, dense_prompt_embeddings=self.dense,
                multimask_output=multimask, encoder_features=self.feats.unsqueeze(0).unsqueeze(0),
                clear=clear)
            up = self.m.postprocess_masks(low, input_size=self.x.shape[-2:], original_size=self.size)
        return up[0].cpu().numpy(), iou_pred[0].cpu().numpy()   # (C, H, W) logits, (C,)


def official_eval(R: RobustSAM, png: Path, box=None, pts=None) -> np.ndarray:
    """The body of third_party/RobustSAM/eval.py's loop, verbatim apart from variable names."""
    opt, gpu, model, sam_transform = R.opt, R.device, R.model, R.tf
    image = cv2.imread(str(png))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_t = torch.tensor(image, dtype=torch.uint8).unsqueeze(0).to(gpu)
    image_t = torch.permute(image_t, (0, 3, 1, 2))
    image_t_transformed = sam_transform.apply_image_torch(image_t.float())
    data_dict = {}
    if box is None:
        prompt = np.array(pts)
        input_label = torch.Tensor(np.ones(prompt.shape[0])).to(gpu)
        point_t = torch.Tensor(prompt).to(gpu)
        data_dict['image'] = image_t_transformed
        data_dict['point_coords'] = sam_transform.apply_coords_torch(point_t, image_t.shape[-2:]).unsqueeze(0)
        data_dict['point_labels'] = input_label.unsqueeze(0)
        data_dict['original_size'] = image_t.shape[-2:]
    else:
        box_t = torch.Tensor(np.array(box)).unsqueeze(0).to(gpu)
        data_dict['image'] = image_t_transformed
        data_dict['boxes'] = sam_transform.apply_boxes_torch(box_t, image_t.shape[-2:]).unsqueeze(0)
        data_dict['original_size'] = image_t.shape[-2:]
    with torch.no_grad():
        out = model.predict(opt, [data_dict], multimask_output=False, return_logits=False)
    return out[0]['masks'][0][0].cpu().numpy().astype(bool)


def demo_check(R: RobustSAM, out_dir: Path):
    """eval.py's own demo images and prompts (box and 3 points)."""
    d = THIRD_PARTY / "RobustSAM" / "demo_images"
    boxes = {"blur": [48, 38, 341, 289], "haze": [114, 61, 386, 266], "lowlight": [56, 47, 1190, 612], "rain": [1, 1, 252, 298]}
    pts = {"blur": [[131, 233], [186, 84], [266, 54]], "haze": [[182, 128], [152, 224], [309, 216]],
           "lowlight": [[415, 133], [913, 463], [1030, 297]], "rain": [[70, 65], [136, 172], [228, 187]]}
    rows = []
    for k in boxes:
        p = d / f"{k}.jpg"
        h, w = cv2.imread(str(p)).shape[:2]
        mb, mp = official_eval(R, p, box=boxes[k]), official_eval(R, p, pts=pts[k])
        rows.append(dict(image=k, H=h, W=w, mean_luma=round(float(luma(cv2.imread(str(p))[..., ::-1]).mean()), 3),
                         box_mask_frac=round(mb.mean(), 3), pts_mask_frac=round(mp.mean(), 3)))
    pd.DataFrame(rows).to_csv(out_dir / "demo_check.csv", index=False)
    return pd.DataFrame(rows)


def pick_cases(n_empty, n_ok, seed):
    out = []
    for prompt, f in (("box", "benchmark_all.csv"), ("3pt", "benchmark_3pt.csv")):
        d = pd.read_csv(REPO / "results" / f)
        d = d[d.method == "robustsam"].copy()
        d["prompt"] = prompt
        d["was_empty"] = d.pred_area == 0
        for src, g in d.groupby("source"):
            for want, n in ((True, n_empty), (False, n_ok)):
                gg = g[g.was_empty == want]
                # spread over levels: round-robin over levels with a seeded shuffle within each
                per = {lv: gg[gg.level == lv].sample(frac=1, random_state=seed) for lv in LEVELS}
                take, i = [], 0
                while len(take) < n and any(i < len(v) for v in per.values()):
                    for lv in LEVELS:
                        if i < len(per[lv]) and len(take) < n:
                            take.append(per[lv].iloc[i])
                    i += 1
                out += take
    return pd.DataFrame(out).reset_index(drop=True)


def overlay_grid(cases, imgs, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(cases)
    if not n:
        return
    cols = 4  # 2 cases per row, 2 panels each
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (c, (img, gt, logit)) in enumerate(zip(cases, imgs)):
        r, cc = divmod(k, 2)
        x1, y1, x2, y2 = c["box_x1"], c["box_y1"], c["box_x2"], c["box_y2"]
        H, W = gt.shape
        pad = max(x2 - x1, y2 - y1) * 1.5 + 20
        cx1, cy1 = int(max(0, x1 - pad)), int(max(0, y1 - pad))
        cx2, cy2 = int(min(W, x2 + pad)), int(min(H, y2 + pad))
        a, b = axes[r, cc * 2], axes[r, cc * 2 + 1]
        # brighten the shown image only so the eye can see it (model saw the raw one)
        vis = img[cy1:cy2, cx1:cx2].astype(np.float32)
        vis = np.clip(vis * (128.0 / max(1.0, vis.mean())), 0, 255).astype(np.uint8)
        a.imshow(vis)
        a.contour(gt[cy1:cy2, cx1:cx2], levels=[0.5], colors="lime", linewidths=1)
        if c["prompt"] == "box":
            a.add_patch(plt.Rectangle((x1 - cx1, y1 - cy1), x2 - x1, y2 - y1, fill=False, ec="red", lw=1))
        else:
            for p in str(c["points"]).split(";"):
                px, py = map(float, p.split(","))
                a.plot(px - cx1, py - cy1, "r*", ms=7)
        a.set_title(f"{c['image'][:26]}\n{c['level']} luma {c['luma_in']:.2f} gt {c['gt_area']}px", fontsize=6)
        lg = logit[cy1:cy2, cx1:cx2]
        b.imshow(np.clip(lg, -12, 6), cmap="RdBu_r", vmin=-12, vmax=12)
        b.contour(gt[cy1:cy2, cx1:cx2], levels=[0.5], colors="lime", linewidths=1)
        if (lg > 0).any():
            b.contour(lg > 0, levels=[0.5], colors="k", linewidths=1)
        b.set_title(f"logit max {c['max_logit_img']:.1f} (in GT {c['max_logit_gt']:.1f})\n"
                    f"IoU@-2 {c['iou_t-2']:.2f}  clear-path IoU {c['clear_iou']:.2f}", fontsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-empty", type=int, default=20)
    ap.add_argument("--n-ok", type=int, default=6)
    ap.add_argument("--n-plot", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "diag_empty")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    R = RobustSAM(a.device)
    P = Probe(R)
    cfg = dk.load_config()
    print("demo_images sanity check (official eval.py code):")
    print(demo_check(R, a.out).to_string(index=False))

    cases = pick_cases(a.n_empty, a.n_ok, a.seed)
    names = sorted(set(cases.image))
    man = pd.read_csv(REPO / "data" / "manifests" / "potholemix_all.csv")
    tmp = Path(tempfile.mkdtemp(prefix="diag_empty_"))
    man[man.image.isin(names)].to_csv(tmp / "m.csv", index=False)
    samples = {s.name: s for s in load_samples(tmp / "m.csv")}
    print(f"\n{len(cases)} cases from {len(names)} images")

    rows, keep = [], {}
    for ci, c in cases.iterrows():
        s = samples[c.image]
        g = next(x for x in s.instances if x.pothole_id == c.pothole_id)
        day = cv2.cvtColor(cv2.imread(str(s.image_path)), cv2.COLOR_BGR2RGB)
        img = day if c.level == "day" else dk.darken_uint8(day, c.level, cfg, s.name)
        H, W = img.shape[:2]
        box = [float(c.box_x1), float(c.box_y1), float(c.box_x2), float(c.box_y2)]
        assert box == [float(v) for v in g.box], f"box mismatch {c.image}#{c.pothole_id}"
        pts = None if c.prompt == "box" else [tuple(map(float, p.split(","))) for p in c.points.split(";")]

        P.encode(img)
        P.prompt(box=box if pts is None else None, pts=pts)
        lg, ip = P.decode(False, clear=False)
        lg = lg[0]
        mm, mip = P.decode(True, clear=False)
        cl, cip = P.decode(False, clear=True)
        cl = cl[0]
        gt = g.mask
        bx = np.zeros_like(gt)
        bx[int(box[1]):int(box[3]) + 1, int(box[0]):int(box[2]) + 1] = True

        png = tmp / "x.png"
        cv2.imwrite(str(png), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        off = official_eval(R, png, box=box if pts is None else None, pts=pts)

        # prompt coordinates: expected scale = 1024 / long side
        sc = 1024.0 / max(H, W)
        raw = np.array(pts if pts else [box[:2], box[2:]], np.float32)
        coord_err = float(np.abs(P.coords_in - raw * sc).max())
        pin = [bool(gt[int(round(y)), int(round(x))]) for x, y in pts] if pts else []
        mh, mw = cv2.imread(str(s.mask_path)).shape[:2]

        L = luma(img)
        ring = cv2.dilate(bx.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool) & ~bx
        r = dict(c[["image", "source", "pothole_id", "level", "prompt", "was_empty", "gt_area", "img_area",
                    "box_x1", "box_y1", "box_x2", "box_y2", "luma_in"]])
        r["points"] = c.get("points", "") if pts else ""
        r.update(
            H=H, W=W, gt_frac=g.area / (H * W), gt_side_px_at_1024=float(np.sqrt(g.area) * sc),
            pipeline_area=int((lg > 0).sum()), official_area=int(off.sum()),
            official_same=bool((off == (lg > 0)).all()),
            max_logit_img=float(lg.max()), max_logit_gt=float(lg[gt].max()), max_logit_box=float(lg[bx].max()),
            mean_logit_gt=float(lg[gt].mean()), iou_pred=float(ip[0]),
            mm_areas="/".join(str(int((m > 0).sum())) for m in mm), mm_iou_pred="/".join(f"{v:.2f}" for v in mip),
            mm_best_iou=max(iou(m > 0, gt) for m in mm), mm_any_nonempty=bool(any((m > 0).any() for m in mm)),
            mm_top_slot=int(np.argmax(mip)) + 1, mm_top_iou=iou(mm[int(np.argmax(mip))] > 0, gt),
            clear_area=int((cl > 0).sum()), clear_iou=iou(cl > 0, gt), clear_iou_pred=float(cip[0]),
            coord_err_px1024=coord_err, scale=sc, pts_in_gt="/".join(map(str, map(int, pin))),
            mask_file_resized=(mh, mw) != (H, W), mask_HW=f"{mh}x{mw}",
            luma_img=float(L.mean()), luma_box=float(L[bx].mean()),
            contrast_gt_vs_ring=float(L[ring].mean() - L[gt].mean()),
            pct_px_le_5=float((img.max(axis=2) <= 5).mean() * 100),
        )
        for t in THRESH:
            r[f"area_t{t:g}"] = int((lg > t).sum())
            r[f"iou_t{t:g}"] = iou(lg > t, gt)
        rows.append(r)
        keep[ci] = (img, gt, lg)
        if (ci + 1) % 40 == 0:
            print(f"  {ci + 1}/{len(cases)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(a.out / "cases.csv", index=False)
    for (src, prompt), g in df.groupby(["source", "prompt"]):
        idx = [i for i in g.index if g.loc[i, "was_empty"]][: a.n_plot]
        overlay_grid([df.loc[i] for i in idx], [keep[i] for i in idx],
                     a.out / f"overlays_{SRC_SHORT[src]}_{prompt}.png",
                     f"RobustSAM empty masks: {SRC_SHORT[src]}, {prompt} prompt "
                     "(left: image brightened for display, green=GT, red=prompt; right: logits, black=mask>0)")
    print(f"wrote {a.out}/cases.csv, demo_check.csv, overlays_*.png")


if __name__ == "__main__":
    main()
