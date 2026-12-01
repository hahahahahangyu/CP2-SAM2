# Results: full-size run, 2026-12-01

Run on the L40S with `cloud/run_full.sh`. Tables are in `results/tables_all/` and `results/tables_all_nightbox/`. CIs resample the reviewed groups of repeat images (see `grouping_2026-12-01.md`; corrections are in `data/groups/*_not_same.csv`).

## Data

- **Pothole Mix:** 1,183 images, 2,107 potholes, 651 groups.

  | Source | Potholes | Groups |
  |---|---|---|
  | CPRID | 1,445 | 389 |
  | pothole600 | 619 | 242 |
  | Web images | 43 | 20 |

- **NPD:** 1,183 dark images (test 280 + valid 570 + 333 deduplicated train), 2,206 boxes, 526 groups.
- **Sanity check:** the 186 old test images reproduce `results/benchmark.csv` exactly (all 4,120 rows, max IoU difference 0.0).

## The pooled average is misleading: sources behave in opposite ways

Mean IoU [95% CI] for SAM:

| Source | Day | Severe |
|---|---|---|
| pothole600 | 0.728 [0.686, 0.767] | 0.554 [0.532, 0.578] (drop −0.174) |
| Web images | 0.633 | 0.562 (drop −0.070) |
| CPRID | 0.502 [0.490, 0.513] | 0.600 [0.591, 0.610] (**rise** +0.098) |

Why CPRID "improves" in the dark:
- CPRID potholes are tiny: median 0.16% of the image, against 3.4% for pothole600. They come from a vehicle camera, seen at a distance.
- In daylight SAM under-segments them. Its median predicted/GT area is 0.53, so it outlines only part of each pothole.
- Darkness and noise make SAM grow its masks inside the box prompt. The median ratio rises 0.53 → 0.86 for CPRID, and 0.88 → 1.68 for pothole600, where it overshoots.
- For CPRID the growth happens to approach the annotated area. Only the largest quartile of CPRID potholes drops (0.558 → 0.524).
- So the CPRID gain is a box-filling artefact of tiny box-prompted targets, not real robustness. Report sources separately and do not headline the pooled numbers.

## Findings that hold everywhere

- **RobustSAM collapses in the dark in every source.**
  - pothole600: 0.725 → 0.258
  - CPRID: 0.433 → 0.072
  - Web images: 0.509 → 0.404
  - Pooled: −0.387 [−0.419, −0.356] at Severe.
- **Gamma and Zero-DCE help SAM at Severe.**
  - Pooled: +0.045 [0.041, 0.050] and +0.040 [0.036, 0.045].
  - pothole600: SAM 0.554 → Gamma 0.619.
  - CPRID: SAM 0.600 → Gamma 0.639.
  - Web images: no gain.
- **CLAHE hurts at Mild and Medium.** Pooled −0.036 and −0.030, and it is not significant at Severe.

## Real night (NPD, 1,183 images)

Centre-point prompt, box IoU minus SAM:

| Method | Difference |
|---|---|
| Gamma | −0.048 [−0.057, −0.039] |
| Zero-DCE | −0.041 [−0.050, −0.032] |
| CLAHE | +0.012 [0.002, 0.023], Wilcoxon on group means p = 0.79, not significant |

- **RobustSAM:** its point-prompt score is still invalid (it does not support single points).
- **Box prompt:** all SAM variants have box IoU 0.725–0.733; RobustSAM 0.671.
- **Sim-to-real gap confirmed at scale.** Gamma and Zero-DCE help on simulated Severe darkness but hurt on real night photos.

## Code changes in this run

- `methods.py`: SAM box prompts now use conf=0. Ultralytics was silently dropping masks scored ≤ 0.25 on one very dark CPRID image. No earlier run dropped one (the run would have raised an error), and the old results reproduce exactly.
- `analyze.py --by-source` adds per-source tables. It uses its own RNG, so the other tables are unchanged.
