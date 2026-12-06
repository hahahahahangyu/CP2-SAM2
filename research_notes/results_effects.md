# Results: blur, fog and rain (RobustSAM's own settings), 2026-12-06

Run on the L40S, 68 min. 1,183 Pothole Mix images, 2,107 potholes, 6 levels x 5 methods = 63,210 rows (`results/benchmark_effects.csv`). Tables: `results/tables_effects/`. CIs resample the reviewed groups of repeat images (651 groups).

## Setup

- Effects come from `scripts/degrade.py`, which copies RobustSAM's `data/augment.py` settings: motion blur (kernel up to 35 px), resampling blur (4x down and up), fog, rain, and its "low light" (pixels x 0.6-0.8).
- Same GT box prompt per pothole as the darkness benchmark; masks reused from daylight.
- **Sanity check:** daylight rows reproduce `results/benchmark_all.csv` exactly (10,535 rows, max IoU difference 0.0).

## Mean IoU per source

SAM / RobustSAM:

| Source | Day | Low light (x0.6-0.8) | Fog | Motion blur | Rain | Resample blur |
|---|---|---|---|---|---|---|
| pothole600 | 0.728 / 0.725 | 0.725 / 0.712 | 0.704 / **0.572** | 0.688 / 0.621 | 0.709 / **0.541** | 0.729 / 0.678 |
| CPRID | 0.502 / 0.433 | 0.496 / 0.442 | 0.476 / **0.328** | 0.482 / 0.396 | 0.489 / 0.379 | 0.514 / 0.430 |
| Web images (43 potholes) | 0.633 / 0.509 | 0.638 / 0.515 | 0.671 / 0.557 | 0.665 / 0.552 | 0.614 / 0.476 | 0.683 / 0.568 |

## Findings

1. **SAM is barely affected by RobustSAM's effects.** Pooled drop from day is at most −0.025 (fog −0.024, motion blur −0.025, rain −0.015, low light −0.005). Resampling blur does not hurt (+0.010, not significant after Holm).
2. **RobustSAM is worse than SAM under every effect** (pooled, Holm p < 0.001 except low light):

   | Effect | RobustSAM minus SAM |
   |---|---|
   | Fog | −0.142 [−0.161, −0.122] |
   | Rain | −0.128 [−0.147, −0.109] |
   | Motion blur | −0.081 [−0.096, −0.065] |
   | Resample blur | −0.075 [−0.092, −0.060] |
   | Low light (x0.6-0.8) | −0.044 [−0.063, −0.027], Holm p = 0.24 |

   - It also loses more than SAM relative to its own daylight score: fog −0.116, rain −0.092, motion blur −0.055 (SAM: −0.024, −0.015, −0.025).
   - Failure mode is under-segmentation and empty masks: empty masks rise from 8.5% (day) to 17.9% (fog); SAM never returns an empty mask.
3. **Its mild low light is harmless for everyone** (RobustSAM +0.002, SAM −0.005). Our calibrated Severe darkness is far harsher (RobustSAM 0.133, SAM 0.586), which explains why the paper's "low light" result does not carry over.
4. **Enhancers:** small effects only. CLAHE is +0.009 to +0.019 over SAM on most effects (as in daylight, +0.018), so it is not a weather-specific gain. Zero-DCE is slightly worse everywhere (−0.011 to −0.017). Gamma helps only under fog (+0.013).

## Caveats

- Synthetic effects only; no real fog or rain pothole photos.
- Fog is very dense on many images (contact sheet: `runs/effects_review/contact_sheet.png`); some potholes are almost invisible.
- Motion blur strength is random per image (kernel 3-35 px) and can smear a pothole past its mask.
- One strength per effect, as in RobustSAM; ViT-B for both models (the paper's tables appear to use ViT-L).
- RobustSAM's own fog seed was fixed (1234); ours is per image, so fog differs between images.
- Web images: only 43 potholes / 20 groups, wide CIs; SAM scores rise slightly under fog and blur there.
