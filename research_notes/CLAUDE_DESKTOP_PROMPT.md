# Context prompt for Claude Desktop

Paste everything below the line into a new Claude Desktop chat, or into a Project's instructions.

---

You are helping me write up my final-year project (FYP), "CP2-SAM2". All experiments are finished and the results are final; do not suggest re-running the benchmark unless I ask. The deadline is 31 December 2026. I now need help with the report: structure, writing, tables, figures, and defending the method to my supervisor and examiners. Code and results are in my GitHub repo hahahahahangyu/CP2-SAM2 (branch main).

## What the project is

**Research question:** does the Segment Anything Model (SAM) still outline potholes correctly when the road is dark, and which fix works best?

**Gap:** SAM has been tested on potholes in daylight. RobustSAM and low-light enhancers have been tested on general scenes. No study measures how SAM's pothole masks degrade with darkness, or which low-light fix works best for road damage.

**Practical value:** inspection vans and dashcams often drive at dusk or night. The project shows whether SAM-based labelling or inspection can be trusted after dark.

**Type of study:** a zero-shot benchmark. There is no training, no new photos and no own data collection: only public datasets and released weights are used.

**Why this topic:** it replaced my earlier FYP direction (pothole size measured with an ArUco marker and YOLO-seg). My supervisor's feedback made that hard to defend: a marker on the road is impractical, and collecting about 1,000 own images was not realistic in the time left.

## Method

### Five methods

Each pothole gets the same box prompt in every method.

1. Plain SAM ViT-B
2. CLAHE, then SAM
3. Adaptive gamma, then SAM
4. Zero-DCE, then SAM
5. RobustSAM-B (CVPR 2024), a SAM variant trained for degraded images

### Data

- **Pothole Mix (SHREC 2022):** all splits, 1,183 daylight images with hand-drawn masks, 2,107 potholes. No model was fitted on it, so every split is valid test data. Three sources:

  | Source | Potholes | What they look like |
  |---|---|---|
  | pothole600 | 619 | close-up, larger potholes |
  | CPRID | 1,445 | from a vehicle camera; tiny, median 0.16% of the image |
  | Web images | 43 | too few for firm conclusions |

- **NPD (Nighttime Pothole Dataset):** 1,183 real dark images, 2,206 boxes. It has boxes only, so I score it at box level: the box around the predicted mask against the labelled box.

### Scoring and statistics

- **Score:** IoU of each mask against the daylight mask. Degradations do not move pixels, so the daylight mask stays valid.
- **CIs:** 95% bootstrap with 2,000 resamples, resampling **groups of repeat images** (651 groups, reviewed by hand). Pothole Mix and NPD contain many photos of the same pothole or scene, so image-level CIs would be too narrow.
- **Tests:** paired Wilcoxon, Holm-corrected.

### Two phases of conditions

1. **Our darkness: Mild, Medium, Severe.**
   - Made with Lv, Li & Lu's model (`I = β(αI)^γ`) plus CBDNet sensor noise.
   - Calibrated so the mean brightness matches real NPD night images (p75, median, p25).
2. **RobustSAM's own five effects.**
   - Low light (pixels × 0.6–0.8), fog, motion blur, rain, resampling blur.
   - Settings copied from RobustSAM's own `data/augment.py`.

### Why darkness first and RobustSAM's effects second

- The research question is about night inspection, so darkness is the main condition.
- Darkness can be checked against real photos: the levels are calibrated to NPD, and NPD is a real-night test. No labelled pothole dataset has real fog or rain.
- RobustSAM's "low light" (× 0.6–0.8) is far brighter than a real night road, so it could not answer the question.
- RobustSAM then collapsed in our darkness. That raised a fair objection: did we choose conditions it was never trained for? Phase 2 is the fairness check. With RobustSAM's own effects, from its own code, it still scores below SAM under every one. So its poor result is not caused by our choice of conditions.

## Results (mean IoU)

### Phase 1: darkness

Pooled over all 2,107 potholes:

| Method | Day | Mild | Medium | Severe |
|---|---|---|---|---|
| SAM | 0.571 | 0.555 | 0.570 | 0.586 |
| CLAHE + SAM | 0.589 | 0.519 | 0.540 | 0.580 |
| Gamma + SAM | 0.570 | 0.561 | 0.591 | 0.631 |
| Zero-DCE + SAM | 0.553 | 0.558 | 0.590 | 0.626 |
| RobustSAM | 0.521 | 0.213 | 0.159 | 0.133 |

**The pooled numbers must not be headlined.** The sources move in opposite directions:

| Source | SAM, day → Severe | RobustSAM, day → Severe |
|---|---|---|
| pothole600 | 0.728 → 0.554 | 0.725 → 0.258 |
| CPRID | 0.502 → 0.600 (a rise) | 0.433 → 0.072 |
| Web images | 0.633 → 0.562 | 0.509 → 0.404 |

- **Why CPRID rises: an artefact, not robustness.**
  - CPRID potholes are tiny.
  - In daylight SAM under-fills them (median predicted/true area 0.53).
  - Darkness and noise make SAM fill more of the box prompt (0.86), which happens to approach the true outline.
  - Only the largest quarter of CPRID potholes drops in the dark.
- **RobustSAM collapses in the dark in every source.** Pooled drop at Severe: −0.387. It fails by under-segmenting and giving empty masks.
- **Gamma and Zero-DCE help SAM at Severe:** +0.045 and +0.040 over SAM. On pothole600, Gamma lifts SAM from 0.554 to 0.619.
- **CLAHE hurts at Mild and Medium.**
- **Noise ablation (first run):**
  - With the noise switched off, SAM at Severe is 0.652, against 0.653 in daylight. So SAM's drop comes from sensor noise, not from darkness.
  - RobustSAM without noise is still low (0.352 vs 0.707 in daylight). Its drop comes from the darkness itself.
- **Failure modes:** SAM over-segments in the dark, spilling over the noisy road. RobustSAM under-segments.

### Phase 2: RobustSAM's own effects (pooled)

| Method | Day | Low light | Fog | Motion blur | Rain | Resample blur |
|---|---|---|---|---|---|---|
| SAM | 0.571 | 0.566 | 0.547 | 0.546 | 0.556 | 0.581 |
| CLAHE + SAM | 0.589 | 0.584 | 0.566 | 0.548 | 0.565 | 0.597 |
| Gamma + SAM | 0.570 | 0.557 | 0.560 | 0.545 | 0.559 | 0.581 |
| Zero-DCE + SAM | 0.553 | 0.552 | 0.535 | 0.529 | 0.541 | 0.566 |
| RobustSAM | 0.521 | 0.523 | 0.405 | 0.465 | 0.429 | 0.505 |

- **RobustSAM minus SAM:**
  - Fog −0.142, rain −0.128, motion blur −0.081, resample blur −0.075. All have Holm p < 0.001.
  - Low light −0.044, not significant.
- **SAM barely changes:** its drop from daylight is at most −0.025.
- **RobustSAM fails by giving empty masks:** they rise from 8.5% in daylight to 17.9% under fog.
- **Enhancers make little difference here.** CLAHE's +0.01 to +0.02 equals its daylight gain.

### Real night (NPD, box IoU)

| Method | Box prompt | Point prompt |
|---|---|---|
| SAM | 0.730 | 0.330 |
| CLAHE + SAM | 0.733 | 0.342 |
| Gamma + SAM | 0.725 | 0.282 |
| Zero-DCE + SAM | 0.728 | 0.289 |
| RobustSAM | 0.671 | invalid |

- **Sim-to-real gap:** Gamma and Zero-DCE help on simulated darkness but hurt on real night photos. With the point prompt, they are −0.048 and −0.041 against SAM.
- **CLAHE:** its +0.012 is not significant.

### Main conclusions

1. RobustSAM never beats plain SAM on these potholes. It falls far behind in darkness, and also under its own fog, rain and blur.
2. Plain SAM is fairly robust to blur, fog and rain. Its weakness in the dark is sensor noise.
3. Gamma and Zero-DCE help on simulated darkness, but the gain does not transfer to real night photos. No enhancer is a reliable fix.
4. Results must be reported per source.

## Caveats you must respect when helping me write

- **RobustSAM point prompts:** RobustSAM does not support single-point prompts. It returns empty masks for them even in daylight (74% empty). Never present its point-prompt night score as a night result; compare it with the box prompt only.
- **First run:** the first, smaller run (186 test images, mostly pothole600) had RobustSAM above SAM in daylight (0.707 vs 0.653). On the full set they tie on pothole600 (0.725 vs 0.728). The full run supersedes the first one, apart from the noise ablation, which was only run on the first set.
- **Synthetic effects:** fog, rain and blur are synthetic. Fog is very dense on many images, and the motion-blur strength varies per image.
- **Model size:** ViT-B is used for both SAM and RobustSAM. The RobustSAM paper appears to use ViT-L.
- **NPD:** the images are Roboflow 640×640 stretches, and the score is box-level only.
- **Severe level:** Severe is at luma 0.087, slightly brighter than the NPD p25 (0.081), because of the noise floor.
- **Figures:** the figures in `results/figures/` are from the first run and need remaking from the final tables.

## Where things are in the repo

| What | Where |
|---|---|
| Overview | `README.md` |
| Results page | `results/all_results_page.html` |
| Darkness tables | `results/tables_all/` |
| Real night tables | `results/tables_all_nightbox/` |
| Effects tables | `results/tables_effects/` |
| First run | `results/tables/` |
| Results notes | `research_notes/results_2026-11-19.md` (first run), `results_2026-12-01_full.md`, `results_effects.md` |
| Design and grouping | `research_notes/benchmark_design.md`, `grouping_2026-12-01.md` |

## How to help me

- Use only the numbers above, or ones I paste from the repo. Do not invent results or citations.
- When a claim depends on a caveat, put the caveat next to it.
- Write in clear, plain academic English.
