# CP2-SAM2: Does SAM still outline potholes in the dark?

A zero-shot benchmark for a final-year project. It asks how well SAM's pothole masks hold up as images get darker, and which low-light fix works best for road damage. There is no training and no new photos: only public datasets and released weights are used.

This project replaces an earlier version that measured pothole size with an ArUco marker and YOLO-seg ([capstone-sample](https://github.com/hahahahahangyu/capstone-sample), branch `milestone-3-yolo-seg`). That direction was dropped because a marker on the road isn't practical.

**Status (2026-12-08): all experiments are finished.** The results below are final; what is left is the report.

**Results page:** open [`results/all_results_page.html`](results/all_results_page.html) in a browser. It compares all five methods, RobustSAM included, under every condition, with a filter for each image source.

## What was tested

### Five methods

Every method gets the same box prompt around each pothole.

1. Plain SAM ViT-B
2. CLAHE, then SAM
3. Adaptive gamma, then SAM
4. Zero-DCE, then SAM
5. RobustSAM-B (Chen et al., CVPR 2024): a SAM variant trained for degraded images

### Data and scoring

- **Pothole Mix (SHREC 2022):** all splits, 1,183 daylight images with hand-drawn masks, 2,107 potholes. Three sources:

  | Source | Potholes | Notes |
  |---|---|---|
  | pothole600 | 619 | close-up, larger potholes |
  | CPRID (`cracks-and-potholes-in-road`) | 1,445 | from a vehicle camera; tiny potholes (median 0.16% of the image) |
  | Web images (`cnr-road-dataset`) | 43 | too few for firm conclusions |

- **Score:** IoU of each mask against the daylight mask. Degradations do not move pixels, so the daylight mask stays valid.
- **Statistics:**
  - 95% bootstrap CIs (2,000 resamples) that resample groups of repeat images (651 groups, reviewed by hand), not single images.
  - Paired Wilcoxon tests with Holm correction.
- **Real night check (NPD):** 1,183 dark images, 2,206 boxes. NPD has boxes only, so it is scored at box level: the box around SAM's mask against the labelled box.

### Two sets of conditions

| Phase | Conditions | How they were made |
|---|---|---|
| 1. Our darkness | Mild, Medium, Severe | Lv, Li & Lu Eq. 1 (`I = β(αI)^γ`) plus CBDNet sensor noise, calibrated to the brightness of real NPD night images (p75, median, p25) |
| 2. RobustSAM's own effects | low light (pixels × 0.6–0.8), fog, motion blur, rain, resampling blur | the settings copied from RobustSAM's `data/augment.py` (`scripts/degrade.py`) |

### Why darkness was tested first, and RobustSAM's effects second

- **The question is about night.** The project is about road inspection after dark (vans, dashcams). Darkness is the main condition; blur, fog and rain are side questions.
- **Darkness can be checked against real photos.** The levels were fitted to real NPD night brightness, and NPD gives a real-night test. No pothole dataset has real fog or rain with labels, so those effects stay synthetic.
- **RobustSAM's "low light" is too mild for night.** Multiplying pixels by 0.6–0.8 leaves an image far brighter than a night road. It could not answer the research question.
- **The effects run is a fairness check.** RobustSAM collapsed in our darkness, which raised a fair objection: maybe we chose conditions it was never trained for. So we re-ran everything with RobustSAM's own five effects, taken from its own code. It still scores below SAM under every one, so its poor result is not caused by our choice of effects.

## Results

### 1. Darkness (Pothole Mix, mean IoU)

All 2,107 potholes pooled:

| Method | Day | Mild | Medium | Severe |
|---|---|---|---|---|
| SAM | 0.571 | 0.555 | 0.570 | 0.586 |
| CLAHE + SAM | 0.589 | 0.519 | 0.540 | 0.580 |
| Gamma + SAM | 0.570 | 0.561 | 0.591 | **0.631** |
| Zero-DCE + SAM | 0.553 | 0.558 | 0.590 | 0.626 |
| RobustSAM | 0.521 | 0.213 | 0.159 | **0.133** |

**Report this per source, not pooled.** The sources move in opposite directions in the dark:

| Source | SAM, day → Severe | RobustSAM, day → Severe |
|---|---|---|
| pothole600 | 0.728 → 0.554 | 0.725 → 0.258 |
| CPRID | 0.502 → **0.600** (a rise) | 0.433 → 0.072 |
| Web images | 0.633 → 0.562 | 0.509 → 0.404 |

- **The CPRID rise is an artefact, not robustness.** In daylight SAM under-fills these tiny potholes (median predicted/true area 0.53). Darkness and noise make it fill more of the box prompt (0.86), which happens to approach the true outline.
- **RobustSAM collapses in the dark in every source.** Pooled drop at Severe: −0.387 [−0.419, −0.356].
- **Gamma and Zero-DCE help SAM at Severe.** Gain over SAM: +0.045 and +0.040.
  - pothole600: SAM 0.554 → Gamma 0.619.
- **CLAHE hurts at Mild and Medium.**
- **SAM's drop comes from sensor noise, not from darkness.** With noise switched off, SAM at Severe is 0.652, against 0.653 in daylight (first-run noise ablation). RobustSAM's drop comes from the darkness itself.

### 2. RobustSAM's own effects (Pothole Mix, mean IoU, pooled)

| Method | Day | Low light ×0.6–0.8 | Fog | Motion blur | Rain | Resample blur |
|---|---|---|---|---|---|---|
| SAM | 0.571 | 0.566 | 0.547 | 0.546 | 0.556 | 0.581 |
| CLAHE + SAM | 0.589 | 0.584 | 0.566 | 0.548 | 0.565 | 0.597 |
| Gamma + SAM | 0.570 | 0.557 | 0.560 | 0.545 | 0.559 | 0.581 |
| Zero-DCE + SAM | 0.553 | 0.552 | 0.535 | 0.529 | 0.541 | 0.566 |
| RobustSAM | 0.521 | 0.523 | **0.405** | 0.465 | **0.429** | 0.505 |

RobustSAM minus SAM, same potholes:

| Condition | Difference [95% CI] | Holm p |
|---|---|---|
| Fog | −0.142 [−0.161, −0.122] | < 0.001 |
| Rain | −0.128 [−0.147, −0.109] | < 0.001 |
| Motion blur | −0.081 [−0.096, −0.065] | < 0.001 |
| Resample blur | −0.075 [−0.092, −0.060] | < 0.001 |
| Low light ×0.6–0.8 | −0.044 [−0.063, −0.027] | 0.24 (not significant) |

- SAM barely changes under these effects: its drop from daylight is at most −0.025.
- RobustSAM loses much more than SAM does: −0.116 from daylight under fog, against −0.024 for SAM. It fails by under-segmenting, and empty masks rise from 8.5% in daylight to 17.9% under fog.
- RobustSAM's mild low light hurts no one. Our Severe level is far harsher, which is why the paper's low-light result does not carry over.
- Enhancers make little difference here. CLAHE's +0.01 to +0.02 is the same as its daylight gain.

### 3. Real night (NPD, box IoU)

| Method | Box prompt | Centre-point prompt |
|---|---|---|
| SAM | 0.730 | 0.330 |
| CLAHE + SAM | 0.733 | 0.342 |
| Gamma + SAM | 0.725 | 0.282 |
| Zero-DCE + SAM | 0.728 | 0.289 |
| RobustSAM | 0.671 | not valid (see caveats) |

- **The simulation does not match real night.**
  - Gamma and Zero-DCE help on simulated Severe darkness but hurt on real night photos. With the point prompt, Gamma is −0.048 and Zero-DCE −0.041 against SAM.
  - CLAHE's +0.012 is not significant.
- **RobustSAM is also behind SAM on real night photos** with a box prompt.

### 4. Extra: 3-point prompt, SAM vs RobustSAM (Pothole Mix, mean IoU, pooled)

RobustSAM was trained only with 3 random positive points inside the object mask, never with a single point (`train_ddp.py --num_points 3`, `dataset.py get_prompt`). This extra run gives both models that prompt. The box prompt stays the main result.

Each pothole gets 3 random pixels inside its daylight mask, seeded per pothole. Both models get the same points at every level. All 1,183 images were used.

| Method | Day | Mild | Medium | Severe |
|---|---|---|---|---|
| SAM | 0.460 | 0.164 | 0.091 | 0.032 |
| RobustSAM | 0.295 | 0.106 | 0.083 | 0.060 |
| RobustSAM minus SAM | −0.165 | −0.057 | −0.008 | +0.028 |
| RobustSAM empty masks | 28.4% | 55.9% | 60.6% | 64.5% |

SAM never returned an empty mask.

| Source | RobustSAM empty, day → Severe | RobustSAM vs SAM, day | RobustSAM vs SAM, Severe |
|---|---|---|---|
| pothole600 | 3.6% → 36.8% | 0.547 vs 0.520 | 0.142 vs 0.067 |
| CPRID | 39.4% → 77.4% | 0.185 vs 0.432 | 0.020 vs 0.014 |
| Web images | 16.3% → 25.6% | 0.375 vs 0.548 | 0.240 vs 0.154 |

- **Three points help, but they do not fix RobustSAM.** Its daylight empty rate falls from 74% (one point, 60-image check) to 28%. It still fails on many potholes, mostly on CPRID, and more so in the dark.
- **RobustSAM is behind SAM in daylight and at Mild.** At Severe it is ahead by +0.028 [+0.021, +0.036], but both scores are near zero, and the grouped Wilcoxon test is not significant (Holm p = 0.12). At Medium the CI includes zero (−0.008 [−0.019, +0.003]), but the Wilcoxon test is significant (Holm p < 0.001). The CI and the test disagree at both levels, so treat Medium and Severe as no clear difference.
- **pothole600 is the exception.** There RobustSAM matches or beats SAM at every level, but the CIs are wide (242 groups).
- **A point prompt is much worse than a box in the dark.** With a box, SAM stays near 0.57 at every level. With 3 points, it falls to 0.03 at Severe.
- **The box prompt is not unfair to RobustSAM.** One could argue that boxes put RobustSAM at a disadvantage, because its released training code uses points only. But its official code supports box prompts (README demo `eval.py --bbox`, the same wiring as our benchmark), and it is built on SAM, which handles boxes. On our data RobustSAM scored higher with a box than with its own 3-point training prompt at every level:

  | RobustSAM | Day | Mild | Medium | Severe |
  |---|---|---|---|---|
  | Box | 0.521 | 0.213 | 0.159 | 0.133 |
  | 3 points | 0.295 | 0.106 | 0.083 | 0.060 |

  So under both prompts, plain SAM is as good as or better than RobustSAM overall. The one exception is pothole600, where RobustSAM matches or beats SAM with 3 points.

### 5. Why RobustSAM returns empty masks

A pixel joins the mask when the model's raw score (logit) is above 0, a 50% chance. This cut-off was never changed: every number in this README uses 0. `scripts/diag_robustsam_empty.py` re-ran 120 empty cases from the full runs (20 per source and prompt) plus 36 non-empty ones, and read the scores before the cut-off.

| Check | Result |
|---|---|
| Our pipeline vs RobustSAM's own `eval.py` code | Same empty masks in all 120 cases. The only differences were 1–60 pixels on non-empty masks (GPU rounding). On RobustSAM's own 4 demo images the model gives proper masks, so the weights load correctly. |
| Prompt coordinates after resizing to 1024 | Correct, within 0.4 px. All 3 points fall inside the pothole. No mask file was resized. |
| Other mask candidates | The single mask is slot 0 of the robust decoder, the only slot RobustSAM was trained on (`multimask_output=False`). The other 3 slots were empty in all 120 cases. Its predicted-IoU score is a flat 0.45, so it cannot pick a better mask either. |
| Raw scores | Near misses. The top score in the image has a median of −0.2 to −1.3, and 75–100% of empties are within 2 of the cut-off. None is below −8. |
| Lower cut-off (−2, diagnostic only) | Mean IoU 0.67 on pothole600 with a box, but only about 0.3 on CPRID and web: on small potholes the model is also unsure *where* the pothole is. Choosing a cut-off from these images would be tuning on the test set, so it is not used. |

The empty rate is driven by pothole size, and darkness makes it worse (box prompt, all 2,107 potholes; size = pothole width as a share of image width):

| Pothole size | Day | Mild | Medium | Severe |
|---|---|---|---|---|
| < 5% | 20% | 67% | 84% | 92% |
| 5–10% | 0% | 22% | 35% | 43% |
| 10–20% | 0% | 6% | 10% | 13% |
| > 20% | 0% | 0% | 1% | 2% |

62% of CPRID potholes are under 5%; pothole600 has none. That is why CPRID is hit hardest.

### 6. Extra: 3-point prompt under RobustSAM's own effects (Pothole Mix, mean IoU)

The same 3 points as section 4, on the effect images of section 2. All 1,183 images.

| Condition | SAM | RobustSAM | RobustSAM minus SAM [95% CI] | RobustSAM empty |
|---|---|---|---|---|
| Day | 0.460 | 0.295 | −0.165 [−0.191, −0.138] | 28.4% |
| Low light ×0.6–0.8 | 0.450 | 0.289 | −0.161 [−0.185, −0.136] | 29.0% |
| Fog | 0.312 | 0.200 | −0.111 [−0.134, −0.089] | 41.1% |
| Motion blur | 0.350 | 0.265 | −0.085 [−0.111, −0.062] | 27.6% |
| Rain | 0.345 | 0.218 | −0.126 [−0.159, −0.093] | 34.2% |
| Resample blur | 0.403 | 0.283 | −0.120 [−0.148, −0.091] | 27.5% |

All differences have Holm p < 0.001. SAM never returned an empty mask.

RobustSAM minus SAM by source (grouped-bootstrap 95% CI):

| Source | Prompt | Day | Fog | Motion blur | Rain | Resample blur |
|---|---|---|---|---|---|---|
| pothole600 | 3 points | +0.027 [−0.008, +0.060] | +0.033 [0.000, +0.067] | **+0.081** [+0.054, +0.107] | **+0.130** [+0.101, +0.163] | **+0.071** [+0.038, +0.106] |
| pothole600 | box | −0.003 | −0.132 | −0.067 | −0.168 | −0.050 |
| CPRID | 3 points | −0.247 | −0.175 | −0.155 | −0.236 | −0.202 |
| CPRID | box | −0.069 | −0.147 | −0.086 | −0.110 | −0.085 |
| Web images | 3 points | −0.173 | −0.053 [−0.114, +0.029] | −0.140 | −0.124 | −0.121 |

- **Pooled, RobustSAM is behind SAM under all five of its own effects** with the 3-point prompt, as it is with a box (section 2).
- **pothole600 with 3 points is the one place where RobustSAM's training shows.** There it beats SAM under rain, motion blur and resample blur. With a box it loses on pothole600 too, because SAM with a box barely drops.
- **CPRID decides the pooled result.** It holds 1,445 of the 2,107 potholes, mostly small ones, and RobustSAM is behind there under every effect and prompt.
- **60-image check:** `scripts/diag_3pt_conditions.py` ran all nine conditions on 60 images (20 per source, one per duplicate group). It agreed in direction everywhere except rain, where it showed no clear difference (−0.021 [−0.086, +0.042]). The full run settles rain: worse pooled, better on pothole600. 60 images are enough to explain the empty masks (the cause is the same in almost every case), but not to rank the models.

### 7. SAM vs RobustSAM by pothole size, and on real night photos

`scripts/size_and_night.py` reads the finished runs (no model is run). Size is the pothole's width as a share of the image width. RobustSAM minus SAM, same potholes, 95% CI from the grouped bootstrap:

| Box prompt | Under 5% | 5–10% | 10–20% | Over 20% |
|---|---|---|---|---|
| Pothole Mix, daylight: SAM / RobustSAM | 0.480 / 0.341 | 0.525 / 0.560 | 0.728 / 0.722 | 0.624 / 0.654 |
| Pothole Mix, daylight: difference | −0.139 [−0.166, −0.114] | +0.035 [+0.021, +0.046] | −0.006 [−0.038, +0.016] | +0.030 [+0.005, +0.051] |
| Pothole Mix, Mild darkness: difference | −0.460 | −0.222 | −0.327 | −0.165 |
| NPD real night: difference | −0.188 [−0.314, −0.113] | −0.158 [−0.212, −0.108] | −0.074 [−0.096, −0.053] | 0.000 [−0.014, +0.014] |

- **Small potholes explain the daylight and effects gap.** RobustSAM falls far behind SAM on potholes under 5% of the width and is close to SAM on larger ones. Small potholes are hard for SAM too (0.48 against 0.73 at 10–20%), but much harder for RobustSAM.
- **It is about size, not CPRID.** On CPRID's own 5–10% and 10–20% potholes, RobustSAM is slightly ahead with a box (+0.038, +0.043). With 3 points a smaller CPRID-only gap remains at the same size (10–20%: −0.083 on CPRID, 0.000 on pothole600).
- **Darkness hurts RobustSAM at every size**, small potholes most.
- **Real night photos (NPD, box):** SAM 0.730, RobustSAM 0.671, difference −0.059 [−0.077, −0.041] over 2,206 potholes in 526 groups. Same size pattern as the simulation. RobustSAM's empty masks are rare there (1.5%), because most NPD potholes are large in the frame. NPD is scored at box level, and 3 points were not tested on it (no outlines).
- **Check with each real pothole counted once.** Pothole600 photographs some potholes many times (over 20%: 213 potholes in 36 groups). Counting each repeat-image group once (the `*_group` columns) keeps the main finding: under 5%, −0.098 [−0.120, −0.075]; real night, −0.047 [−0.059, −0.036]. One reading changes: at 10–20% the daylight box gap becomes −0.051 [−0.075, −0.028]. So "RobustSAM is level with SAM on mid-sized potholes" is not firm; "it falls furthest behind on small potholes" is.

### Main conclusions

1. With a box prompt, RobustSAM never beats plain SAM on these potholes. It falls far behind in darkness, and also under its own fog, rain and blur. With its own 3-point training prompt it scores lower still, and it is behind SAM in daylight and at Mild, with no clear difference at Medium and Severe (section 4). So the box comparison is not unfair to it. Under its own fog, rain and blur with its own 3-point prompt, it is also behind SAM pooled (section 6); only on pothole600 does it win there.
2. Plain SAM is fairly robust to blur, fog and rain. Its weakness in the dark is sensor noise.
3. Simple enhancers (gamma, Zero-DCE) help on simulated darkness, but the gain does not transfer to real night photos. No enhancer is a reliable fix.
4. Results must be reported per source: pooled numbers hide opposite trends.
5. RobustSAM's empty masks are low confidence, not a pipeline bug: its scores peak just below the 0 cut-off, mostly on small potholes, and darkness makes it worse (section 5).
6. RobustSAM's daylight gap comes from small potholes, and the result holds on real night photos (NPD, box prompt), with the same size pattern (section 7).

### Caveats

- **RobustSAM point prompts:** With a single-point prompt, which it was not trained on (it was trained with three points), RobustSAM returned empty masks 74% of the time even in daylight. Never report its point-prompt night score as a night result.
- **RobustSAM fails even with its own prompt:** even with its own 3-point training prompt, RobustSAM returned empty masks on potholes: 28% of them in daylight and 65% at Severe (section 4). The empty masks are not only a prompt-format problem. Section 5 shows they are near misses at the 0 cut-off, mostly on small potholes.
- **First run:** on the first, smaller run (186 test images, mostly pothole600), RobustSAM scored higher than SAM in daylight (0.707 vs 0.653). On the full set they tie on pothole600 (0.725 vs 0.728).
- **Synthetic effects:** fog, rain and blur are synthetic. Fog is very dense on many images, and the motion-blur strength varies per image.
- **Model size:** ViT-B is used for both models. The RobustSAM paper's tables appear to use ViT-L.
- **NPD:** images are stretched to 640×640, and scoring is box-level only.
- **Severe level:** Severe sits at luma 0.087, slightly brighter than the NPD p25 (0.081), because of the noise floor.
- **Figures:** `results/figures/` was made from the first 186-image run. Remake it from the final tables before using it in the report.

### Where the numbers are

| What | Where |
|---|---|
| Darkness, full run | `results/tables_all/`, notes in [`research_notes/results_2026-12-01_full.md`](research_notes/results_2026-12-01_full.md) |
| Real night, box prompt | `results/tables_all_nightbox/` |
| RobustSAM's effects | `results/tables_effects/`, notes in [`research_notes/results_effects.md`](research_notes/results_effects.md) |
| 3-point prompt (extra) | `results/benchmark_3pt.csv`, `results/tables_3pt/` (incl. `empty_rate.csv`), 60-image check `results/diag_3pt.csv` |
| Why RobustSAM returns empty masks | `results/diag_empty/cases.csv`, `demo_check.csv` (overlay PNGs are git-ignored; rerun the script to make them) |
| 3-point prompt under RobustSAM's effects | `results/benchmark_3pt_effects.csv`, `results/tables_3pt_effects/` (incl. `vs_sam_by_source_both_prompts.csv`, box and 3 points) |
| 60-image check, all conditions | `results/diag_3pt_conditions/rows.csv`, `summary.csv` |
| Size comparison and real night, paired | `results/tables_size_night/` (`size_gap.csv`, `size_gap_by_source_day.csv`, `night_box.csv`; `*_group` columns count each group once) |
| Data behind the results page | `results/page_data/` |
| First run and noise ablation | `results/tables/`, `results/ablation_noise.csv`, notes in [`research_notes/results_2026-11-19.md`](research_notes/results_2026-11-19.md) |
| Repeat-image groups | `data/groups/`, notes in [`research_notes/grouping_2026-12-01.md`](research_notes/grouping_2026-12-01.md) |

The original plan and statistics are in [`research_notes/benchmark_design.md`](research_notes/benchmark_design.md).

## Layout

```
configs/levels.json          darkness levels (α, β, γ) + noise; fitted by darken.py calibrate
scripts/
  darken.py                  Eq.1 + CBDNet noise; `write`, `luma`, `calibrate` commands
  degrade.py                 RobustSAM's blur/fog/rain/low-light effects (needs .venv-degrade)
  potholemix.py              GT masks, one box per pothole (≥100 px)
  make_manifest.py           list of all Pothole Mix images with potholes, all splits
  group_duplicates.py        groups of repeat images, for grouped bootstrap CIs
  methods.py                 enhancers (none/CLAHE/gamma/Zero-DCE) + segmenters (SAM, RobustSAM)
  benchmark.py               methods × levels → CSV (resumable; --effects-dir for the effects)
  night_check.py             NPD box-level check
  analyze.py                 CIs, paired tests, size and source breakdowns → results/tables*/
  figures.py                 report figures
  ablation_noise.py          Severe darkness with and without noise
  diag_robustsam_prompts.py  shows RobustSAM fails on single-point prompts
  diag_robustsam_3pt.py      1-point vs 3-point prompt, SAM and RobustSAM, 60 images
  benchmark_3pt.py           3-point prompt run, SAM + RobustSAM, all levels (extra table; --effects-dir for the effects)
  diag_robustsam_empty.py    why RobustSAM's masks are empty: raw scores, all candidates, official eval.py, overlays
  size_and_night.py          SAM vs RobustSAM by pothole size, and paired on NPD real night (reads finished runs)
  diag_3pt_conditions.py     60 images, 3 points, darkness + RobustSAM's effects, with empty-mask diagnostics
  check_env.py               loads every model once (run after setup)
data/manifests/              image lists (potholemix_all.csv is the full run)
data/groups/                 repeat-image groups and hand corrections
docs/RUN_ON_CLOUD.md         step-by-step guide for the cloud GPU run
cloud/                       GPU setup and run scripts (run_full.sh is the full run)
results/                     raw CSVs, tables, figures, results pages
research_notes/              design, results notes, handoff
legacy/capstone-sample/      original sam_baseline.py + prepare_potholemix.py (reference only)
```

Datasets, weights, third-party code and overlay images are git-ignored.

## Running

**Mac (MPS):** use this for small runs. RobustSAM is optional here.

```bash
pip install torch torchvision && pip install -r requirements.txt
export POTHOLEMIX_ROOT="$HOME/Documents/fyp datasets/SHREC2022/Pothole-Mix/pothole-mix"
python scripts/benchmark.py --methods sam clahe gamma --limit 5 --out results/smoke.csv
```

**Cloud GPU:** follow [`docs/RUN_ON_CLOUD.md`](docs/RUN_ON_CLOUD.md). In short:

```bash
bash cloud/setup_gpu.sh
mkdir -p results
POTHOLEMIX_ROOT=data/raw/pothole-mix NPD_ROOT=data/raw/NPD \
  nohup bash cloud/run_all.sh > results/run.log 2>&1 &
```

**RobustSAM's effects:** these need old library versions, so they run in a separate `.venv-degrade` (setup in the header of `scripts/degrade.py`):

```bash
.venv-degrade/bin/python scripts/degrade.py --root data/raw/pothole-mix --out data/degraded
python scripts/benchmark.py --manifest data/manifests/potholemix_all.csv \
  --effects-dir data/degraded --out results/benchmark_effects.csv
```

**3-point prompt under the effects** (reuses `data/degraded`; copy the daylight rows from `results/benchmark_3pt.csv` into the output first to skip them):

```bash
POTHOLEMIX_ROOT=data/raw/pothole-mix python scripts/benchmark_3pt.py --effects-dir data/degraded \
  --levels day rs_brightness rs_fog rs_motion_blur rs_rain rs_resample_blur \
  --out results/benchmark_3pt_effects.csv
python scripts/analyze.py --bench results/benchmark_3pt_effects.csv \
  --groups data/groups/potholemix_groups.csv --by-source --out results/tables_3pt_effects
```

**Sanity checks:**
- On the first 186 test images, the `sam` / `day` cell reproduces the daylight baseline, a mean IoU of 0.653.
- The daylight rows of the effects run match `results/benchmark_all.csv` exactly.

**Darkness levels:** these are already calibrated, in `configs/levels.json`. Mean luma is mild 0.210, medium 0.146 and severe 0.087, against the NPD dark-subset p75, median and p25.

## Data and licences

- **Pothole Mix (SHREC 2022):** CC BY-NC 3.0.
- **NPD:** Ling, Shi et al., *Electronics* 2024, doi:10.3390/electronics13193790. For research and non-commercial use. The local copy is a Roboflow export with images stretched to 640×640.
- **Code and weights:**
  - RobustSAM: Chen et al., CVPR 2024. MIT licence. Its effect settings are from its `data/augment.py`.
  - Zero-DCE: Guo et al., CVPR 2020. The weights are CC BY-NC 4.0.
  - SAM: Kirillov et al., 2023, run through ultralytics (AGPL-3.0).
- **Darkening model:** Lv, Li & Lu, arXiv:1908.00682.
- **Noise model:** Guo et al. (CBDNet), CVPR 2019, arXiv:1807.04686.
