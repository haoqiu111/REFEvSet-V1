# REF-EvSet: Whitened Set Tokens for Reference-Only Event-Camera Fault Diagnosis

Code, stored outputs, control-experiment scripts and figures for *"REF-EvSet: Whitened Set Tokens for Reference-Only Event-Camera Fault Diagnosis"* (revised manuscript, under review at *Mechanical Systems and Signal Processing*, 2026).

Event cameras sense machine vibration without contact, but published event-based diagnosis methods are evaluated with labelled or fault-containing recordings of the target condition. In deployment, a camera mounted at a new viewpoint or a machine running at a new speed provides only a short healthy recording made during commissioning. This repository formalises that **Reference-Only** protocol on the public XJTU-DV benchmark, re-implements eight paradigms under the identical protocol, analyses **REF-EvSet** (shot-noise-whitened per-patch order spectra with a log ratio to the healthy reference and permutation-invariant set aggregation, motivated by a vibrometer-calibrated sensor model), and provides a full suite of **session-confound and applicability-limit controls** (other-session reference tests, nuisance-only probes, time-blocked splits, conformal recalibration, post-reference perturbations, single-source-viewpoint tests, and bearing characteristic-order tests).

![Framework of REF-EvSet](figures/fig_framework.png)

## Quick start: verify the revised manuscript numbers without training

```bash
python scripts/verify_r4.py
```

The verification script recomputes **600 entries** of Tables 3, 4, 5, 8 and 9 (strict protocol) and the statistics quoted in Sections 4.5 and 4.6 directly from the shipped per-run files in `outputs/` and compares them against [paper/tables_r4.md](paper/tables_r4.md) and [paper/numbers_r4.json](paper/numbers_r4.json); it ends with `600/600 checks pass` and writes `outputs/verify_r4.txt` (CPU only, no dataset download needed).

> **Note on `scripts/verify_results.py`:** `scripts/verify_results.py` is the **legacy** verification script from the originally submitted version (checking 125 numbers of the submitted implementation against [results/expected_tables_submitted.md](results/expected_tables_submitted.md)). For the revised manuscript, it is superseded by `scripts/verify_r4.py`.

Figures 3, 4 and 5 of the revised manuscript can also be regenerated directly from the shipped `outputs/` without caches or a GPU:

```bash
python scripts/make_fig_strict.py
```

## Summary of key results (strict protocol)

All main comparisons in the revised manuscript use the **strict protocol** (`EVSET_PROTOCOL=v2`): nine 1 s reference windows lying completely inside the first 3 s, a 0.5 s guard, evaluation windows starting at 3.5 s or later, source domains contributing evaluation windows only, causal shaft-frequency tracking, cross-domain mixup partners, and 1 s windows for every method. Full tables (Tables 1–10, including the originally submitted implementation panels for continuity) are collected in [results/expected_tables.md](results/expected_tables.md).

### 1. Rotor: same-protocol comparison (Table 3, strict protocol)

Window accuracy (mean ± sample standard deviation over 10 seeds for the five reference-equipped methods, 3 seeds otherwise). LOVO: held-out viewpoint (3 tasks), CS: held-out speed (2 tasks), LODO: held-out (viewpoint, speed) cell (6 tasks).

| Method | Target data | LOVO | CS | LODO | Mean |
|---|---|---|---|---|---|
| FM-LR [6] | healthy ref. (R) | 0.508 | 0.693 | 0.606 | 0.602 |
| EF-CNN [4] | none | 0.416 ± 0.032 | 0.600 ± 0.002 | 0.797 ± 0.022 | 0.604 |
| EF-CNN + ref. | R | 0.615 ± 0.043 | 0.612 ± 0.049 | 0.693 ± 0.042 | 0.640 |
| SNN [12, 13] | none | 0.389 ± 0.005 | 0.362 ± 0.078 | 0.436 ± 0.059 | 0.396 |
| SNN + ref. | R | 0.764 ± 0.018 | 0.763 ± 0.014 | 0.777 ± 0.029 | 0.768 |
| BiFovea-T [5] | none | 0.252 ± 0.040 | 0.681 ± 0.054 | 0.699 ± 0.065 | 0.544 |
| BiFovea-T + ref. | R | 0.695 ± 0.032 | 0.793 ± 0.033 | 0.756 ± 0.012 | 0.748 |
| EVS-T [14] | none | 0.356 ± 0.008 | 0.432 ± 0.044 | 0.451 ± 0.052 | 0.413 |
| EVS-T + ref. | R | 0.768 ± 0.020 | 0.728 ± 0.035 | 0.730 ± 0.022 | 0.742 |
| SSL-CS [9], healthy-only | R | 0.327 ± 0.025 | 0.433 ± 0.058 | 0.437 ± 0.043 | 0.399 |
| Linear (deployable baseline) | R | 0.691 | 0.740 | 0.679 | 0.704 |
| REF-EvSet | R | 0.745 ± 0.019 | 0.794 ± 0.025 | 0.755 ± 0.017 | 0.765 |
| Linear oracle (not deployable) | all target classes (O) | 0.910 | 0.876 | 0.884 | 0.890 |

- **The healthy reference decides accuracy:** paradigms that reach 0.93–1.00 on in-domain random splits drop to 0.22–0.60 without a healthy reference; four paradigms gain 15–37 points once the reference is subtracted.
- **No single reference-equipped winner on Rotor:** REF-EvSet (0.765) is statistically indistinguishable from SNN + ref. (0.768, p = 0.77), BiFovea-T + ref. (0.748, p = 0.70), and EVS-T + ref. (0.742, p = 0.24) over the 11 tasks, and exceeds EF-CNN + ref. (0.640) in 10 of 11 tasks (p = 0.024).

### 2. Pump: four protocol families (Table 4, strict protocol, 10 seeds)

HO-A: held-out camera angle (−30°, 0°, +30°; 3 tasks); HO-S: held-out drive frequency (20, 30, 40 Hz; 3 tasks); HO-AS: held-out (angle, speed) cell (9 tasks); HO-D: held-out camera distance (15 vs 18 cm; 2 tasks).

| Method | HO-A | HO-S | HO-AS | HO-D |
|---|---|---|---|---|
| Linear | 0.301 | 0.822 | 0.835 | 0.698 |
| Harmonic features + LR (120 features) | 0.644 | 0.949 | 0.955 | 0.804 |
| EF-CNN + ref. [4] | 0.491 ± 0.034 | 0.998 ± 0.000 | 0.999 ± 0.000 | 0.951 ± 0.010 |
| SNN + ref. [12, 13] | 0.492 ± 0.031 | 0.892 ± 0.015 | 0.893 ± 0.012 | 0.809 ± 0.018 |
| BiFovea-T + ref. [5] | 0.501 ± 0.039 | 0.971 ± 0.004 | 0.975 ± 0.007 | 0.787 ± 0.046 |
| REF-EvSet | 0.441 ± 0.009 | 0.931 ± 0.023 | 0.973 ± 0.010 | 0.730 ± 0.019 |
| Linear oracle (not deployable) | 0.506 | 0.962 | 0.962 | 0.833 |

- On Pump, EF-CNN + ref. leads in all three families whose camera angle is seen in training (HO-S, HO-AS, HO-D). On a new camera angle (HO-A), all learned methods fall to 0.44–0.50, below hand-crafted harmonic features with logistic regression (0.644).

### 3. Session-confound controls and applicability limits (Tables 5, 6, 8, 9, 10)

- **Other-session reference (Table 5):** replacing the target healthy reference with a sibling healthy recording causes healthy recall to collapse for every method (REF-EvSet: 0.98–1.00 → 0.000–0.318 on Rotor, 0.14–0.22 on Pump; baselines: 0.00–0.44). Separation between fault classes is largely preserved, ranking of faulty over healthy windows stays at AUROC 0.89–0.96 on Rotor (0.97–0.99 on Pump), and conformal recalibration with 3 healthy windows restores the false-alarm rate to 15–26% (detection rate 84–99%).
- **Nuisance-only probes (Table 6):** eight recording-level scalars without any vibration spectrum reach 0.69–0.73 on Rotor; a binary patch-occupancy map reaches 0.94–0.95 on Pump HO-S and HO-AS.
- **Ablations (Table 8, strict protocol):** with a Holm adjustment over the 19 comparisons, only removing the reference (−0.307) remains below 0.05. Per-patch spectra (+0.200 vs patch-averaged 1-D CNN) and permutation-invariant pooling (+0.109 vs Grid CNN) show the largest effect sizes alongside stronger reference-session dependence; set attention, whitening and mixup do not raise accuracy under the strict protocol (whitening is kept for its rate-independent null).
- **Validity range & pose tolerance (Tables 7, 9):** the whitened null is approximately Exp(1) for 30–3000 events per patch and window on Rotor (30–1000 on Pump); removing 50% of events preserves REF-EvSet healthy recall at 0.98 (vs 0.16 for SNN + ref.), whereas 1 Hz background noise per patch degrades dark patches (accuracy 0.383); camera pose must remain within ~2 px after the reference.
- **End-to-end cost (Table 10):** 93–157 ms per 1 s window on an RTX 5090 (2.3 ms set encoder; 50–97 ms GPU transfer and patch counting) and 3.0 s on a single CPU thread.

## Repository layout

```
evset/                          Python package
  data/dat_reader.py            memory-mapped reader for Prophesee .dat event files
  data/registry.py              file registry for Rotor / Pump / Beam (data root from EVSET_DATA)
  data/rotor_dataset.py         in-memory whitened tokens (log SNR), patch event counts, and domain references
  features/patch_rate.py        level 1: per-patch (16 x 16 px), per-polarity event counts on a fine time grid
  features/order_tokens.py      level 2: shaft-frequency tracking and exact-order DFT per patch
  eval/protocol.py              Reference-Only protocols (EVSET_PROTOCOL=v2|v1, EVSET_REF_S, EVSET_REF_POS, HO-D)
  models/evset_net.py           EvSetNet (order-axis conv, ISAB x 2, PMA, classifier) and ablation aggregators
  physics/event_sim.py          one-dimensional event-sensor simulator
  plot_style.py                 unified figure style
scripts/                        cache builders, training, baselines, revision controls, figures, verification
  verify_r4.py                  primary verification script for the revised manuscript (600/600 checks)
  verify_results.py             legacy verification script for the originally submitted implementation (125/125)
  make_fig_strict.py            regenerates Figs. 3–5 of the revised manuscript from outputs/
  make_fig_physics_r4.py        regenerates Fig. 6 of the revised manuscript (70/180 lx bias sets + threshold sweep)
  r1_*.py .. r7_*.py            all revision control, ablation, calibration, perturbation, and order-test scripts
paper/
  tables_r4.md                  exported Tables 3, 4, 5, 8 and 9 parsed by scripts/verify_r4.py
  numbers_r4.json               text-quoted statistics checked by scripts/verify_r4.py
results/
  expected_tables.md            Tables 1 to 10 of the revised manuscript with notes
  expected_tables_submitted.md  Tables 1 to 8 of the originally submitted manuscript (for legacy verify_results.py)
outputs/
  evset/                        stored per-run JSONs (strict protocol r1v2/r6v2/r7v2 + submitted runs + seed-0 ckpts)
  baselines/                    stored per-run JSONs for all re-implemented baselines (strict + submitted)
  supplement_detail/            per-task / per-family breakdown tables referenced by the Supplementary Material
  r1_*.txt .. r7_*.txt/.json    summary outputs of all revision control experiments
  verify_r4.txt                 saved report of scripts/verify_r4.py
figures/                        all ten figures of the revised manuscript (png + pdf) and editable fig_framework.pptx
docs/DATA.md                    XJTU-DV data preparation and cache layout
reproduce.sh, run_*.sh          staged reproduction pipeline and serial GPU queues
```

### Detailed breakdown tables (`outputs/supplement_detail/`)

Breakdowns summarised by the Supplementary Material and Response Appendix are shipped as Markdown tables in `outputs/supplement_detail/`:

- `S04b_nested_selection_per_task.md` — per-outer-task selected configurations in nested source-domain validation
- `S11abc_perturbations_rotor_per_family.md` — per-family (LOVO, CS, LODO) post-reference perturbation results on Rotor (strict protocol)
- `S15c_occlusion_recall_per_class.md` — per-class recall under order occlusion
- `S18b_ablations_per_task.md` — per-task accuracies for all 19 Rotor ablation variants under the strict protocol

## Installation

Python 3.12 and a CUDA-capable PyTorch build are required for the cache builders and for training (the training scripts use `cuda` and bfloat16 autocast). Running `scripts/verify_r4.py`, `scripts/verify_results.py`, and `scripts/make_fig_strict.py` requires only a CPU.

```bash
pip install -r requirements.txt     # install the PyTorch build matching your CUDA version first if needed
```

The results were produced with Python 3.12, PyTorch 2.13 (CUDA 13.2), NumPy 2.4, SciPy 1.18, scikit-learn 1.9 and Matplotlib 3.10 on one RTX 5090 (Windows 11, Git Bash). Because of non-deterministic GPU operations, retraining reproduces individual task accuracies within the seed-to-seed variation reported in the paper (median 0.009, up to 0.10 on a single task; task-and-seed mean within 0.003), so `scripts/verify_r4.py` operates on the stored outputs.

## Data preparation

XJTU-DV is public: X. Li et al., *XJTU-DV: Open-source dynamic vision dataset for non-contact vibration measurement and fault diagnosis of mechanical systems*, Chinese Journal of Mechanical Engineering 39:100163, 2026, <https://doi.org/10.1016/j.cjme.2025.100163>. Obtain the three archives from the dataset authors and place them in the data root (`./data/XJTU-DV`, or override via `EVSET_DATA`):

```
data/XJTU-DV/                 data root (override with EVSET_DATA)
  XJTU-DV-Rotor.zip           24 recordings (ER-8K bearing, SilkyEvCam 640x480, 15 cm, -30/0/+30 deg, 1000/2000 rpm)
  XJTU-DV-Pump.zip            108 recordings (ER-16K bearing, SilkyEvCam 640x480, 15/18 cm, -30/0/+30 deg, 20/30/40 Hz)
  XJTU-DV-Beam.zip            30 impact trials + 30 PSV-400 LDV records (Prophesee 4.1 1280x720, bias Sets 1-3, 70/180 lx)
```

Details, file-name conventions and cache sizes are documented in [docs/DATA.md](docs/DATA.md). Neither the recordings nor the dataset authors' reader code are redistributed here.

## Protocols and main commands

Set `EVSET_PROTOCOL=v2` (default) for the strict protocol or `EVSET_PROTOCOL=v1` for the originally submitted implementation. Optional controls: `EVSET_REF_S` (reference duration in seconds, default `3.0`) and `EVSET_REF_POS=start|end`.

| Family | Rotor (`--kind`) | Pump (`--kind`, with `--subset pump`) |
|---|---|---|
| held-out viewpoint / camera angle | LOVO, 3 tasks (`lovo`) | HO-A, 3 tasks (`pump_lovo`) |
| held-out speed | CS, 2 tasks (`cs`) | HO-S, 3 tasks (`pump_cs`) |
| held-out (viewpoint, speed) cell | LODO, 6 tasks (`lodo`) | HO-AS, 9 tasks (`pump_lodo`) |
| held-out camera distance (15 vs 18 cm) | — | HO-D, 2 tasks (`pump_hoset`) |

Training REF-EvSet under the strict protocol (using causal order-token caches `rotor_l2_w1c` / `pump_l2_w1c`):

```bash
EVSET_PROTOCOL=v2 python scripts/train_evset.py --kind lodo --seed 0 --l2 rotor_l2_w1c --win 1.0 --mixup 0.4 --no-rcn --mix_mode crossdom --swap_ref
EVSET_PROTOCOL=v2 python scripts/train_evset.py --subset pump --l2 pump_l2_w1c --win 1.0 --kind pump_lodo --seed 0 --epochs 20 --mixup 0.4 --no-rcn --mix_mode crossdom --swap_ref
```

### Revision control and analysis scripts

| Script | Experiment / analysis | Output |
|---|---|---|
| `scripts/r5_driver.py`, `r5_linear.py`, `r5_b1_strict.py` | Strict-protocol 10-seed benchmark, raw/TTA/SSL baselines, linear & class-balanced oracle | `outputs/r5_b1_strict.txt`, `r5_linear_*.json` |
| `scripts/r6_driver.py`, `r6_summary_strict.py`, `r6_harm_lr.py` | Strict-protocol Table 8 ablations, Table 9 post-reference perturbations, single-source-viewpoint (`v2v`), Pump Harmonic+LR | `outputs/r6_strict_summary.txt`, `r6_harm_lr_*.json` |
| `scripts/r7_driver.py`, `r7_f3_local.py`, `r7_sim_theta.py` | Strict Pump HO-A `(x,y)` ablation, local-control bearing characteristic-order & sub-synchronous test, simulator threshold sweep | `outputs/r7_f3_{pump,rotor}.txt`, `r7_sim_theta.json` |
| `scripts/r1_nuisance_probe.py`, `r1_p4_flicker.py`, `r1_g4_sim.py` | Table 6 nuisance-only probes, 100 Hz flicker & phase coherence, 1-D multi-installation simulation | `outputs/r1_p4_flicker.txt`, `r1_g4_sim.txt` |
| `scripts/r2_e_null.py`, `r2_c5_calib.py`, `r2_review_fixes.py`, `r2_df_physics.py` | Shot-noise null validity range & ratio bias, conformal recalibration (`n=1,2,3,5`), rank-one gain correlation | `outputs/r2_e_null.txt`, `r6_review_fixes_r1v2.txt`, `r2_df_physics.txt` |
| `scripts/r2_h1_cost.py`, `r3_a6_xdev.py`, `r4_a6_harm.py`, `r4_driver.py` | Table 10 end-to-end GPU/CPU timing, cross-device transfer & training-free harmonic score, nested source-domain selection | `outputs/r4_h1_cost.txt`, `r4_a6_harm_*.txt`, `r6_b3_summary.txt` |
| `scripts/verify_r4.py` | Recomputes 600 entries of Tables 3, 4, 5, 8, 9 and Sections 4.5–4.6 from `outputs/` | `outputs/verify_r4.txt` |

## Full reproduction

```bash
export EVSET_DATA=/path/to/XJTU-DV     # optional, default ./data/XJTU-DV
export PY=python                       # optional, interpreter used by shell scripts
bash reproduce.sh 0 8                  # originally submitted implementation stages (0–8)
bash reproduce.sh 9 9                  # strict-protocol revision controls, figures 3–6, and verify_r4.py
```

See [reproduce.sh](reproduce.sh) for stage details. All GPU jobs run strictly one after the other and stages are resumable.

## Figures

| Figure | File (`figures/`) | Script | Inputs |
|---|---|---|---|
| 1 | `fig_framework` | `scripts/make_fig_framework.py` | Rotor caches; PowerPoint on Windows (optional; editable `fig_framework.pptx`) |
| 2 | `fig_protocol` | `scripts/make_fig_protocol.py` | `cache/rotor_frames` |
| 3 | `fig_sota` | `scripts/make_fig_strict.py` | `paper/tables_r4.md` only |
| 4 | `fig_cells_lodo` | `scripts/make_fig_strict.py` | `outputs/` only |
| 5 | `fig_pump` | `scripts/make_fig_strict.py` | `outputs/` only |
| 6 | `fig_physics` | `scripts/make_fig_physics_r4.py` | Beam level-1 cache, LDV files, `cache/rotor_l2`, `outputs/r7_sim_theta.json` |
| 7 | `fig_whitening` | `scripts/make_fig_whitening.py` | `cache/rotor_l2`, `outputs/` |
| 8 | `fig_comb` | `scripts/build_class_snr_maps.py`, `make_fig_comb.py` | `cache/rotor_l1`, `cache/rotor_l2` |
| 9 | `fig_tsne` | `scripts/make_fig_tsne.py` | shipped seed-0 checkpoints, `cache/rotor_l2_w1` |
| 10 | `fig_attention_lodo_angle3_2000` | `EVSET_DEVICE=cpu python scripts/make_fig_attention.py ckpt_lodo_s0 lodo_angle3_2000` | shipped seed-0 checkpoints, `cache/rotor_l2_w1` |

## Citation

The revised manuscript is under review at *Mechanical Systems and Signal Processing*. Until publication, please cite it as:

```bibtex
@unpublished{yao2026refevset,
  title  = {{REF-EvSet}: Whitened Set Tokens for Reference-Only Event-Camera Fault Diagnosis},
  author = {Yao, Jun and Guo, Zhilin and Xie, Jiang and OuYang, Hongjia and Yang, Zongyu and Shi, Zhongbing and Chen, Qingchuan},
  note   = {Under review at Mechanical Systems and Signal Processing},
  year   = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The XJTU-DV dataset is not part of this repository and remains subject to the terms of its authors.

## Acknowledgement

We thank the authors of XJTU-DV for making the dataset public: X. Li, S. Yu, X. Chen, Y. Lei, B. Yang and N. Li, *XJTU-DV: Open-source dynamic vision dataset for non-contact vibration measurement and fault diagnosis of mechanical systems*, Chinese Journal of Mechanical Engineering 39:100163, 2026, <https://doi.org/10.1016/j.cjme.2025.100163>.
