# Expected tables (Revised Manuscript)

Tables 1 to 10 of the revised manuscript *"REF-EvSet: Whitened Set Tokens for Reference-Only Event-Camera Fault Diagnosis"* (MSSP26-7582).

- To verify Tables 3, 4, 5, 8 and 9 (strict protocol) and the statistics quoted in Sections 4.5–4.6 from `outputs/`, run `python scripts/verify_r4.py` (which parses [paper/tables_r4.md](../paper/tables_r4.md) and [paper/numbers_r4.json](../paper/numbers_r4.json)).
- The tables of the originally submitted version (verified by the legacy script `scripts/verify_results.py`) are preserved in [expected_tables_submitted.md](expected_tables_submitted.md).

## Table 1. Published event-camera diagnosis methods and this work

| Work | Input | Model | Data | Protocol | Target data |
|---|---|---|---|---|---|
| Li et al. [4] | event frames | CNN | own benches | ID | L |
| Li et al. [19] | event frames | CNN, modality alignment | own benches | XP, XC | U, P |
| Guang et al. [15] | rate signal | alignment, clustering | own bench | ID | P |
| EViT [5] | event frames | bi-fovea Transformer | own bench | ID | L |
| MLLM [7] | event video | multimodal LLM | own benches | ID | L |
| Li et al. [9] | event frames | SSL, cross-supervision | XJTU-DV | XP | U |
| EBFM [6] | pixel frequency | none | own rigs | frequency estimation | none |
| REF-EvSet | whitened order tokens | set attention | XJTU-DV | RO | H, 3 s |

Protocol: ID in-domain random split, XP new camera position, XC new operating condition, RO Reference-Only. Target data: L labelled windows, U unlabelled windows with faults, P paired contact signals, H healthy reference.

## Table 2. Datasets and Reference-Only protocols

| Subset | Classes | Domains | Recordings | Length (s) | Protocols (tasks) |
|---|---|---|---|---|---|
| Rotor | 4 | 3 views, 2 speeds | 24 | 10–19 | LOVO (3), CS (2), LODO (6) |
| Pump | 6 | 3 angles, 3 speeds, 2 camera distances | 108 | 10 | HO-A (3), HO-S (3), HO-AS (9), HO-D (2) |
| Beam | impact | 3 bias settings, 2 illumination levels | 30, with LDV | 11–16 | calibration |

Rotor: viewpoints −30°, 0°, +30° at 15 cm (ER-8K bearing); 1000 and 2000 rpm. Pump: angles −30°, 0°, +30°; drive frequencies 20, 30, 40 Hz; camera distances 15 and 18 cm (ER-16K bearing). Beam: three contrast-threshold bias settings at 70 and 180 lx. Reference: nine 1 s windows inside the first 3 s; guard 0.5 s; evaluation windows 1 s with 0.25 s hop starting at 3.5 s or later. Sensor 640×480 (Rotor, Pump) and 1280×720 (Beam); 16×16 patches; bins of 100 µs (Rotor), 200 µs (Pump) and 1 ms (Beam).

## Table 3. Rotor: window accuracy under the Reference-Only protocol

| Method | Tgt. | In-domain | Submitted: LOVO | CS | LODO | Mean | Strict: LOVO | CS | LODO | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| FM-LR [6] | R | n/a | 0.415 ᵃ | 0.556 ᵃ | 0.592 ᵃ | 0.521 | 0.508 | 0.693 | 0.606 | 0.602 |
| EF-CNN [4] | none | 0.991 ± 0.004 | 0.348 ± 0.009 ᵃ | 0.598 ± 0.042 ᵃ | 0.838 ± 0.032 ᵃ | 0.595 | 0.416 ± 0.032 | 0.600 ± 0.002 | 0.797 ± 0.022 | 0.604 |
| EF-CNN + ref. | R | n/a | 0.611 ± 0.060 | 0.589 ± 0.032 | 0.688 ± 0.039 | 0.629 | 0.615 ± 0.043 | 0.612 ± 0.049 | 0.693 ± 0.042 | 0.640 |
| EF-CNN + AdaBN-R [10] | R | n/a | 0.412 ± 0.019 | 0.424 ± 0.008 | 0.639 ± 0.016 | 0.492 | 0.450 ± 0.029 | 0.450 ± 0.022 | 0.671 ± 0.031 | 0.524 |
| EF-CNN + AdaBN-T [10] | T | n/a | 0.440 ± 0.015 | 0.600 ± 0.004 | 0.883 ± 0.054 | 0.641 | 0.443 ± 0.032 | 0.609 ± 0.019 | 0.864 ± 0.028 | 0.639 |
| EF-CNN + TENT [11] | T | n/a | 0.451 ± 0.023 | 0.628 ± 0.007 | 0.892 ± 0.048 | 0.657 | 0.445 ± 0.014 | 0.620 ± 0.010 | 0.878 ± 0.018 | 0.648 |
| Vox-CNN | none | 0.991 ± 0.007 | 0.398 ± 0.029 ᵃ | 0.531 ± 0.051 ᵃ | 0.700 ± 0.040 ᵃ | 0.543 | 0.456 ± 0.035 | 0.496 ± 0.106 | 0.759 ± 0.026 | 0.570 |
| SNN [12, 13] | none | 0.385 ± 0.165 | 0.385 ± 0.011 | 0.365 ± 0.055 | 0.350 ± 0.078 | 0.367 | 0.389 ± 0.005 | 0.362 ± 0.078 | 0.436 ± 0.059 | 0.396 |
| SNN + ref. | R | 0.892 ± 0.033 | 0.791 ± 0.006 | 0.782 ± 0.015 | 0.812 ± 0.007 | 0.795 | 0.764 ± 0.018 | 0.763 ± 0.014 | 0.777 ± 0.029 | 0.768 |
| Spec-CNN [15] | none | 1.000 ± 0.000 | 0.242 ± 0.031 | 0.231 ± 0.042 | 0.220 ± 0.039 | 0.231 | 0.213 ± 0.018 | 0.207 ± 0.008 | 0.250 ± 0.021 | 0.223 |
| Spec-CNN + ref. | R | 1.000 ± 0.000 | 0.360 ± 0.020 | 0.323 ± 0.046 | 0.405 ± 0.058 | 0.363 | 0.348 ± 0.032 | 0.362 ± 0.020 | 0.402 ± 0.018 | 0.371 |
| BiFovea-T [5] | none | 0.927 ± 0.030 | 0.221 ± 0.052 | 0.599 ± 0.048 | 0.690 ± 0.031 | 0.503 | 0.252 ± 0.040 | 0.681 ± 0.054 | 0.699 ± 0.065 | 0.544 |
| BiFovea-T + ref. | R | 0.980 ± 0.013 | 0.712 ± 0.007 | 0.819 ± 0.017 | 0.770 ± 0.008 | 0.767 | 0.695 ± 0.032 | 0.793 ± 0.033 | 0.756 ± 0.012 | 0.748 |
| EVS-T [14] | none | 0.671 ± 0.080 | 0.353 ± 0.036 | 0.554 ± 0.018 | 0.483 ± 0.033 | 0.463 | 0.356 ± 0.008 | 0.432 ± 0.044 | 0.451 ± 0.052 | 0.413 |
| EVS-T + ref. | R | 0.854 ± 0.019 | 0.730 ± 0.035 | 0.717 ± 0.026 | 0.711 ± 0.026 | 0.719 | 0.768 ± 0.020 | 0.728 ± 0.035 | 0.730 ± 0.022 | 0.742 |
| SSL-CS [9], healthy-only | R | 0.999 ± 0.002 | 0.346 ± 0.014 | 0.408 ± 0.008 | 0.411 ± 0.029 | 0.389 | 0.327 ± 0.025 | 0.433 ± 0.058 | 0.437 ± 0.043 | 0.399 |
| SSL-CS [9], with target faults | F | n/a | 0.496 ± 0.069 | 0.653 ± 0.059 | 0.807 ± 0.032 | 0.652 | 0.413 ± 0.107 | 0.730 ± 0.036 | 0.780 ± 0.009 | 0.641 |
| Linear | R | n/a | 0.702 | 0.745 | 0.688 | 0.712 | 0.691 | 0.740 | 0.679 | 0.704 |
| REF-EvSet | R | 0.976 ± 0.003 | 0.786 ± 0.014 | 0.824 ± 0.029 | 0.797 ± 0.025 | 0.802 | 0.745 ± 0.019 | 0.794 ± 0.025 | 0.755 ± 0.017 | 0.765 |
| Linear oracle | O | n/a | 0.904 ᵇ | 0.833 ᵇ | 0.879 ᵇ | 0.872 | 0.910 | 0.876 | 0.884 | 0.890 |

Submitted panel: 3 seeds (population std as printed in the original submission); ᵃ 0.5 s windows; ᵇ all target windows without class balancing. Strict panel: 1 s windows for all rows; 10 seeds for the five reference-equipped methods (EF-CNN + ref., SNN + ref., BiFovea-T + ref., EVS-T + ref., REF-EvSet), 3 seeds otherwise; sample std over seeds; class-balanced linear oracle. Rows with T, F or O are not deployable.

## Table 4. Pump: window accuracy under the four Reference-Only protocol families

| Method | Submitted: HO-A | HO-S | HO-AS | Strict: HO-A | HO-S | HO-AS | HO-D |
|---|---|---|---|---|---|---|---|
| Linear | 0.317 | 0.843 | 0.856 | 0.301 | 0.822 | 0.835 | 0.698 |
| Harmonic features + LR ᶜ | 0.645 ᵈ | 0.958 ᵈ | 0.954 ᵈ | 0.644 | 0.949 | 0.955 | 0.804 |
| EF-CNN + ref. [4] | 0.490 ± 0.015 | 0.999 ± 0.000 | 1.000 ± 0.000 | 0.491 ± 0.034 | 0.998 ± 0.000 | 0.999 ± 0.000 | 0.951 ± 0.010 |
| SNN + ref. [12, 13] | 0.507 ± 0.013 | 0.948 ± 0.020 | 0.969 ± 0.002 | 0.492 ± 0.031 | 0.892 ± 0.015 | 0.893 ± 0.012 | 0.809 ± 0.018 |
| BiFovea-T + ref. [5] | 0.468 ± 0.036 | 0.970 ± 0.003 | 0.974 ± 0.003 | 0.501 ± 0.039 | 0.971 ± 0.004 | 0.975 ± 0.007 | 0.787 ± 0.046 |
| REF-EvSet | 0.510 ± 0.015 | 0.988 ± 0.005 | 0.994 ± 0.003 | 0.441 ± 0.009 | 0.931 ± 0.023 | 0.973 ± 0.010 | 0.730 ± 0.019 |
| Linear oracle | 0.497 | 0.961 | 0.966 | 0.506 | 0.962 | 0.962 | 0.833 |

Submitted panel: 3 seeds; strict panel: 1 s windows, 10 seeds for the learned methods, sample std over seeds. ᶜ Mean, max and share above threshold over patches of the amplitudes at orders 1–10 and their log ratios to the reference, both channels (120 features). ᵈ Added in revision under the submitted implementation.

## Table 5. Other-session reference control, strict protocol, ten seeds

| Protocol | Method | Healthy recall, own → other | Fault-class accuracy, own → other | AUROC with other reference, mean (worst domain) |
|---|---|---|---|---|
| Rotor LOVO | REF-EvSet | 0.985 → 0.000 | 0.648 → 0.754 | 0.960 (0.767) |
| | SNN + ref. | 1.000 → 0.000 | 0.666 → 0.661 | 0.886 (0.247) |
| | BiFovea-T + ref. | 0.997 → 0.087 | 0.573 → 0.529 | 0.532 (0.000) |
| | EVS-T + ref. | 0.999 → 0.307 | 0.676 → 0.632 | 0.850 (0.047) |
| | EF-CNN + ref. | 1.000 → 0.073 | 0.454 → 0.396 | 0.741 (0.000) |
| Rotor CS | REF-EvSet | 0.999 → 0.318 | 0.709 → 0.706 | 0.887 (0.162) |
| | SNN + ref. | 1.000 → 0.071 | 0.668 → 0.696 | 0.843 (0.239) |
| | BiFovea-T + ref. | 0.984 → 0.112 | 0.717 → 0.669 | 0.727 (0.001) |
| | EVS-T + ref. | 1.000 → 0.435 | 0.616 → 0.494 | 0.877 (0.021) |
| | EF-CNN + ref. | 1.000 → 0.085 | 0.453 → 0.429 | 0.829 (0.000) |
| Rotor LODO | REF-EvSet | 0.981 → 0.002 | 0.672 → 0.779 | 0.888 (0.006) |
| | SNN + ref. | 1.000 → 0.102 | 0.697 → 0.747 | 0.840 (0.237) |
| | BiFovea-T + ref. | 0.995 → 0.033 | 0.667 → 0.649 | 0.803 (0.243) |
| | EVS-T + ref. | 0.997 → 0.388 | 0.633 → 0.526 | 0.881 (0.080) |
| | EF-CNN + ref. | 1.000 → 0.072 | 0.563 → 0.522 | 0.830 (0.208) |
| Pump HO-AS | REF-EvSet | 0.997 → 0.156 | 0.968 → 0.921 | 0.995 (0.671) |
| | SNN + ref. | 0.986 → 0.027 | 0.873 → 0.808 | 0.986 (0.785) |
| | BiFovea-T + ref. | 0.993 → 0.248 | 0.971 → 0.933 | 0.985 (0.287) |
| | EF-CNN + ref. | 0.998 → 0.000 | 0.999 → 0.980 | 0.975 (0.474) |
| Pump HO-D | REF-EvSet | 0.988 → 0.224 | 0.677 → 0.728 | 0.967 (0.391) |
| | SNN + ref. | 0.986 → 0.043 | 0.772 → 0.783 | 0.983 (0.767) |
| | BiFovea-T + ref. | 0.987 → 0.114 | 0.746 → 0.875 | 0.934 (0.195) |
| | EF-CNN + ref. | 0.998 → 0.004 | 0.941 → 0.990 | 0.951 (0.595) |

## Table 6. Nuisance-only probes (strict protocol)

| Features | Rotor LOVO | Rotor CS | Rotor LODO | Pump HO-AS | Pump HO-S | Pump HO-A | Pump HO-D |
|---|---|---|---|---|---|---|---|
| Shaft-frequency deviation (1 scalar) | 0.669 (1.000) | 0.531 (1.000) | 0.631 (1.000) | 0.387 | 0.392 | 0.397 | 0.425 |
| Histogram of patch event counts (5) | 0.594 (0.851) | 0.609 (0.930) | 0.546 (0.763) | – | – | – | – |
| Total event count and polarity balance (2) | 0.395 (0.702) | 0.487 (0.783) | 0.419 (0.704) | – | – | – | – |
| All eight scalars | 0.693 (0.997) | 0.731 (1.000) | 0.729 (0.990) | 0.709 | 0.723 | 0.547 | 0.602 |
| Binary occupancy map (1200) | 0.382 (1.000) | 0.574 (1.000) | 0.548 (1.000) | 0.940 | 0.950 | 0.305 | 0.595 |
| REF-EvSet (Tables 3 and 4, strict) | 0.745 | 0.794 | 0.755 | 0.973 | 0.931 | 0.441 | 0.730 |

Window accuracy; healthy recall in parentheses. Chance level: 0.25 on Rotor, 0.167 on Pump.

## Table 7. Sensor-model predictions and measurements

| No. | Prediction of Equation (1) | Quantity | Measurement |
|---|---|---|---|
| P1 | $r_u$ is rectified | main line | $2.02 f_0$, 30 of 30 trials |
| P2 | $r_s$ keeps the sign | patches at $f_0$ | 110–130 per trial; at $2f_0$: 0–36 |
| P3 | flicker line at 100 Hz | relative amplitude | 78 lights on, 0.9 off |
| P4 | compression near $1/\tau_r$ | $\gamma$ in $r \propto \lvert v \rvert^{\gamma}$ | 70 lx: 1.15 Set 1, 0.85 Set 2, 0.36 Set 3; 180 lx: 0.93, 0.59, 0.27; $R^2$ 0.74–0.99 |
| P5 | spectrum recoverable | RMSE; $f_0$ error; decay bias | 0.052 ± 0.007; 0.017 Hz; +0.6 ± 0.3 $\mathrm{s}^{-1}$ |
| P6 | $\mathrm{SNR} \sim \mathrm{Exp}(1)$ | KS distance | 0.007–0.018 for 30–3000 events per patch and window (Rotor); 0.004–0.014 for 30–1000 (Pump) |
| S | simulator | line; pixels at $f_0$; $\gamma$; KS | $2.00 f_0$; 174 of 256; 1.29 to 0.49; 0.004 |

## Table 8. Rotor ablations of REF-EvSet under the strict protocol, seeds 0–2

| Variant | LOVO | CS | LODO | Mean | Δ over tasks | p | Tasks higher | Δ, submitted | p, submitted |
|---|---|---|---|---|---|---|---|---|---|
| REF-EvSet, unchanged | 0.755 | 0.804 | 0.740 | 0.766 | | | | | |
| *Use of the reference* | | | | | | | | | |
| Linear difference | 0.727 | 0.800 | 0.725 | 0.751 | −0.016 | 0.38 | 4/11 | −0.031 | 0.012 |
| Concatenation [t, ref], no subtraction | 0.725 | 0.807 | 0.741 | 0.758 | −0.007 | 1.00 | 6/11 | −0.018 | 0.054 |
| z-score against the reference windows | 0.641 | 0.784 | 0.702 | 0.709 | −0.055 | 0.003 | 1/11 | −0.077 | 0.005 |
| Log ratio only | 0.718 | 0.792 | 0.778 | 0.762 | +0.008 | 0.58 | 7/11 | −0.018 | 0.28 |
| No reference at all | 0.404 | 0.521 | 0.448 | 0.457 | −0.307 | 0.002 | 1/11 | −0.350 | 0.002 |
| No whitening (log event rate kept) | 0.855 | 0.799 | 0.830 | 0.828 | +0.076 | 0.014 | 9/11 | +0.024 | 0.70 |
| *Aggregation* | | | | | | | | | |
| PMA only | 0.714 | 0.772 | 0.729 | 0.738 | −0.023 | 0.62 | 5/11 | −0.037 | 0.19 |
| Gated-attention pooling | 0.740 | 0.789 | 0.760 | 0.763 | +0.004 | 0.97 | 7/11 | −0.037 | 0.58 |
| DeepSets (mean and max) | 0.745 | 0.725 | 0.726 | 0.732 | −0.024 | 0.28 | 3/11 | −0.070 | 0.042 |
| Patch-averaged spectrum, 1-D CNN | 0.650 | 0.513 | 0.522 | 0.562 | −0.200 | 0.007 | 2/11 | −0.186 | 0.010 |
| Grid CNN, 50% patch dropout | 0.666 | 0.645 | 0.638 | 0.650 | −0.109 | 0.010 | 2/11 | −0.179 | 0.001 |
| *Mixing and regularisation* | | | | | | | | | |
| No mixup | 0.728 | 0.787 | 0.754 | 0.757 | −0.002 | 0.83 | 5/11 | −0.041 | 0.005 |
| No token subsampling | 0.708 | 0.804 | 0.797 | 0.769 | +0.018 | 0.52 | 6/11 | −0.040 | 0.037 |
| *Attributes* | | | | | | | | | |
| No (x, y) | 0.761 | 0.791 | 0.759 | 0.770 | +0.010 | 0.21 | 7/11 | −0.015 | 0.008 |
| *Other* | | | | | | | | | |
| Fixed frequency axis | 0.770 | 0.762 | 0.737 | 0.756 | −0.005 | 0.97 | 5/11 | −0.034 | 0.004 |
| 64 order bins | 0.741 | 0.800 | 0.766 | 0.769 | +0.010 | 0.28 | 8/11 | −0.007 | 0.49 |
| + prototype alignment, loss active | 0.807 | 0.864 | 0.762 | 0.811 | +0.038 | 0.042 | 9/11 | +0.014 | 0.24 |
| + DANN, loss active | 0.721 | 0.783 | 0.726 | 0.743 | −0.021 | 0.37 | 4/11 | −0.028 | 0.28 |
| Patches with ≥ 20 events only | 0.600 | 0.672 | 0.712 | 0.661 | −0.082 | 0.083 | 3/11 | ᵃ | |

With a Holm adjustment over the 19 rows, only "No reference at all" remains below 0.05 (p = 0.037). Per-task values are in `outputs/supplement_detail/S18b_ablations_per_task.md`.

## Table 9. Perturbations applied to the test windows after the reference (Rotor, strict protocol, three seeds)

| Condition | REF-EvSet | SNN + ref. | BiFovea-T + ref. | EF-CNN + ref. |
|---|---|---|---|---|
| None | 0.766 / 0.987 | 0.760 / 1.000 | 0.754 / 0.994 | 0.634 / 1.000 |
| 70% of the events kept | 0.636 / 0.989 | 0.606 / 0.687 | 0.679 / 0.999 | 0.611 / 0.991 |
| 50% of the events kept | 0.563 / 0.978 | 0.373 / 0.158 | 0.593 / 0.979 | 0.543 / 0.923 |
| Flicker at 100 Hz, depth 60% | 0.635 / 0.989 | 0.606 / 0.687 | 0.679 / 0.999 | 0.611 / 0.991 |
| Background noise, 0.2 Hz per patch and polarity | 0.702 / 0.990 | 0.770 / 1.000 | 0.758 / 0.994 | 0.629 / 1.000 |
| Background noise, 1 Hz | 0.383 / 0.633 | 0.592 / 1.000 | 0.688 / 0.990 | 0.524 / 0.918 |
| Background noise, 5 Hz | 0.194 / 0.000 | 0.328 / 0.489 | 0.214 / 0.087 | 0.217 / 0.079 |
| Shift by one patch (16 px) | 0.427 / 0.002 | 0.414 / 0.000 | 0.428 / 0.000 | 0.385 / 0.000 |

Mean over LOVO, CS and LODO: accuracy / healthy recall. Per-family results are in `outputs/supplement_detail/S11abc_perturbations_rotor_per_family.md`.

## Table 10. End-to-end cost per 1 s window (RTX 5090; single CPU thread)

| Stage | Typical recording (2.10 M events/s) | Densest recording (4.16 M events/s) |
|---|---|---|
| Reading and decoding (CPU) | 19 ms | 38 ms |
| Patch counts, including indexing and upload | GPU 50 ms; CPU 145 ms | GPU 97 ms; CPU 180 ms |
| Shaft frequency, ±20% coarse and ±1% fine search | GPU 11.8 ms; CPU 1758 ms | GPU 11.4 ms; CPU 1760 ms |
| Tokens, 256 / 64 order bins | GPU 9.1 / 6.3 ms; CPU 778 / 252 ms | GPU 9.2 / 6.1 ms; CPU 776 / 256 ms |
| Set encoder (0.85 M parameters), 256 / 64 order bins | GPU 2.3 / 2.5 ms; CPU 305 / 100 ms | GPU 2.4 / 2.3 ms; CPU 304 / 103 ms |
| Total, GPU, 256 / 64 order bins | 93 / 90 ms | 157 / 154 ms |
| Total, CPU, 256 / 64 order bins | 3006 / 2275 ms | 3057 / 2336 ms |
| Peak memory | GPU 489 MB; CPU 2.2 GB | GPU 489 MB; CPU 2.1 GB |
