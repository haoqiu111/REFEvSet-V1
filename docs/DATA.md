# Data preparation

## Dataset

All experiments use the public XJTU-DV dataset:

> X. Li, S. Yu, X. Chen, Y. Lei, B. Yang, N. Li. XJTU-DV: Open-source dynamic vision dataset for non-contact vibration
> measurement and fault diagnosis of mechanical systems. Chinese Journal of Mechanical Engineering 39:100163, 2026.
> <https://doi.org/10.1016/j.cjme.2025.100163>

Download the three archives through the data-availability statement of that article. Neither the recordings nor the
example code contained in the archives are redistributed in this repository.

| Archive | Size | Hardware & experimental setup | Used content |
|---|---|---|---|
| `XJTU-DV-Rotor.zip` | 2.8 GB | SilkyEvCam (640×480), ER-8K bearing, 15 cm distance, angles −30°/0°/+30°, 1000 & 2000 rpm | `Data/<class>/*.dat`, 24 recordings |
| `XJTU-DV-Pump.zip` | 25.3 GB | SilkyEvCam (640×480), ER-16K support bearing, distances 15 & 18 cm, angles −30°/0°/+30°, 20/30/40 Hz | `Data/<class>/*.dat`, 108 recordings |
| `XJTU-DV-Beam.zip` | 1.7 GB | Prophesee 4.1 (1280×720) + PSV-400 LDV, 3 contrast-threshold bias settings (Sets 1–3), 70 & 180 lx | `DV/*.dat`, 30 recordings, and `LDV/*.txt`, 30 LDV records |

## Folder layout

The data root is `./data/XJTU-DV` inside the repository, or the folder named by the environment variable
`EVSET_DATA`. Place the three archives there and run stage 0:

```bash
export EVSET_DATA=/path/to/XJTU-DV    # optional
bash reproduce.sh 0 0
```

Stage 0 copies the event files into flat sub-folders and leaves the archives untouched:

```
$EVSET_DATA/
  XJTU-DV-Rotor.zip  XJTU-DV-Pump.zip  XJTU-DV-Beam.zip
  Rotor/      angle<1|2|3>_<Healthy|Inner|Outer|Ball>_<1000|2000>.dat
  Pump/       <20|30|40>HZ_<H|I|O|b|cav|MA>_<15|18>_<-30|0|30>.dat
  Beam/       <On|Off>_set<1|2|3>_trail<1..5>.dat
  Beam_LDV/   <On|Off>_set<1|2|3>_trail<1..5>.txt
```

The same layout can be created by hand. `evset/data/registry.py` parses the labels from the file names:

- **Rotor:** viewpoint (`angle1` = −30°, `angle2` = 0°, `angle3` = +30° at 15 cm), ER-8K bearing state (`Healthy`, `Inner`, `Outer`, `Ball`), shaft speed in rpm (`1000`, `2000`).
- **Pump:** drive frequency in Hz (`20`, `30`, `40`; asynchronous motor), class code (`H` healthy, `I` inner race, `O` outer race, `b` ball on the ER-16K bearing; `cav` cavitation via inlet-valve throttling; `MA` labelled rotor misalignment, produced by attaching mass blocks to the rotor disc), camera distance in cm (`15`, `18`), camera angle in degrees (`-30`, `0`, `30`).
- **Beam:** illumination (`Off` = 70 lx, `On` = 180 lx), contrast-threshold bias setting (`set1` highest threshold, `set2` intermediate, `set3` default), trial number (`1..5`). Every trial is paired with the LDV text file of the same name. The LDV folder can be set independently with `EVSET_LDV` (default `$EVSET_DATA/Beam_LDV`); files are read with `numpy.loadtxt(..., skiprows=5)` (time in s, velocity in m/s).

The `.dat` files are Prophesee Event2D recordings (ASCII header, then records of a 32-bit time stamp in µs and a
32-bit word packing x, y and polarity); `evset/data/dat_reader.py` reads them through a memory map.

## Caches

The pipeline writes intermediate representations to `./cache`:

| Cache | Built by | Content |
|---|---|---|
| `rotor_l1`, `beam_l1`, `pump_l1` | stage 1 | per-patch, per-polarity counts (16×16 px patches; 100 µs, 1 ms, 200 µs bins) |
| `rotor_l2`, `rotor_l2_w1`, `rotor_l2_w2` | stage 2 | order-domain tokens (0.5 / 1 / 2 s, hop 0.25 s; submitted implementation) |
| `rotor_l2_w1c`, `pump_l2_w1c` | stage 9 (`run_r1_build.sh`) | causal shaft-frequency order-domain tokens (1 s, hop 0.25 s; strict protocol) |
| `pump_l2`, `pump_l2_w1` | stage 2 | Pump order-domain tokens (0.5 / 1 s) |
| `rotor_l2_w1_fixhz` | stage 2 | tokens on a fixed frequency axis (ablation) |
| `rotor_frames`, `rotor_frames_w1`, `pump_frames_w1` | stage 2 | polarity count images and 8-bin voxel grids for the dense baselines |
| `*_linear_feats*.npz` | stage 3 | pooled features of the linear baselines |
| `rotor_global_rate` | stage 8 | whole-sensor event-rate signal for the spectrogram baseline |

Files named `cache/<name>_build.log` are written by `reproduce.sh`; the GPU queues wait for the line `DONE` in them.
`cache/`, `data/` and run-time logs are excluded from version control by `.gitignore`.
