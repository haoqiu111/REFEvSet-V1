"""Revision round 1, groups B2 + B3 (Rotor): equal training budget and nested configuration selection.

Every method gets the same budget: 30 epochs and a grid of the same size, scored ONLY on validation domains taken from
the source side of each task (leave-one-source-view-out, scripts/train_*.py --inner_val); the outer target is never used
for the choice. Per method and protocol the configuration with the highest mean validation accuracy (seed 0) is then
trained on all source domains and tested on the target (seeds 0-4).
  baselines (SNN / BiFovea-T / EF-CNN, all + ref.): learning rate {3e-4, 1e-3, 3e-3} x input mixup {off, 0.4}   (6)
  REF-EvSet: learning rate {1e-4, 3e-4, 1e-3} at the submitted setting, no mixup, FiLM on, 0.5-s and 2-s windows,
             no token sub-sampling                                                                                 (8)
B2 (direct comparison, no selection): outer test of the baselines with mixup at their own default learning rate and of
REF-EvSet without mixup / without token sub-sampling, seeds 0-2.
One GPU job at a time; a run is skipped when its output directory holds the marker file .done.

usage: python scripts/r1_b3_driver.py            (log: outputs/r1_B3.log)
"""
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
PY = sys.executable
KINDS = ["lovo", "cs", "lodo"]
EV = {"c1_sub": "--l2 rotor_l2_w1 --win 1.0 --mixup 0.4 --no-rcn",
      "c2_lr1e-4": "--l2 rotor_l2_w1 --win 1.0 --mixup 0.4 --no-rcn --lr 1e-4",
      "c3_lr1e-3": "--l2 rotor_l2_w1 --win 1.0 --mixup 0.4 --no-rcn --lr 1e-3",
      "c4_nomix": "--l2 rotor_l2_w1 --win 1.0 --no-rcn",
      "c5_film": "--l2 rotor_l2_w1 --win 1.0 --mixup 0.4",
      "c6_w05": "--l2 rotor_l2 --win 0.5 --mixup 0.4 --no-rcn",
      "c7_w2": "--l2 rotor_l2_w2 --win 2.0 --mixup 0.4 --no-rcn",
      "c8_keep1": "--l2 rotor_l2_w1 --win 1.0 --mixup 0.4 --no-rcn --token_keep 1.0"}
BL_METHOD = {"snn": "--method snn --norm ref --snn_readout mem --snn_thr 0.5", "evit": "--method evit --norm ref", "cnn": "--method cnn --norm ref"}
BL = {f"lr{lr}_{'mix' if mx else 'nomix'}": f"--lr {lr} --epochs 30" + (" --mixup 0.4" if mx else "") for lr in ("3e-4", "1e-3", "3e-3") for mx in (0, 1)}
BL_DEFAULT_MIX = {"snn": "lr3e-4_mix", "evit": "lr1e-3_mix", "cnn": "lr1e-3_mix"}   # own default learning rate + mixup, 30 epochs
LOG = open(os.path.join(ROOT, "outputs", "r1_B3.log"), "a", encoding="utf-8")


def log(msg):
    print(msg, flush=True); LOG.write(msg + "\n"); LOG.flush()


def run(script, sub, tag, flags):
    out = os.path.join(ROOT, "outputs", sub, tag)
    if os.path.exists(os.path.join(out, ".done")):
        return
    log(f"### {tag} {time.strftime('%H:%M:%S')}")
    env = dict(os.environ, EVSET_PROTOCOL="v1")
    p = subprocess.Popen([PY, os.path.join(ROOT, "scripts", script), "--tag", tag] + flags.split(), cwd=ROOT, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    tail = []
    for line in p.stdout:
        line = line.rstrip(); tail = (tail + [line])[-15:]
        if line.startswith(("[", "==", "protocol")) or "Traceback" in line or "Error" in line:
            log(line)
    if p.wait() == 0:
        open(os.path.join(out, ".done"), "w").close()
    else:
        log(f"FAILED {tag}\n" + "\n".join(tail))


def ev(tag, cfg, kind, seed, inner):
    run("train_evset.py", "evset", tag, f"{EV[cfg]} --epochs 30 --kind {kind} --seed {seed}" + (" --inner_val" if inner else " --swap_ref speed"))


def bl(tag, m, cfg, kind, seed, inner):
    run("train_sota.py", "baselines", tag, f"{BL_METHOD[m]} {BL[cfg]} --kind {kind} --seed {seed}" + (" --inner_val" if inner else " --swap_ref speed"))


def mean_acc(sub, tag):
    fs = [f for f in glob.glob(os.path.join(ROOT, "outputs", sub, tag, "*.json"))]
    return float(np.mean([json.load(open(f))["acc"] for f in fs])) if fs and os.path.exists(os.path.join(ROOT, "outputs", sub, tag, ".done")) else float("nan")


def main():
    # ---- stage 1: B2 direct runs on the outer tasks (seeds 0-2)
    for s in range(3):
        for k in KINDS:
            for m in BL_METHOD:
                bl(f"b3o_{m}_{BL_DEFAULT_MIX[m]}_{k}_s{s}", m, BL_DEFAULT_MIX[m], k, s, False)
            for cfg in ("c4_nomix", "c8_keep1"):
                ev(f"b3o_ev_{cfg}_{k}_s{s}", cfg, k, s, False)
    log(f"STAGE1_DONE {time.strftime('%H:%M:%S')}")
    # ---- stage 2: inner validation (seed 0)
    for k in KINDS:
        for m in BL_METHOD:
            for cfg in BL:
                bl(f"b3i_{m}_{cfg}_{k}_s0", m, cfg, k, 0, True)
        for cfg in EV:
            ev(f"b3i_ev_{cfg}_{k}_s0", cfg, k, 0, True)
    log(f"STAGE2_DONE {time.strftime('%H:%M:%S')}")
    # ---- stage 3: selection per method and protocol, outer test of the selected configuration (seeds 0-4)
    sel = {}
    for m, cfgs, sub in [("ev", EV, "evset")] + [(m, BL, "baselines") for m in BL_METHOD]:
        for k in KINDS:
            sc = {c: mean_acc(sub, f"b3i_{m}_{c}_{k}_s0") for c in cfgs}
            ok = {c: v for c, v in sc.items() if v == v}
            if not ok:
                log(f"NO INNER RESULT {m} {k}"); continue
            best = max(ok, key=ok.get); sel[f"{m}|{k}"] = dict(best=best, scores=sc)
            log(f"select {m:5s} {k:5s}: {best}  " + "  ".join(f"{c}={v:.3f}" for c, v in sc.items()))
    json.dump(sel, open(os.path.join(ROOT, "outputs", "r1_b3_selection.json"), "w"), indent=1)
    for s in range(5):
        for key, v in sel.items():
            m, k = key.split("|"); cfg = v["best"]
            if m == "ev":
                if cfg != "c1_sub":   # the submitted configuration already has ten seeds (outputs/evset/r1v1_<kind>_s*)
                    ev(f"b3o_ev_{cfg}_{k}_s{s}", cfg, k, s, False)
            else:
                bl(f"b3o_{m}_{cfg}_{k}_s{s}", m, cfg, k, s, False)
    log("ALLDONE_B3")


if __name__ == "__main__":
    main()
