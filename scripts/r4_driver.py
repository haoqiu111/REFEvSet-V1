"""Revision round 4 (after the external audit of 2026-12-14). Sequential GPU queue, restartable (.done markers).
Log: outputs/r4.log, end marker ALLDONE_R4.

  1. grid-CNN aggregation with 50 % patch dropout (the set model drops 50 % of its tokens)          r4_griddrop_*
  2. alignment / domain-adversarial terms active together with mixing (--dg_clean), batch size 16   r4_align_*, r4_dann_*
  3. nested selection B3, redone:
       - baselines get lr 1e-4 as well (8 configurations per method, as REF-EvSet)
       - inner validation with seeds 0, 1, 2
       - the configuration is selected SEPARATELY FOR EVERY OUTER TASK from the inner folds of that task only
         (its target domain is in none of them), outer test with seeds 0-4
"""
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..")); PY = sys.executable
KINDS = ["lovo", "cs", "lodo"]
ROT = "--l2 rotor_l2_w1 --win 1.0 --epochs 30 --mixup 0.4 --no-rcn"
EV = {"c1_sub": "--l2 rotor_l2_w1 --win 1.0 --mixup 0.4 --no-rcn",
      "c2_lr1e-4": "--l2 rotor_l2_w1 --win 1.0 --mixup 0.4 --no-rcn --lr 1e-4",
      "c3_lr1e-3": "--l2 rotor_l2_w1 --win 1.0 --mixup 0.4 --no-rcn --lr 1e-3",
      "c4_nomix": "--l2 rotor_l2_w1 --win 1.0 --no-rcn",
      "c5_film": "--l2 rotor_l2_w1 --win 1.0 --mixup 0.4",
      "c6_w05": "--l2 rotor_l2 --win 0.5 --mixup 0.4 --no-rcn",
      "c7_w2": "--l2 rotor_l2_w2 --win 2.0 --mixup 0.4 --no-rcn",
      "c8_keep1": "--l2 rotor_l2_w1 --win 1.0 --mixup 0.4 --no-rcn --token_keep 1.0"}
BL_METHOD = {"snn": "--method snn --norm ref --snn_readout mem --snn_thr 0.5", "evit": "--method evit --norm ref", "cnn": "--method cnn --norm ref"}
BL = {f"lr{lr}_{'mix' if mx else 'nomix'}": f"--lr {lr} --epochs 30" + (" --mixup 0.4" if mx else "") for lr in ("1e-4", "3e-4", "1e-3", "3e-3") for mx in (0, 1)}
METHODS = [("ev", EV, "evset")] + [(m, BL, "baselines") for m in BL_METHOD]
LOG = open(os.path.join(ROOT, "outputs", "r4.log"), "a", encoding="utf-8")


def log(msg):
    print(msg, flush=True); LOG.write(msg + "\n"); LOG.flush()


def run(script, sub, tag, flags):
    out = os.path.join(ROOT, "outputs", sub, tag)
    if os.path.exists(os.path.join(out, ".done")):
        return
    log(f"### {tag} {time.strftime('%m-%d %H:%M:%S')}")
    p = subprocess.Popen([PY, os.path.join(ROOT, "scripts", script), "--tag", tag] + flags.split(), cwd=ROOT, env=dict(os.environ, EVSET_PROTOCOL="v1", PYTHONIOENCODING="utf-8"),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    tail = []
    for line in p.stdout:
        line = line.rstrip(); tail = (tail + [line])[-15:]
        if line.startswith(("[", "==")) or "Traceback" in line or "Error" in line:
            log(line)
    if p.wait() == 0:
        open(os.path.join(out, ".done"), "w").close()
    else:
        log(f"FAILED {tag}\n" + "\n".join(tail))


def train(m, cfg, kind, seed, tag, extra):
    if m == "ev":
        run("train_evset.py", "evset", tag, f"{EV[cfg]} --epochs 30 --kind {kind} --seed {seed} {extra}")
    else:
        run("train_sota.py", "baselines", tag, f"{BL_METHOD[m]} {BL[cfg]} --kind {kind} --seed {seed} {extra}")


def inner_scores(m, cfgs, sub, kind):
    """-> {outer task: {cfg: mean over seeds of the mean inner-fold accuracy}}"""
    sc = {}
    for c in cfgs:
        for s in range(3):
            d = os.path.join(ROOT, "outputs", sub, f"b3i_{m}_{c}_{kind}_s{s}")
            if not os.path.exists(os.path.join(d, ".done")):
                continue
            per = {}
            for p in glob.glob(os.path.join(d, "*.json")):
                a = json.load(open(p)); per.setdefault(a["task"].split("|")[0], []).append(a["acc"])
            for t, v in per.items():
                sc.setdefault(t, {}).setdefault(c, []).append(float(np.mean(v)))
    return {t: {c: float(np.mean(v)) for c, v in d.items()} for t, d in sc.items()}


def outer_dir(m, sub, cfg, kind, seed):
    """existing full run of this configuration on the outer tasks, if any"""
    if m == "ev" and cfg == "c1_sub":
        return os.path.join(ROOT, "outputs", sub, f"r1v1_{kind}_s{seed}")
    return os.path.join(ROOT, "outputs", sub, f"b3o_{m}_{cfg}_{kind}_s{seed}")


def has_task(d, task):
    return os.path.exists(d) and any(json.load(open(p))["task"] == task for p in glob.glob(os.path.join(d, "*.json")))


def main():
    log(f"START_R4 {time.strftime('%m-%d %H:%M:%S')}")
    for s in range(3):
        for k in KINDS:
            run("train_evset.py", "evset", f"r4_griddrop_{k}_s{s}", f"{ROT} --agg grid --grid_drop 0.5 --kind {k} --seed {s} --swap_ref speed")
    log(f"GRID_DONE {time.strftime('%m-%d %H:%M:%S')}")
    for s in range(3):
        for k in KINDS:
            run("train_evset.py", "evset", f"r4_align_{k}_s{s}", f"{ROT} --align 0.1 --dg_clean --kind {k} --seed {s} --swap_ref speed")
            run("train_evset.py", "evset", f"r4_dann_{k}_s{s}", f"{ROT} --dann 0.3 --dg_clean --kind {k} --seed {s} --swap_ref speed")
    log(f"DG_DONE {time.strftime('%m-%d %H:%M:%S')}")
    # ---- inner validation: missing configurations of seed 0 first, then seeds 1 and 2
    for s in range(3):
        for k in KINDS:
            for m, cfgs, sub in METHODS:
                for c in cfgs:
                    train(m, c, k, s, f"b3i_{m}_{c}_{k}_s{s}", "--inner_val")
        log(f"INNER_DONE seed {s} {time.strftime('%m-%d %H:%M:%S')}")
    # ---- selection per outer task, outer test of the selected configuration (seeds 0-4)
    sel = {}
    for m, cfgs, sub in METHODS:
        for k in KINDS:
            for ti, (t, sc) in enumerate(sorted(inner_scores(m, cfgs, sub, k).items())):
                best = max(sc, key=sc.get); sel[f"{m}|{k}|{t}"] = dict(best=best, scores=sc, ti=ti)
                log(f"select {m:5s} {t:20s}: {best:14s} " + " ".join(f"{c}={v:.3f}" for c, v in sc.items()))
    json.dump(sel, open(os.path.join(ROOT, "outputs", "r4_b3_selection.json"), "w"), indent=1)
    for s in range(5):
        for key, v in sel.items():
            m, k, t = key.split("|"); sub = "evset" if m == "ev" else "baselines"
            if not has_task(outer_dir(m, sub, v["best"], k, s), t):
                train(m, v["best"], k, s, f"b3p_{m}_{v['best']}_{k}_t{v['ti']}_s{s}", f"--only={t} --swap_ref speed")
    log(f"ALLDONE_R4 {time.strftime('%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
