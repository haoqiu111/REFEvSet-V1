"""Revision round 6 (after the second external audit of 2026-12-15). Sequential GPU queue, restartable (.done markers).
Log: outputs/r6.log.

  stage fix (default), submitted implementation (v1), so that the rows stay comparable with the rest of Table 8:
    1. grid-CNN aggregation with 50 % patch dropout, corrected: one mask per mixed sample (round 4 intersected the mask with
       the mask of the mixup partner, so only 25 % of the patches survived) and inverted scaling          r6_griddrop_*
    2. nested selection without the 2-s candidate c7_w2 (under v1 its reference windows overlap the evaluation windows by up
       to 1.25 s): the two outer tasks that had selected it get their runner-up, outer seeds 0-4           b3p_ev_<cfg>_*
       -> outputs/r6_b3_selection.json

  stage strict (python scripts/r6_driver.py strict): Table 8 under the strict protocol (v2, causal cache rotor_l2_w1c),
    seeds 0-2, in the order of importance for the text; the unchanged model is r1v2_* (seeds 0-2).         r6v2_<variant>_*
    End marker ALLDONE_R6_STRICT.
"""
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..")); PY = sys.executable
sys.path.insert(0, os.path.dirname(__file__))
import r4_driver as D4  # noqa: E402  (candidate configurations and inner scores of the nested selection)

KINDS = ["lovo", "cs", "lodo"]
V1 = "--l2 rotor_l2_w1 --win 1.0 --epochs 30 --mixup 0.4 --no-rcn"
V2 = "--l2 rotor_l2_w1c --win 1.0 --epochs 30"          # strict protocol; mixing and FiLM flags are added per variant
STD = "--mixup 0.4 --no-rcn"
LOG = open(os.path.join(ROOT, "outputs", "r6.log"), "a", encoding="utf-8")


def log(msg):
    print(msg, flush=True); LOG.write(msg + "\n"); LOG.flush()


def run(tag, flags, proto, script="train_evset.py", sub="evset"):
    out = os.path.join(ROOT, "outputs", sub, tag)
    if os.path.exists(os.path.join(out, ".done")):
        return
    log(f"### {tag} {time.strftime('%m-%d %H:%M:%S')}")
    p = subprocess.Popen([PY, os.path.join(ROOT, "scripts", script), "--tag", tag] + flags.split(), cwd=ROOT,
                         env=dict(os.environ, EVSET_PROTOCOL=proto, PYTHONIOENCODING="utf-8"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    tail = []
    for line in p.stdout:
        line = line.rstrip(); tail = (tail + [line])[-15:]
        if line.startswith(("[", "==", "protocol")) or "Traceback" in line or "Error" in line:
            log(line)
    if p.wait() == 0:
        open(os.path.join(out, ".done"), "w").close()
    else:
        log(f"FAILED {tag}\n" + "\n".join(tail))


def stage_fix():
    log(f"START_R6_FIX {time.strftime('%m-%d %H:%M:%S')}")
    for s in range(3):
        for k in KINDS:
            run(f"r6_griddrop_{k}_s{s}", f"{V1} --agg grid --grid_drop 0.5 --kind {k} --seed {s} --swap_ref speed", "v1")
    log(f"GRID_DONE {time.strftime('%m-%d %H:%M:%S')}")
    sel = json.load(open(os.path.join(ROOT, "outputs", "r4_b3_selection.json"))); new = {}
    for key, v in sel.items():
        m, k, t = key.split("|"); sc = {c: a for c, a in v["scores"].items() if not (m == "ev" and c == "c7_w2")}
        new[key] = dict(best=max(sc, key=sc.get), scores=sc, ti=v["ti"], changed=max(sc, key=sc.get) != v["best"])
        if new[key]["changed"]:
            log(f"reselect {t}: {v['best']} -> {new[key]['best']}")
    json.dump(new, open(os.path.join(ROOT, "outputs", "r6_b3_selection.json"), "w"), indent=1)
    for s in range(5):
        for key, v in new.items():
            m, k, t = key.split("|")
            if m != "ev" or not v["changed"]:
                continue
            have = [D4.outer_dir(m, "evset", v["best"], k, s)] + glob.glob(os.path.join(ROOT, "outputs", "evset", f"b3p_ev_{v['best']}_{k}_t{v['ti']}_s{s}"))
            if not any(D4.has_task(d, t) for d in have):
                run(f"b3p_ev_{v['best']}_{k}_t{v['ti']}_s{s}", f"{D4.EV[v['best']]} --epochs 30 --kind {k} --seed {s} --only={t} --swap_ref speed", "v1")
    log(f"ALLDONE_R6_FIX {time.strftime('%m-%d %H:%M:%S')}")


STRICT = [  # (name, flags after V2); ordered by how much of the text rests on the row
    ("noref", f"{STD} --no-refch --no-refattr"), ("concat", f"{STD} --ref_mode concat"), ("ratioonly", f"{STD} --ref_mode ratio_only"),
    ("lindiff", f"{STD} --ref_mode lindiff"), ("zscore", f"{STD} --ref_mode zscore"), ("nowhiten", f"{STD} --no_whiten"),
    ("global", f"{STD} --agg global"), ("griddrop", f"{STD} --agg grid --grid_drop 0.5"), ("deepsets", f"{STD} --agg deepsets"),
    ("pmaonly", f"{STD} --n_isab 0"), ("mil", f"{STD} --agg mil"),
    ("nomix", "--no-rcn"), ("keep1", f"{STD} --token_keep 1.0"), ("noxy", f"{STD} --no-xy"),
    ("align", f"{STD} --align 0.1 --dg_clean"), ("dann", f"{STD} --dann 0.3 --dg_clean"), ("o64", f"{STD} --max_orders 64"),
    ("fixhz", STD + " --l2 rotor_l2_w1_fixhz"),
    # remaining rows of Table 8
    ("norefch", f"{STD} --no-refch"), ("grid", f"{STD} --agg grid"), ("mixany", f"{STD} --mix_pair any"), ("mixunion", f"{STD} --mix_mode union"),
    ("mixembed", f"{STD} --mix_mode embed"), ("mixcoord", f"{STD} --mix_mode coord"), ("xyonly", f"{STD} --attr_mode xy"), ("noattr", f"{STD} --no-attr"),
    ("film", "--mixup 0.4"), ("subpatch", f"{STD} --subpatch"), ("cs2", f"{STD} --contrast_scale 2.0"), ("bs32", f"{STD} --bs 32"),
]


def stage_strict(n=None):
    log(f"START_R6_STRICT {time.strftime('%m-%d %H:%M:%S')} ({'all' if n is None else n} variants)")
    for name, flags in STRICT[:n]:
        base = V2 if "--l2 " not in flags else V2.replace("--l2 rotor_l2_w1c ", "")
        for s in range(3):
            for k in KINDS:
                run(f"r6v2_{name}_{k}_s{s}", f"{base} {flags} --kind {k} --seed {s} --swap_ref speed", "v2")
        log(f"VARIANT_DONE {name} {time.strftime('%m-%d %H:%M:%S')}")
    log(f"ALLDONE_R6_STRICT {time.strftime('%m-%d %H:%M:%S')}")


BL = {"snn": "--method snn --norm ref --snn_readout mem --snn_thr 0.5 --lr 3e-4", "evit": "--method evit --norm ref", "cnn": "--method cnn --norm ref"}
G2 = ["ctrl", "thin70", "thin50", "flick60", "noise0p2", "noise1", "noise5", "noise20", "shift1x"]
PUMP2 = "--subset pump --l2 pump_l2_w1c --win 1.0 --epochs 20 --mixup 0.4 --no-rcn"


def stage_table9():
    """Table 9 under the strict protocol: recording-condition changes applied to the evaluation windows only (Rotor)."""
    log(f"START_R6_TABLE9 {time.strftime('%m-%d %H:%M:%S')}")
    el = ",".join(f"g2_rotor_{n}" for n in G2); el20 = ",".join(f"g2_rotor_{n}" for n in ("ctrl", "noise0p2", "noise1", "noise5", "thin50", "shift1x"))
    for s in range(3):
        for k in KINDS:
            run(f"r6v2_g2_{k}_s{s}", f"{V2} {STD} --kind {k} --seed {s} --eval_l2 {el}", "v2")
            for m, f in BL.items():
                run(f"r6v2_g2_{m}_ref_{k}_s{s}", f"{f} --kind {k} --seed {s} --g2 {','.join(G2)}", "v2", "train_sota.py", "baselines")
    for s in range(3):
        for k in KINDS:
            run(f"r6v2_g2m20_{k}_s{s}", f"{V2} {STD} --kind {k} --seed {s} --min_events 20 --eval_l2 {el20}", "v2")
    log(f"ALLDONE_R6_TABLE9 {time.strftime('%m-%d %H:%M:%S')}")


def stage_d1():
    """Single source viewpoint (all ordered pairs of viewpoints) under the strict protocol, Rotor and Pump."""
    log(f"START_R6_D1 {time.strftime('%m-%d %H:%M:%S')}")
    for s in range(3):
        run(f"r6v2_v2v_rotor_s{s}", f"{V2} {STD} --kind lovo --seed {s} --v2v", "v2")
        for m, f in BL.items():
            run(f"r6v2_v2v_{m}_rotor_s{s}", f"{f} --kind lovo --seed {s} --v2v", "v2", "train_sota.py", "baselines")
    for s in range(3):
        run(f"r6v2_v2v_pump_s{s}", f"{PUMP2} --kind pump_lovo --seed {s} --v2v", "v2")
        for m, f in BL.items():
            run(f"r6v2_v2v_{m}_pump_s{s}", f"--subset pump {f} --kind pump_lovo --seed {s} --v2v", "v2", "train_sota.py", "baselines")
    log(f"ALLDONE_R6_D1 {time.strftime('%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    # usage: r6_driver.py [wait] [fix] [strict18] [table9] [d1] [strict]   (stages run in the order given; default: fix)
    args = sys.argv[1:] or ["fix"]
    for a in args:
        if a == "wait":   # wait for the running fix stage of another process (one GPU job at a time)
            while "ALLDONE_R6_FIX" not in open(os.path.join(ROOT, "outputs", "r6.log"), encoding="utf-8").read():
                time.sleep(60)
        elif a == "fix":
            stage_fix()
        elif a == "strict18":
            stage_strict(18)
        elif a == "strict":
            stage_strict()
        elif a == "table9":
            stage_table9()
        elif a == "d1":
            stage_d1()
    log(f"ALLDONE_R6_QUEUE {' '.join(args)} {time.strftime('%m-%d %H:%M:%S')}")
