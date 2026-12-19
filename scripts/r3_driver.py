"""Revision round 3: B4 (in-domain, random vs chronological split, Rotor) and A6 (cross-device detection re-check).
Sequential GPU queue, restartable (.done markers). Log: outputs/r3.log, end marker ALLDONE_R3."""
import os
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(__file__), ".."); PY = sys.executable
LOG = open(os.path.join(ROOT, "outputs", "r3.log"), "a", encoding="utf-8")


def log(m):
    print(m, flush=True); LOG.write(m + "\n"); LOG.flush()


def run(script, sub, tag, flags, env=None):
    out = os.path.join(ROOT, "outputs", sub, tag)
    if os.path.exists(os.path.join(out, ".done")):
        return
    log(f"### {tag} {time.strftime('%m-%d %H:%M:%S')}")
    p = subprocess.Popen([PY, os.path.join(ROOT, "scripts", script), "--tag", tag] + flags.split(), cwd=ROOT,
                         env=dict(os.environ, EVSET_PROTOCOL="v1", PYTHONIOENCODING="utf-8", **(env or {})), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    tail = []
    for line in p.stdout:
        line = line.rstrip(); tail = (tail + [line])[-15:]
        if line.startswith(("[", "==")) or "Traceback" in line or "Error" in line:
            log(line)
    if p.wait() == 0:
        os.makedirs(out, exist_ok=True); open(os.path.join(out, ".done"), "w").close()
    else:
        log(f"FAILED {tag}\n" + "\n".join(tail))


log(f"START_R3 {time.strftime('%m-%d %H:%M:%S')}")
SNN = "--snn_readout mem --snn_thr 0.5 --lr 3e-4"
for s in (0, 1, 2):
    for split in ("random", "time"):
        e = dict(EVSET_INDOMAIN=split)
        run("train_evset.py", "evset", f"r3_b4_{split}_ev_s{s}", f"--kind indomain --seed {s} --l2 rotor_l2_w1 --win 1.0 --epochs 30 --mixup 0.4 --no-rcn", e)
        for m, extra in (("snn", SNN), ("evit", ""), ("cnn", "")):
            for norm in ("ref", "raw"):
                run("train_sota.py", "baselines", f"r3_b4_{split}_{m}_{norm}_s{s}", f"--method {m} --norm {norm} --kind indomain --seed {s} {extra}", e)
log(f"B4_DONE {time.strftime('%m-%d %H:%M:%S')}")
for s in (0, 1, 2):
    for m in ("ev", "cnn", "snn"):
        run("r3_a6_xdev.py", "r3_xdev", f"{m}_s{s}", f"--method {m} --seed {s}")
log(f"ALLDONE_R3 {time.strftime('%m-%d %H:%M:%S')}")
