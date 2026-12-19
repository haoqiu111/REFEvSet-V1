"""Revision round 5 (2026-12-15): the strict-protocol column of the main tables and the remaining fairness items.
Sequential GPU queue, restartable (.done markers; runs that existed before the first start are kept). Log: outputs/r5.log,
end marker ALLDONE_R5. Stages, in order of importance:

  1. strict protocol (EVSET_PROTOCOL=v2), seeds 3-4: REF-EvSet and the three + ref. baselines on every Rotor and Pump
     protocol (seeds 0-2 exist, r1v2_*); Pump HO-S / HO-A baselines, which were missing, for seeds 0-4
  2. EVS-T + ref.: ten seeds under both protocols, and equal budget (30 epochs + mixup, five seeds, submitted implementation)
  3. the rows of Table 3 that used 0.5-s windows, rerun with 1-s windows (EF-CNN, Vox-CNN; three seeds, both protocols)
  4. the remaining rows of Table 3 under the strict protocol (raw paradigms, spectrogram CNN, SSL, AdaBN / TENT; three seeds)
  5. strict protocol, seeds 5-9 of stage 1
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..")); PY = sys.executable
RK = ["lovo", "cs", "lodo"]; PK = ["pump_hoset", "pump_cs", "pump_lodo", "pump_lovo"]
ROT = {"v1": "--l2 rotor_l2_w1 --win 1.0 --epochs 30 --mixup 0.4 --no-rcn --swap_ref speed", "v2": "--l2 rotor_l2_w1c --win 1.0 --epochs 30 --mixup 0.4 --no-rcn --swap_ref speed"}
PUMP = {"v2": "--subset pump --l2 pump_l2_w1c --win 1.0 --epochs 20 --mixup 0.4 --no-rcn --swap_ref setting"}
BL = {"snn": "--method snn --norm ref --snn_readout mem --snn_thr 0.5 --lr 3e-4", "evit": "--method evit --norm ref", "cnn": "--method cnn --norm ref"}
LEG = os.path.join(ROOT, "outputs", "r5_legacy.json")


def log(msg):
    print(msg, flush=True); LOG.write(msg + "\n"); LOG.flush()


def run(script, sub, tag, flags, proto):
    out = os.path.join(ROOT, "outputs", sub, tag)
    if os.path.exists(os.path.join(out, ".done")) or f"{sub}/{tag}" in LEGACY:
        return
    log(f"### {tag} [{proto}] {time.strftime('%m-%d %H:%M:%S')}")
    p = subprocess.Popen([PY, os.path.join(ROOT, "scripts", script), "--tag", tag] + flags.split(), cwd=ROOT, env=dict(os.environ, EVSET_PROTOCOL=proto, PYTHONIOENCODING="utf-8"),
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


def strict(seeds):
    for s in seeds:
        for k in RK:
            run("train_evset.py", "evset", f"r1v2_{k}_s{s}", f"{ROT['v2']} --kind {k} --seed {s}", "v2")
            for m, f in BL.items():
                run("train_sota.py", "baselines", f"r1v2_{m}_ref_{k}_s{s}", f"{f} --kind {k} --seed {s} --swap_ref speed", "v2")
        for k in PK:
            run("train_evset.py", "evset", f"r1v2_{k}_s{s}", f"{PUMP['v2']} --kind {k} --seed {s}", "v2")
            for m, f in BL.items():
                run("train_sota.py", "baselines", f"r1v2_{m}_ref_{k}_s{s}", f"--subset pump {f} --kind {k} --seed {s} --swap_ref setting", "v2")
        log(f"STRICT_SEED_DONE {s} {time.strftime('%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    if not os.path.exists(LEG):   # runs made by the earlier shell queues carry no .done marker
        json.dump(sorted(f"{sub}/{d}" for sub in ("evset", "baselines") for d in os.listdir(os.path.join(ROOT, "outputs", sub)) if d.startswith(("r1v2_", "r1v1_"))), open(LEG, "w"))
    LEGACY = set(json.load(open(LEG)))
    LOG = open(os.path.join(ROOT, "outputs", "r5.log"), "a", encoding="utf-8"); log(f"START_R5 {time.strftime('%m-%d %H:%M:%S')}")
    # 1
    strict(range(5)); log(f"STAGE1_DONE {time.strftime('%m-%d %H:%M:%S')}")
    # 2
    for s in range(10):
        for k in RK:
            for pr in ("v1", "v2"):
                run("train_sota.py", "baselines", f"r1{pr}_evstr_ref_{k}_s{s}", f"--method evstr --norm ref --kind {k} --seed {s} --swap_ref speed", pr)
            if s < 5:
                run("train_sota.py", "baselines", f"b2_evstr_mix_{k}_s{s}", f"--method evstr --norm ref --kind {k} --seed {s} --swap_ref speed --epochs 30 --mixup 0.4", "v1")
    log(f"STAGE2_DONE {time.strftime('%m-%d %H:%M:%S')}")
    # 3
    W1 = "--l2 rotor_l2_w1 --frames rotor_frames_w1 --epochs 20"
    for s in range(3):
        for pr in ("v1", "v2"):
            for k in RK:
                run("train_sota.py", "baselines", f"r5{pr}_cnn_raw_{k}_s{s}", f"--method cnn --norm raw --kind {k} --seed {s}", pr)
                run("train_baseline_cnn.py", "baselines", f"r5{pr}_voxel_raw_{k}_s{s}", f"{W1} --rep voxel --norm raw --kind {k} --seed {s}", pr)
        run("train_baseline_cnn.py", "baselines", f"r5v1_voxel_raw_indomain_s{s}", f"{W1} --rep voxel --norm raw --kind indomain --seed {s}", "v1")
    log(f"STAGE3_DONE {time.strftime('%m-%d %H:%M:%S')}")
    # 4
    OTHER = {"snn_raw": "--method snn --norm raw --snn_readout mem --snn_thr 0.5 --lr 3e-4", "evit_raw": "--method evit --norm raw", "evstr_raw": "--method evstr --norm raw",
             "spec_raw": "--method spec --norm raw", "spec_ref": "--method spec --norm ref", "ssl_strict": "--method ssl --variant strict", "ssl_relaxed": "--method ssl --variant relaxed",
             "tta": "--method tta --norm raw"}
    for s in range(3):
        for k in RK:
            for n, f in OTHER.items():
                run("train_sota.py", "baselines", f"r5v2_{n}_{k}_s{s}", f"{f} --kind {k} --seed {s}", "v2")
    log(f"STAGE4_DONE {time.strftime('%m-%d %H:%M:%S')}")
    # 5
    strict(range(5, 10))
    log(f"ALLDONE_R5 {time.strftime('%m-%d %H:%M:%S')}")
