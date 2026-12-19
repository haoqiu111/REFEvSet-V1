"""R7 (third audit, 2026-12-16): (x, y) ablation on the held-out camera angle of Pump (HO-A) under the strict protocol.

Reviewer 1 (comment 7) asked for the (x, y) ablation on a held-out viewpoint / angle. The strict queue (r6) covered Rotor
only. Here: REF-EvSet without (x, y) on Pump HO-A, strict protocol (v2, cache pump_l2_w1c), seeds 0-2, and the unchanged
configuration repeated in the same batch (run-to-run variation against r1v2_pump_lovo_s0..2).

usage: python scripts/r7_driver.py      -> outputs/evset/r7v2_{noxy,ctrl}_pump_lovo_s{0,1,2}, log outputs/r7.log, end marker ALLDONE_R7
"""
import os, subprocess, sys, time

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..")); PY = sys.executable
LOG = open(os.path.join(ROOT, "outputs", "r7.log"), "a", encoding="utf-8")
PUMP2 = "--subset pump --l2 pump_l2_w1c --win 1.0 --epochs 20 --mixup 0.4 --no-rcn"   # as r1v2_pump_lovo_*


def log(msg):
    print(msg, flush=True); LOG.write(msg + "\n"); LOG.flush()


def run(tag, flags):
    out = os.path.join(ROOT, "outputs", "evset", tag)
    if os.path.exists(os.path.join(out, ".done")):
        return
    log(f"### {tag} {time.strftime('%m-%d %H:%M:%S')}")
    p = subprocess.Popen([PY, os.path.join(ROOT, "scripts", "train_evset.py"), "--tag", tag] + flags.split(), cwd=ROOT,
                         env=dict(os.environ, EVSET_PROTOCOL="v2", PYTHONIOENCODING="utf-8"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    tail = []
    for line in p.stdout:
        line = line.rstrip(); tail = (tail + [line])[-15:]
        if line.startswith(("[", "==", "protocol")) or "Traceback" in line or "Error" in line:
            log(line)
    if p.wait() == 0:
        open(os.path.join(out, ".done"), "w").close()
    else:
        log(f"FAILED {tag}\n" + "\n".join(tail))


if __name__ == "__main__":
    log(f"START_R7 {time.strftime('%m-%d %H:%M:%S')}")
    for name, extra in (("noxy", "--no-xy"), ("ctrl", "")):
        for s in range(3):
            run(f"r7v2_{name}_pump_lovo_s{s}", f"{PUMP2} {extra} --kind pump_lovo --seed {s} --swap_ref setting")
    log(f"ALLDONE_R7 {time.strftime('%m-%d %H:%M:%S')}")
