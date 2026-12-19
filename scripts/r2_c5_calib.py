"""Revision round 2, C5: split-conformal alarm threshold from a few healthy calibration windows (CPU, from the stored
probabilities of the ten-seed v1 runs r1v1_*).

Per test domain: the first n non-overlapping healthy evaluation windows (start >= 3.5 s, 1 s apart) are the calibration set,
threshold = their largest score PH = 1 - p(healthy); a later window raises an alarm if PH > threshold. Under exchangeability
the false-alarm probability is at most 1 / (n + 1). Evaluated on the healthy / fault windows of the same domain that start
after the calibration segment. Mean over (seed, task, domain) units; 95 % interval = bootstrap over (task, domain) clusters.

usage: python scripts/r2_c5_calib.py -> outputs/r2_c5_calib.txt
"""
import glob, json, os
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = []
def say(s=""):
    print(s); OUT.append(s)

NAMES = dict(lovo="Rotor LOVO", cs="Rotor CS", lodo="Rotor LODO", pump_lovo="Pump HO-A", pump_cs="Pump HO-S", pump_lodo="Pump HO-AS")
rng = np.random.default_rng(0)

def units(kind, n, win=1.0):
    """-> {(task, domain): list over seeds of (false-alarm rate, detection rate, FA at 0.5, det at 0.5)}"""
    u = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "outputs", "evset", f"r1v1_{kind}_s[0-9]"))):
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            a = json.load(open(p)); y = np.array(a["ys"]); dom = np.array(a["domains"]); t = np.array(a["t_start"]); ph = 1 - np.array(a["probs"])[:, 0]
            for dd in np.unique(dom):
                h = (dom == dd) & (y == 0); f = (dom == dd) & (y != 0)
                if not h.any() or not f.any():
                    continue
                t0 = t[h].min(); ct = t0 + win * np.arange(n); cal = h & np.isin(np.round(t, 3), np.round(ct, 3))
                if cal.sum() < n:
                    continue
                tend = ct[-1] + win - 1e-6; hh = h & (t >= tend); ff = f & (t >= tend)
                if hh.sum() < 4 or ff.sum() < 4:
                    continue
                thr = ph[cal].max()
                u.setdefault((a["task"], dd), []).append(((ph[hh] > thr).mean(), (ph[ff] > thr).mean(), (ph[hh] > 0.5).mean(), (ph[ff] > 0.5).mean()))
    return u

def ci(u, col):
    keys = list(u); m = np.array([np.mean([x[col] for x in u[k]]) for k in keys])
    bs = [m[rng.integers(0, len(m), len(m))].mean() for _ in range(2000)]
    return m.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), (m > 0).mean()

say(f"{'protocol':<12}{'n':>3} {'nominal':>8} | {'false alarm (95 % CI)':<26} {'domains FA>0':>12} | {'detection (95 % CI)':<26} | {'fixed 0.5: FA':>13} {'det':>6} | units")
for kind in NAMES:
    for n in (1, 2, 3, 5):
        u = units(kind, n)
        if len(u) < 2:
            continue
        fa = ci(u, 0); de = ci(u, 1); f5 = ci(u, 2); d5 = ci(u, 3)
        say(f"{NAMES[kind]:<12}{n:>3} {1 / (n + 1):>8.3f} | {fa[0]:.3f} ({fa[1]:.3f}-{fa[2]:.3f}){'':<8} {fa[3]:>12.2f} | {de[0]:.3f} ({de[1]:.3f}-{de[2]:.3f}){'':<8} | {f5[0]:>13.3f} {d5[0]:>6.3f} | {len(u)}")
    say()
open(os.path.join(ROOT, "outputs", "r2_c5_calib.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
