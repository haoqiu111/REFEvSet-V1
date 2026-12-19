"""Follow-up to the external audit of 2026-12-14 (CPU only, from stored outputs).

(1) C5 on the scenario where a recalibrated threshold is actually needed: the healthy reference comes from ANOTHER recording
    session (probs_swap of the ten-seed runs r1v1_*). Threshold = largest PH of the first n non-overlapping healthy windows
    of the target domain (scored with the swapped reference), evaluated on the later healthy / fault windows.
    The number of (task, domain) units is printed for every n; units with fewer than 4 later healthy windows are dropped.
(2) C6 at one operating point for all scores: PH of the learned models thresholded like the simple scores
    (95th percentile of the healthy evaluation windows of the OTHER target domains of the same task).
(3) E3 at high event counts: ratio bias from the measured bias(N) curve up to N_ref = 17 000.

usage: python scripts/r2_review_fixes.py -> outputs/r2_review_fixes.txt
"""
import glob, json, os, re
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(__file__), ".."); OUT = []
def say(s=""):
    print(s); OUT.append(s)
rng = np.random.default_rng(0)
TAG = os.environ.get("R2FIX_TAG", "r1v1")   # r1v1 = submitted implementation, r1v2 = strict protocol (second audit, 12-15)
NAMES = dict(lovo="Rotor LOVO", cs="Rotor CS", lodo="Rotor LODO", pump_lovo="Pump HO-A", pump_cs="Pump HO-S", pump_lodo="Pump HO-AS", pump_hoset="Pump hold-out setting")


def units(kind, n, key, win=1.0):
    u = {}; tot = set()
    for d in sorted(glob.glob(os.path.join(ROOT, "outputs", "evset", f"{TAG}_{kind}_s[0-9]"))):
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            a = json.load(open(p))
            if key not in a:
                continue
            y = np.array(a["ys"]); dom = np.array(a["domains"]); t = np.array(a["t_start"]); ph = 1 - np.array(a[key])[:, 0]
            for dd in np.unique(dom):
                h = (dom == dd) & (y == 0); f = (dom == dd) & (y != 0)
                if not h.any() or not f.any():
                    continue
                tot.add((a["task"], dd)); ct = t[h].min() + win * np.arange(n); cal = h & np.isin(np.round(t, 3), np.round(ct, 3))
                tend = ct[-1] + win - 1e-6; hh = h & (t >= tend); ff = f & (t >= tend)
                if cal.sum() < n or hh.sum() < 4 or ff.sum() < 4:
                    continue
                thr = ph[cal].max()
                u.setdefault((a["task"], dd), []).append(((ph[hh] > thr).mean(), (ph[ff] > thr).mean(), (ph[hh] > 0.5).mean(), (ph[ff] > 0.5).mean(),
                                                          roc_auc_score(np.r_[np.zeros(hh.sum()), np.ones(ff.sum())], np.r_[ph[hh], ph[ff]])))
    return u, len(tot)


def ci(u, col):
    m = np.array([np.mean([x[col] for x in v]) for v in u.values()]); bs = [m[rng.integers(0, len(m), len(m))].mean() for _ in range(2000)]
    return m.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


say("=== (1) C5: conformal threshold when the reference comes from another recording session (REF-EvSet, ten seeds) ===")
say("FA = healthy windows flagged, det = fault windows flagged; 95 % interval = bootstrap over (task, domain) units")
for key, lab in (("probs_swap", "reference of the sibling session"), ("probs", "own-recording reference (for comparison)")):
    say(f"\n--- {lab}")
    say(f"{'protocol':<24}{'n':>3}{'nominal':>9} | {'conformal FA (95 % CI)':<24}{'det':>7} | {'fixed 0.5: FA':>14}{'det':>7} | {'AUROC':>6} | units used / all")
    for kind in NAMES:
        for n in (1, 2, 3, 5):
            u, tot = units(kind, n, key)
            if len(u) < 2:
                continue
            fa = ci(u, 0); say(f"{NAMES[kind]:<24}{n:>3}{1 / (n + 1):>9.3f} | {fa[0]:.3f} ({fa[1]:.3f}-{fa[2]:.3f})     {ci(u, 1)[0]:>7.3f} | {ci(u, 2)[0]:>14.3f}{ci(u, 3)[0]:>7.3f} | {ci(u, 4)[0]:>6.3f} | {len(u)} / {tot}")

say("\n=== (2) C6: PH of the learned models at the operating point of the simple scores ===")
say("threshold = 95th percentile of PH on the healthy evaluation windows of the other target domains of the task (tasks with one target domain: other tasks' domains are not available -> skipped)")
say(f"{'model':<22}{'protocol':<14}{'AUROC':>7}{'worst':>7}{'false alarm':>13}{'detection':>11}{'units':>7}")
for lab, pre in (("REF-EvSet", "evset/" + TAG + "_{}"), ("SNN + ref.", "baselines/" + TAG + "_snn_ref_{}"), ("BiFovea-T + ref.", "baselines/" + TAG + "_evit_ref_{}"), ("CNN + ref.", "baselines/" + TAG + "_cnn_ref_{}")):
    for k in ("lovo", "cs", "pump_lovo", "pump_cs"):
        au, fa, de = {}, {}, {}
        for p in glob.glob(os.path.join(ROOT, "outputs", pre.format(k) + "_s[0-9]", "*.json")):
            a = json.load(open(p)); y = np.array(a["ys"]); dom = np.array(a["domains"]); ph = 1 - np.array(a["probs"])[:, 0]; h = y == 0
            for d in np.unique(dom):
                m = dom == d; oth = (dom != d) & h
                if not oth.any() or not (m & h).any() or not (m & ~h).any():
                    continue
                thr = np.percentile(ph[oth], 95); kk = (a["task"], d)
                au.setdefault(kk, []).append(roc_auc_score(~h[m], ph[m])); fa.setdefault(kk, []).append((ph[m & h] > thr).mean()); de.setdefault(kk, []).append((ph[m & ~h] > thr).mean())
        if au:
            f = lambda dd: np.array([np.mean(v) for v in dd.values()])
            say(f"{lab:<22}{NAMES[k]:<14}{f(au).mean():>7.3f}{f(au).min():>7.3f}{f(fa).mean():>13.3f}{f(de).mean():>11.3f}{len(au):>7}")

say("\n=== (3) E3 at high event counts: bias of the log ratio to the reference, from the measured bias(N) of r2_e_null.txt ===")
txt = open(os.path.join(ROOT, "outputs", "r2_e_null.txt"), encoding="utf-8").read()
for cache in ("rotor_l2_w1", "pump_l2_w1"):
    line = re.search(re.escape(f"--- {cache}, healthy recordings") + r".*?\n\s*N \(geometric bin centre\): (.*)", txt).group(1)
    pts = [(float(a), float(b)) for a, b in re.findall(r"(\d+): ([+-][\d.]+)", line)]; N = np.array([p[0] for p in pts]); B = np.array([p[1] for p in pts])
    f = lambda n: np.interp(np.log(n), np.log(N), B)
    say(f"--- {cache}: bias(N) measured up to N = {N.max():.0f} events per patch and window")
    for k in (0.5, 0.7, 1.5, 2.0):
        say(f"  window rate = {k} x reference rate -> ratio bias: " + "  ".join(f"N_ref {n}: {f(min(k * n, N.max())) - f(n):+.3f}" for n in (1000, 3000, 5000, 8000, 12000, 17000) if k * n <= N.max() * 1.001))
open(os.path.join(ROOT, "outputs", "r2_review_fixes.txt" if TAG == "r1v1" else f"r6_review_fixes_{TAG}.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
