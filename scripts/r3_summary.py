"""Revision round 3 summary: B4 (in-domain random vs chronological split) and A6 (cross-device detection).
usage: python scripts/r3_summary.py -> outputs/r3_summary.txt"""
import glob, json, os
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(__file__), ".."); OUT = []
def say(s=""):
    print(s); OUT.append(s)

say("B4  In-domain accuracy on Rotor: random 70/30 split of overlapping windows vs chronological split")
say("    (last 30 % of each recording = test, training windows end >= 1 s before the first test window). Mean (std) over seeds 0-2.")
say(f"{'method':<22}{'random 70/30':>16}{'chronological':>16}{'difference':>12}")
for lab, pat in (("REF-EvSet", "evset/r3_b4_{}_ev"), ("SNN + ref.", "baselines/r3_b4_{}_snn_ref"), ("SNN", "baselines/r3_b4_{}_snn_raw"),
                 ("BiFovea-T + ref.", "baselines/r3_b4_{}_evit_ref"), ("BiFovea-T", "baselines/r3_b4_{}_evit_raw"),
                 ("CNN + ref.", "baselines/r3_b4_{}_cnn_ref"), ("CNN", "baselines/r3_b4_{}_cnn_raw")):
    v = {}
    for sp in ("random", "time"):
        v[sp] = [np.mean([json.load(open(p))["acc"] for p in glob.glob(os.path.join(d, "*.json"))]) for d in sorted(glob.glob(os.path.join(ROOT, "outputs", pat.format(sp) + "_s[0-9]"))) if glob.glob(os.path.join(d, "*.json"))]
    if v["random"] and v["time"]:
        say(f"{lab:<22}{np.mean(v['random']):>9.3f} ({np.std(v['random']):.3f}){np.mean(v['time']):>9.3f} ({np.std(v['time']):.3f}){np.mean(v['time']) - np.mean(v['random']):>+12.3f}")

say(); say("A6  Cross-device detection (shared classes). Per target domain: AUROC of PH = 1 - p(healthy); false alarm = healthy windows with")
say("    PH > threshold, detection = fault windows with PH > threshold. Threshold 0.5, or the 99th percentile of PH on the healthy")
say("    evaluation windows of the source device ('src thr'). own = own-recording reference, swap = reference of the sibling session.")
say(f"{'direction':<14}{'method':<12}{'ref':<6}{'4-cls acc':>10}{'AUROC mean':>12}{'worst':>8}{'FA@0.5':>8}{'det@0.5':>9}{'FA@src':>8}{'det@src':>9}")
for dr in ("rotor->pump", "pump->rotor"):
    for lab, m in (("REF-EvSet", "ev"), ("CNN + ref.", "cnn"), ("SNN + ref.", "snn")):
        for key, rn in (("probs", "own"), ("probs_swap", "swap")):
            rows = []
            for p in sorted(glob.glob(os.path.join(ROOT, "outputs", "r3_xdev", f"{m}_s[0-9]", "xdev.json"))):
                r = json.load(open(p))[dr]; q = np.array(r[key]); y = np.array(r["ys"]); dom = np.array(r["domains"]); h = y == 0; ph = 1 - q[:, 0]
                au = [roc_auc_score(~h[dom == d], ph[dom == d]) for d in np.unique(dom) if h[dom == d].any() and (~h[dom == d]).any()]
                thr = np.percentile(r["ph_src_healthy"], 99)
                rows.append(((q.argmax(1) == y).mean(), np.mean(au), np.min(au), (ph[h] > 0.5).mean(), (ph[~h] > 0.5).mean(), (ph[h] > thr).mean(), (ph[~h] > thr).mean()))
            if rows:
                a = np.mean(rows, 0); say(f"{dr:<14}{lab:<12}{rn:<6}{a[0]:>10.3f}{a[1]:>12.3f}{a[2]:>8.3f}{a[3]:>8.3f}{a[4]:>9.3f}{a[5]:>8.3f}{a[6]:>9.3f}   (n={len(rows)})")
open(os.path.join(ROOT, "outputs", "r3_summary.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
