"""Revision round 1, groups G2 / G3 / P4: summary tables.

G2: same trained model, recording conditions changed after the healthy reference segment (keys of the 'pert' dict).
G3: measured healthy-session difference field added to the test windows (keys of the 'g3' dict; mean over the two signs).
For every condition: window accuracy, healthy recall, fault-only accuracy and in-domain AUROC of 1 - p(healthy);
mean over seeds of the task mean (std over seeds in brackets for accuracy and healthy recall).

usage: python scripts/r1_g_summary.py            -> outputs/r1_g_summary.txt, outputs/r1_g_summary.json
"""
import glob
import json
import os
import re

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(__file__), "..")
NAMES = dict(lovo="Rotor LOVO", cs="Rotor CS", lodo="Rotor LODO", pump_cs="Pump HO-S", pump_lodo="Pump HO-AS", pump_hoset="Pump hold-out setting")
OUT = []


def say(s=""):
    print(s); OUT.append(s)


def metrics(q, y, dom):
    h = y == 0; ph = 1 - q[:, 0]
    au = [roc_auc_score(~h[dom == d], ph[dom == d]) for d in np.unique(dom) if h[dom == d].any() and (~h[dom == d]).any()]
    return dict(acc=float((q.argmax(1) == y).mean()), hrec=float((q[h].argmax(1) == 0).mean()), facc=float((q[~h].argmax(1) == y[~h]).mean()),
                auroc=float(np.mean(au)) if au else float("nan"))


def load(pattern, field):
    """-> {condition: list over seeds of dict(metric -> task mean)}; condition 'orig' = the unperturbed cache / images."""
    res = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "outputs", pattern + "_s[0-9]"))):
        per = {}
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            a = json.load(open(p)); y = np.array(a["ys"]); dom = np.array(a["domains"])
            conds = {"orig": np.array(a["probs"])}
            for k, v in (a.get(field) or {}).items():
                conds[re.sub(r"^g2_(rotor|pump)_", "", k)] = np.array(v)
            if field == "g3":   # mean over the two signs of a field
                for k in sorted({c[:-1] for c in conds if c != "orig"}):
                    per.setdefault(k, []).append({m: float(np.mean([metrics(conds[k + s], y, dom)[m] for s in "+-"])) for m in ("acc", "hrec", "facc", "auroc")})
                per.setdefault("orig", []).append(metrics(conds["orig"], y, dom))
            else:
                for k, q in conds.items():
                    per.setdefault(k, []).append(metrics(q, y, dom))
        for k, v in per.items():
            res.setdefault(k, []).append({m: float(np.mean([t[m] for t in v])) for m in v[0]})
    return res


def table(title, rows, field, order=None):
    """rows: list of (method name, pattern)."""
    data = [(n, load(p, field)) for n, p in rows]; data = [(n, r) for n, r in data if r]
    if not data:
        return {}
    conds = order or list(dict.fromkeys(c for _, r in data for c in r))
    say(f"\n=== {title} ===")
    say(f"{'condition':11s} " + " | ".join(f"{n + ' (n=' + str(len(r['orig'])) + ')':38s}" for n, r in data))
    say(f"{'':11s} " + " | ".join(f"{'acc (sd)':12s} {'hrec (sd)':12s} {'facc':5s} {'auroc':5s}" for _ in data))
    out = {}
    for c in conds:
        cells = []
        for n, r in data:
            if c not in r:
                cells.append(" " * 38); continue
            g = lambda m: np.array([s[m] for s in r[c]])
            sd = lambda m: np.std(g(m), ddof=1) if len(r[c]) > 1 else float("nan")
            cells.append(f"{g('acc').mean():.3f} ({sd('acc'):.3f}) {g('hrec').mean():.3f} ({sd('hrec'):.3f}) {g('facc').mean():.3f} {g('auroc').mean():.3f}")
            out[f"{n}|{c}"] = {m: float(g(m).mean()) for m in ("acc", "hrec", "facc", "auroc")}
        say(f"{c:11s} " + " | ".join(cells))
    return out


G2_ORDER = ["orig", "ctrl", "thin90", "thin70", "thin50", "thinpos70", "flick30", "flick60", "noise0p2", "noise1", "noise5", "noise20", "noise100",
            "noise300", "shift1x", "shift1y", "shift2x"]


def main():
    S = {}
    for k in NAMES:
        S[f"g2|{k}"] = table(f"G2 {NAMES[k]}: recording conditions changed after the reference segment",
                             [("REF-EvSet", f"evset/g2v1_{k}"), ("REF-EvSet (low noise)", f"evset/g2bv1_{k}"), ("REF-EvSet (pump G3 runs)", f"evset/g3v1_{k}"),
                              ("REF-EvSet, >=20 ev mask", f"evset/g2bm20_{k}"), ("SNN+ref", f"baselines/g2v1_snn_ref_{k}"),
                              ("BiFovea-T+ref", f"baselines/g2v1_evit_ref_{k}"), ("CNN+ref", f"baselines/g2v1_cnn_ref_{k}")], "pert", G2_ORDER)
    for k in ("pump_cs", "pump_lodo", "pump_hoset"):
        S[f"g3|{k}"] = table(f"G3 {NAMES[k]}: measured healthy-session difference field added to the test windows (mean of both signs)",
                             [("REF-EvSet", f"evset/g3v1_{k}"), ("SNN+ref", f"baselines/g2v1_snn_ref_{k}"), ("BiFovea-T+ref", f"baselines/g2v1_evit_ref_{k}"),
                              ("CNN+ref", f"baselines/g2v1_cnn_ref_{k}")], "g3", ["orig", "own", "sp1h", "sp2h", "sp1", "sp2", "ang1", "ang2"])
    json.dump(S, open(os.path.join(ROOT, "outputs", "r1_g_summary.json"), "w"), indent=1)
    open(os.path.join(ROOT, "outputs", "r1_g_summary.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
