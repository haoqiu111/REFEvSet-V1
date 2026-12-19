"""Revision round 1, group A: summary of the other-session reference control.

For every run directory given as outputs/<group>/<tag-prefix> (seeds are globbed as <prefix>_s*), the script reports per protocol
  acc_own / acc_swap           window accuracy with the own-recording reference / with the sibling-session healthy reference
  hrec_own / hrec_swap         healthy recall (1 - false-alarm rate of the argmax decision)
  auroc_own / auroc_swap       fault-vs-healthy AUROC of PH = 1 - p(healthy), computed inside every target domain, then averaged
  far_own / far_swap           share of healthy windows with PH > 0.5
  miss_own / miss_swap         share of fault windows classified healthy
  faultacc_own / faultacc_swap accuracy over the fault windows only
The recording is the unit of the uncertainty: mean and min-max over target domains are printed next to the mean over seeds.

usage: python scripts/r1_eval_swap.py evset/r1v1_pump_lodo baselines/r1v1_cnn_ref_pump_lodo ...
"""
import glob
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(__file__), "..", "outputs")


def one(prefix):
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, prefix + "_s[0-9]"))):
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            a = json.load(open(p))
            if "probs" not in a:
                continue
            y = np.array(a["ys"]); dom = np.array(a["domains"]); P = {"own": np.array(a["probs"])}
            if "probs_swap" in a:
                P["swap"] = np.array(a["probs_swap"])
            r = dict(seed=d[-1], task=a["task"])
            for k, pr in P.items():
                ph = 1 - pr[:, 0]; h = y == 0
                r["acc_" + k] = float((pr.argmax(1) == y).mean())
                r["hrec_" + k] = float((pr[h].argmax(1) == 0).mean())
                r["far_" + k] = float((ph[h] > 0.5).mean())
                r["miss_" + k] = float((pr[~h].argmax(1) == 0).mean())
                r["faultacc_" + k] = float((pr[~h].argmax(1) == y[~h]).mean())   # accuracy over the fault windows only
                au = [roc_auc_score(~h[dom == dd], ph[dom == dd]) for dd in np.unique(dom) if h[dom == dd].any() and (~h[dom == dd]).any()]
                r["auroc_" + k] = float(np.mean(au)); r["aurocmin_" + k] = float(np.min(au))
            rows.append(r)
    return rows


def main():
    for prefix in sys.argv[1:]:
        rows = one(prefix)
        if not rows:
            print(f"{prefix}: no runs with probabilities"); continue
        seeds = sorted(set(r["seed"] for r in rows)); keys = [k for k in rows[0] if k not in ("seed", "task")]
        print(f"\n{prefix}  seeds {','.join(seeds)}  tasks {len(set(r['task'] for r in rows))}")
        for k in keys:
            per_seed = [np.mean([r[k] for r in rows if r["seed"] == s]) for s in seeds]
            allv = [r[k] for r in rows]
            print(f"  {k:14s} {np.mean(per_seed):.3f} +- {np.std(per_seed):.3f}   task range [{np.min(allv):.3f}, {np.max(allv):.3f}]")


if __name__ == "__main__":
    main()
