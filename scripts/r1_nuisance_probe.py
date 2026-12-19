"""Revision round 1, A5: how far do recording-level nuisance cues alone go under the Reference-Only protocols?

No order spectrum is used. Per window the features are
  occ   : fractions of patches with 0, 1-10, 10-100, 100-1e4, >1e4 events (5 numbers)
  rate  : log of the total event count, global polarity balance (2 numbers)
  fr    : tracked shaft frequency relative to the nominal value (1 number)
  map   : binary occupancy map (patch has >= 1 event), 1200 numbers  -> "where are events", no spectral content
Every feature is referenced like the paper's inputs: the mean over the healthy reference windows of the window's own
domain is subtracted. A logistic regression is trained on the source windows and tested on the target evaluation windows.

usage: python scripts/r1_nuisance_probe.py rotor|pump
"""
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evset.eval.protocol import load_rotor_l2_meta, task_masks, train_mask, CLASSES  # noqa: E402
from evset.data.registry import PUMP_CLASSES  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def main():
    sub = sys.argv[1]
    classes = PUMP_CLASSES if sub == "pump" else CLASSES
    L = 5000 if sub == "pump" else 10000
    files = load_rotor_l2_meta(os.path.join(ROOT, "cache", f"{sub}_l2_w1c"))
    F, y, view, rpm, dom, isref, isev = {k: [] for k in ("occ", "rate", "fr", "map")}, [], [], [], [], [], []
    for f in files:
        z = np.load(f.path, allow_pickle=True); a = z["attrs"].astype(np.float32)
        n = np.clip((np.exp(a[..., 0]) - 1e-4) * L, 0, None)  # events per patch and window
        edges = [0.5, 10, 100, 1e4]
        F["occ"].append(np.stack([(n < 0.5).mean(1), ((n >= 0.5) & (n < 10)).mean(1), ((n >= 10) & (n < 100)).mean(1),
                                  ((n >= 100) & (n < 1e4)).mean(1), (n >= 1e4).mean(1)], 1))
        bal = (a[..., 1] * n).sum(1) / np.maximum(n.sum(1), 1)
        F["rate"].append(np.stack([np.log(n.sum(1) + 1), bal], 1))
        nominal = f.rpm / 60.0
        F["fr"].append((z["f_r"] / nominal - 1)[:, None])
        F["map"].append((n >= 0.5).astype(np.float32))
        k = len(f.t_start); y += [classes.index(f.label)] * k; view += [f.view] * k; rpm += [f.rpm] * k; dom += [f.domain] * k
        isref.append(f.ref_mask()); isev.append(f.eval_mask())
    y = np.array(y); view = np.array(view); rpm = np.array(rpm); dom = np.array(dom)
    isref = np.concatenate(isref); isev = np.concatenate(isev)
    for k in F:
        X = np.concatenate(F[k]).astype(np.float64)
        for d in np.unique(dom):
            X[dom == d] -= X[(dom == d) & isref & (y == 0)].mean(0)
        F[k] = X
    F["occ+rate"] = np.concatenate([F["occ"], F["rate"]], 1)
    F["occ+rate+fr"] = np.concatenate([F["occ"], F["rate"], F["fr"]], 1)
    kinds = ["pump_lodo", "pump_cs", "pump_lovo", "pump_hoset"] if sub == "pump" else ["lovo", "cs", "lodo"]
    print(f"{sub}: {len(y)} windows, chance {1 / len(classes):.3f}; rows = feature set, columns = protocol (mean accuracy over tasks | healthy recall)")
    print(f"{'':14s}" + "".join(f"{k:>22s}" for k in kinds))
    for name in ["occ", "rate", "fr", "occ+rate", "occ+rate+fr", "map"]:
        X = F[name]; line = f"{name:14s}"
        for kind in kinds:
            acc, hr = [], []
            for tname, tm in task_masks(kind, view, rpm, dom):
                tr = np.where(train_mask(tm, isev))[0]; te = np.where(tm & isev)[0]
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1 if name == "map" else 1.0, max_iter=2000))
                clf.fit(X[tr], y[tr]); p = clf.predict(X[te])
                acc.append((p == y[te]).mean()); hr.append((p[y[te] == 0] == 0).mean())
            line += f"{np.mean(acc):>14.3f} | {np.mean(hr):.3f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
