"""Revision round 5, CPU: linear rows of Tables 3 and 4 with 1-s windows under either protocol (EVSET_PROTOCOL), the linear
oracle as coded for the submission (z-score over all windows of the target domain) and class-balanced as the manuscript
states (domain mean and variance are averages of the per-class means and variances), and FM-LR with 1-s windows (Rotor).
usage: EVSET_PROTOCOL=v1|v2 python scripts/r5_linear.py --subset rotor|pump   -> outputs/r5_linear_<subset>_<protocol>.json"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--subset", default="rotor"); ap.add_argument("--kinds", default=""); ap.add_argument("--suffix", default=""); args = ap.parse_args()
PR = os.environ.get("EVSET_PROTOCOL", "v2"); L2N = f"{args.subset}_l2_w1" + ("c" if PR == "v2" else "")
os.environ.update(SUBSET=args.subset, L2_NAME=L2N, L2_WIN="1.0")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.linear_model import LogisticRegression  # noqa: E402
from evset.eval.protocol import load_rotor_l2_meta, task_masks, train_mask, CLASSES  # noqa: E402
from evset.data.registry import PUMP_CLASSES  # noqa: E402
import linear_v2 as L  # noqa: E402

classes = PUMP_CLASSES if args.subset == "pump" else CLASSES
if os.path.exists(L.FEAT):
    z = np.load(L.FEAT, allow_pickle=True); feats = {k: z[k] for k in ("snr_refratio", "snr_all")}
else:
    f_, _ = L.build(); feats = {k: f_[k] for k in ("snr_refratio", "snr_all")}
files = load_rotor_l2_meta(L.L2); label, view, rpm, dom, is_ref, is_eval = [], [], [], [], [], []
fm = []
for f in files:   # masks of the current protocol (the cached feature file stores the masks of the day it was built)
    rm, em = f.ref_mask(), f.eval_mask(); n = len(rm)
    label += [f.label] * n; view += [f.view] * n; rpm += [f.rpm] * n; dom += [f.domain] * n; is_ref += list(rm); is_eval += list(em)
    if args.subset == "rotor":   # FM-LR features as scripts/linear_freqmap.py, from the 1-s cache
        s, _ = L.log_snr(np.load(f.path)); out = []
        for ch in range(2):
            a = s[..., ch]; d = a.argmax(2); amp = a.max(2); ob = np.minimum(d // 8, 63); H = np.zeros((n, 64)); Hw = np.zeros((n, 64))
            for i in range(n):
                H[i] = np.bincount(ob[i], minlength=64) / a.shape[1]; Hw[i] = np.bincount(ob[i], weights=np.maximum(amp[i], 0), minlength=64) / a.shape[1]
            out += [H, Hw, (amp > 3).mean(1, keepdims=True)]
        fm.append(np.concatenate(out, 1).astype(np.float32))
label, view, rpm, dom, is_ref, is_eval = map(np.array, (label, view, rpm, dom, is_ref, is_eval)); is_ref = is_ref.astype(bool); is_eval = is_eval.astype(bool)
y = np.array([classes.index(l) for l in label])
if fm:
    feats["freqmap"] = np.concatenate(fm)
print(f"protocol {PR}, cache {L2N}, windows {len(y)}, reference {is_ref.sum()}, evaluation {is_eval.sum()}", flush=True)
kinds = tuple(args.kinds.split(",")) if args.kinds else (("pump_lovo", "pump_cs", "pump_lodo") if args.subset == "pump" else ("lovo", "cs", "lodo")); res = []
for fname, X in feats.items():
    assert len(X) == len(y), (fname, len(X), len(y))
    for norm in ("healthy-ref", "oracle", "oracle-cb"):
        Xn = X.copy()
        for d in np.unique(dom):
            m = dom == d
            if norm == "healthy-ref":
                Xn[m] -= X[m & is_ref & (y == 0)].mean(0)
            elif norm == "oracle":
                Xn[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-6)
            else:
                cs = [c for c in range(len(classes)) if (m & (y == c)).any()]; mu = np.mean([X[m & (y == c)].mean(0) for c in cs], 0)
                var = np.mean([((X[m & (y == c)] - mu) ** 2).mean(0) for c in cs], 0); Xn[m] = (X[m] - mu) / (np.sqrt(var) + 1e-6)
        for kind in kinds:
            accs = []
            for tname, tmask in task_masks(kind, view, rpm, dom):
                tr = train_mask(tmask, is_eval); te = tmask & is_eval
                mu, sd = Xn[tr].mean(0), Xn[tr].std(0) + 1e-6
                clf = LogisticRegression(C=1.0, max_iter=2000).fit((Xn[tr] - mu) / sd, y[tr]); acc = float((clf.predict((Xn[te] - mu) / sd) == y[te]).mean())
                accs.append(acc); res.append(dict(feat=fname, norm=norm, task=tname, acc=acc, n_train=int(tr.sum()), n_test=int(te.sum())))
            print(f"{fname:13s}{norm:12s}{kind:10s} acc {np.mean(accs):.3f} (min {np.min(accs):.3f})", flush=True)
json.dump(dict(protocol=PR, cache=L2N, results=res), open(os.path.join(ROOT, "outputs", f"r5_linear_{args.subset}_{PR}{args.suffix}.json"), "w"), indent=1)
