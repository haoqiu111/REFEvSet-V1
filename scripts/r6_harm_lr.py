"""Second audit (2026-12-15), CPU: the row "harmonic features + logistic regression" of Table 4 under either protocol.
Features as in r2_c_simple.py: shaft orders 1-10 x {whitened token t, log ratio r to the healthy reference} x 2 channels x
{mean, max, share of patches above 2 (t) / 1 (r)} = 120 features per window.
usage: EVSET_PROTOCOL=v1|v2 python scripts/r6_harm_lr.py rotor|pump -> outputs/r6_harm_lr_<subset>_<protocol>.json"""
import json, os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from evset.data.rotor_dataset import RotorTokens  # noqa: E402
from evset.eval.protocol import task_masks, train_mask, CLASSES, PROTOCOL  # noqa: E402
from evset.data.registry import PUMP_CLASSES  # noqa: E402
sub = sys.argv[1]; pump = sub == "pump"; cache = f"{sub}_l2_w1" + ("c" if PROTOCOL == "v2" else "")
ds = RotorTokens(os.path.join(ROOT, "cache", cache), 1.0, max_order_bins=256, bins_per_s=5000 if pump else 10000, classes=PUMP_CLASSES if pump else CLASSES)
N = len(ds.y); hk = [4 * k - 1 for k in range(1, 11)]; hand = np.zeros((N, 10, 4, 3), np.float32)
for d in ds.domains:
    idx = np.where(ds.domain == d)[0]; rf = ds.ref_field[d][:, hk]
    for b in range(0, len(idx), 32):
        i = idx[b:b + 32]; th = ds.tokens[i][:, :, hk].astype(np.float32); rh = th - rf[None]
        hand[i, :, :2] = np.stack([th.mean(1), th.max(1), (th > 2).mean(1)], -1); hand[i, :, 2:] = np.stack([rh.mean(1), rh.max(1), (rh > 1).mean(1)], -1)
X = hand.reshape(N, -1); y = ds.y; res = []
for k in (["pump_lovo", "pump_cs", "pump_lodo", "pump_hoset"] if pump else ["lovo", "cs", "lodo"]):
    acc = []
    for tn, tm in task_masks(k, ds.view, ds.rpm, ds.domain):
        tr = np.where(train_mask(tm, ds.is_eval))[0]; te = np.where(tm & ds.is_eval)[0]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)).fit(X[tr], y[tr]); pr = m.predict(X[te])
        a = float((pr == y[te]).mean()); h = y[te] == 0; acc.append(a); res.append(dict(kind=k, task=tn, acc=a, healthy_recall=float((pr[h] == 0).mean()), n_train=len(tr), n_test=len(te)))
    print(f"{PROTOCOL} {cache} {k:11s} acc {np.mean(acc):.3f} (min {np.min(acc):.3f}, {len(acc)} tasks)", flush=True)
json.dump(dict(protocol=PROTOCOL, cache=cache, results=res), open(os.path.join(ROOT, "outputs", f"r6_harm_lr_{sub}_{PROTOCOL}.json"), "w"), indent=1)
