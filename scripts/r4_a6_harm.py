"""Audit follow-up to A6: the training-free harmonic-energy score (mean |log ratio to the healthy reference| at shaft orders
1-10 over all patches, as in r2_c_simple.py) with the own-recording reference and with the reference of the sibling
session, and with a threshold taken from the OTHER device (95th percentile of its healthy evaluation windows, own reference).
Shared classes only (Healthy / Inner / Outer / Ball). usage: python scripts/r4_a6_harm.py -> outputs/r4_a6_harm.txt"""
import os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
PR = os.environ.get("EVSET_PROTOCOL", "v2")   # second audit: the first run used the default (v2 masks on the v1 cache)
from evset.data.rotor_dataset import RotorTokens  # noqa: E402
from evset.eval.protocol import CLASSES, sibling_domain  # noqa: E402
from evset.data.registry import PUMP_CLASSES  # noqa: E402
OUT = []
def say(s=""):
    print(s, flush=True); OUT.append(s)
SH = ["Healthy", "Inner", "Outer", "Ball"]; R = {}
for sub in ("rotor", "pump"):
    pump = sub == "pump"; cl = PUMP_CLASSES if pump else CLASSES
    ds = RotorTokens(os.path.join(ROOT, "cache", f"{sub}_l2_w1"), 1.0, max_order_bins=256, bins_per_s=5000 if pump else 10000, classes=cl)
    N = len(ds.y); hk = [4 * k - 1 for k in range(1, 11)]; s_own = np.zeros(N, np.float32); s_swp = np.zeros(N, np.float32)
    for d in ds.domains:
        idx = np.where(ds.domain == d)[0]; sd = sibling_domain(d, "setting" if pump else "speed"); rf = ds.ref_field[d][:, hk]; rs = ds.ref_field[sd if sd in ds.ref_field else d][:, hk]
        for b in range(0, len(idx), 32):
            i = idx[b:b + 32]; t = ds.tokens[i][:, :, hk].astype(np.float32)
            s_own[i] = np.abs(t - rf[None]).mean((1, 2, 3)); s_swp[i] = np.abs(t - rs[None]).mean((1, 2, 3))
    keep = ds.is_eval & np.isin(ds.y, [cl.index(c) for c in SH]); R[sub] = (s_own[keep], s_swp[keep], ds.y[keep] == 0, ds.domain[keep])
say(f"{'target':<8}{'reference':<10}{'AUROC mean':>11}{'worst':>7}{'FA':>7}{'det':>7}   (threshold = 95th percentile of the healthy windows of the other device, own reference)")
for tgt, src in (("pump", "rotor"), ("rotor", "pump")):
    thr = np.percentile(R[src][0][R[src][2]], 95); own, swp, h, dom = R[tgt]
    for lab, s in (("own", own), ("swapped", swp)):
        au = [roc_auc_score(~h[dom == d], s[dom == d]) for d in np.unique(dom)]
        say(f"{tgt:<8}{lab:<10}{np.mean(au):>11.3f}{np.min(au):>7.3f}{(s[h] > thr).mean():>7.3f}{(s[~h] > thr).mean():>7.3f}")
open(os.path.join(ROOT, "outputs", f"r4_a6_harm_{PR}.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
