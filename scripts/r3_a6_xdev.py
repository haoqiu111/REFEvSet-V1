"""Revision A6: cross-device detection re-check (Rotor <-> Pump, shared classes Healthy / Inner / Outer / Ball).

Train on ALL windows of the source device, test on the evaluation windows of the target device, every target domain using
(a) its own healthy reference and (b) the healthy reference of the sibling recording session (Pump: other setting;
Rotor: other speed). Methods: REF-EvSet (as scripts/cross_device.py), CNN + ref., SNN + ref. (as scripts/train_sota.py).
Stored per direction: probabilities with the own and the swapped reference, labels, domains, and the scores
PH = 1 - p(healthy) of the healthy evaluation windows of the SOURCE device (for a threshold fixed on the source device).

usage: EVSET_PROTOCOL=v1 python scripts/r3_a6_xdev.py --method ev|cnn|snn --seed 0   -> outputs/r3_xdev/<method>_s<seed>.json
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from evset.eval.protocol import CLASSES, sibling_domain  # noqa: E402
from evset.data.registry import PUMP_CLASSES  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
SHARED = ["Healthy", "Inner", "Outer", "Ball"]
DEV = "cuda"


def shared_labels(y, classes):
    return np.array([SHARED.index(classes[c]) if classes[c] in SHARED else -1 for c in y])


def run_ev(seed, ep=0):
    from evset.data.rotor_dataset import RotorTokens
    from train_evset import GpuBank
    from cross_device import train, evaluate
    a = SimpleNamespace(seed=seed, epochs=ep or 30, token_keep=0.5, order_jitter=1, level_shift=1.0, contrast_scale=1.0)
    out = {}
    for sn, tn in (("rotor", "pump"), ("pump", "rotor")):
        mk = lambda n: RotorTokens(os.path.join(ROOT, "cache", f"{n}_l2_w1"), 1.0, max_order_bins=256, bins_per_s=10000 if n == "rotor" else 5000,
                                   classes=CLASSES if n == "rotor" else PUMP_CLASSES)
        src, tgt = mk(sn), mk(tn)
        src.y = shared_labels(src.y, CLASSES if sn == "rotor" else PUMP_CLASSES); y_t = shared_labels(tgt.y, CLASSES if tn == "rotor" else PUMP_CLASSES)
        bank_s = GpuBank(src, DEV); bank_t = GpuBank(tgt, DEV)
        model = train(bank_s, np.where(src.y >= 0)[0], a, DEV, 4)
        te = np.where(tgt.is_eval & (y_t >= 0))[0]; own = evaluate(model, bank_t, te, DEV)
        bank_t.set_ref_swap("setting" if tn == "pump" else "speed"); swap = evaluate(model, bank_t, te, DEV); bank_t.set_ref_swap(None)
        sh = np.where(src.is_eval & (src.y == 0))[0]; ph_src = 1 - evaluate(model, bank_s, sh, DEV)[:, 0]
        out[f"{sn}->{tn}"] = dict(probs=own.tolist(), probs_swap=swap.tolist(), ys=y_t[te].tolist(), domains=tgt.domain[te].tolist(), ph_src_healthy=ph_src.tolist())
        report(f"{sn}->{tn}", out[f"{sn}->{tn}"])
        del bank_s, bank_t, model; torch.cuda.empty_cache()
    return out


def run_dense(method, seed, ep=0):
    import train_sota as TS
    rep = "frames" if method == "cnn" else "voxel"
    a = SimpleNamespace(epochs=ep or 20, bs=32, lr=1e-3 if method == "cnn" else 3e-4, mixup=0.0)
    data = {}
    for n, classes in (("rotor", CLASSES), ("pump", PUMP_CLASSES)):
        X, M = TS.load_all(rep, f"{n}_l2_w1", f"{n}_frames_w1", classes); X, dom = TS.ref_subtract(X, M)
        data[n] = (X, M, dom, dict(TS.REF_MEAN), shared_labels(M["y"], classes))
    out = {}
    for sn, tn in (("rotor", "pump"), ("pump", "rotor")):
        Xs, Ms, _, _, ys = data[sn]; Xt, Mt, domt, refm, yt = data[tn]
        torch.manual_seed(seed); np.random.seed(seed)
        Xg = torch.from_numpy(Xs).to(DEV); yg = torch.from_numpy(np.maximum(ys, 0)).to(DEV); tr = np.where(ys >= 0)[0]
        mu = Xg[torch.as_tensor(tr, device=DEV)].float().mean().item(); sd = Xg[torch.as_tensor(tr, device=DEV)].float().std().item() + 1e-6
        model = (TS.CNN(Xs.shape[1], 4) if method == "cnn" else TS.SpikingCNN(n_classes=4, readout="mem", thr=0.5)).to(DEV)
        TS.train_supervised(model, Xg, yg, tr, mu, sd, a)
        sh = np.where(Ms["is_eval"] & (ys == 0))[0]; ph_src = 1 - TS.predict_proba(model, Xg, sh, mu, sd)[:, 0]
        del Xg; torch.cuda.empty_cache()
        Xg = torch.from_numpy(Xt).to(DEV); te = np.where(Mt["is_eval"] & (yt >= 0))[0]
        dl = sorted(refm); mode = "setting" if tn == "pump" else "speed"
        delta = np.stack([refm[d] - refm.get(sibling_domain(d, mode), refm[d]) for d in dl]).astype(np.float16)
        shift = (torch.from_numpy(delta).to(DEV), torch.tensor([dl.index(d) for d in domt], device=DEV))
        own = TS.predict_proba(model, Xg, te, mu, sd); swap = TS.predict_proba(model, Xg, te, mu, sd, shift=shift)
        out[f"{sn}->{tn}"] = dict(probs=np.asarray(own).tolist(), probs_swap=np.asarray(swap).tolist(), ys=yt[te].tolist(), domains=np.asarray(domt)[te].tolist(),
                                  ph_src_healthy=np.asarray(ph_src).tolist())
        report(f"{sn}->{tn}", out[f"{sn}->{tn}"])
        del Xg, model; torch.cuda.empty_cache()
    return out


def report(name, r):
    from sklearn.metrics import roc_auc_score
    y = np.array(r["ys"]); dom = np.array(r["domains"]); h = y == 0; s = []
    for key in ("probs", "probs_swap"):
        q = np.array(r[key]); ph = 1 - q[:, 0]
        au = [roc_auc_score(~h[dom == d], ph[dom == d]) for d in np.unique(dom) if h[dom == d].any() and (~h[dom == d]).any()]
        s.append(f"acc {(q.argmax(1) == y).mean():.3f} hrec {(q[h].argmax(1) == 0).mean():.3f} AUROC/domain {np.mean(au):.3f} (min {np.min(au):.3f})")
    print(f"[{name}] own ref: {s[0]} | swapped ref: {s[1]}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--method", default="ev"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default=None); ap.add_argument("--epochs", type=int, default=0)
    args = ap.parse_args()
    out = run_ev(args.seed, args.epochs) if args.method == "ev" else run_dense(args.method, args.seed, args.epochs)
    d = os.path.join(ROOT, "outputs", "r3_xdev", args.tag or f"{args.method}_s{args.seed}"); os.makedirs(d, exist_ok=True)
    json.dump(out, open(os.path.join(d, "xdev.json"), "w"))
    print(f"== {args.method} s{args.seed} done", flush=True)
