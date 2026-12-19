"""Revision round 2, groups D4 (limits of the rank-one gain model, Rotor) and F1 (harmonic signatures of the Pump classes), CPU.

D4  M(p, k) = recording-mean log amplitude of the signed channel at shaft order k = 1..16 (log amplitude = (log SNR + log rate) / 2
    up to a constant). Two-way additive fit M = g(p) + h(k): explained variance on
      A  the 200 strongest patches of the recording (the set used in the manuscript),
      B  the patches ranked 201-400,   C  all active patches (>= 100 events per window),
      F  the 200 patches with the largest fault response (mean log ratio to the healthy reference at orders 1-16; fault recordings).
    Gain-field agreement: correlation over patches of g between the healthy and the fault recording of the same domain,
    on A (strongest patches of the healthy recording) and on F; share of F that is dark (< 20 events per window) in the healthy recording.
F1  Pump, per recording against the healthy reference of its own domain, on the patches with >= 100 reference events per window:
      r1 .. r8  mean log ratio (unsigned channel) at shaft orders 1..8;  d21 = r2 - r1
      floor     median log ratio over the non-harmonic order bins (whitened noise floor)
      rate      mean log event-rate ratio;   df  tracked shaft frequency relative to the healthy recording of the domain (per cent)
    Per class over the 18 domains: median and the number of domains with a positive value.

usage: python scripts/r2_df_physics.py     -> outputs/r2_df_physics.txt
"""
import os, sys
import numpy as np
os.environ["EVSET_PROTOCOL"] = "v1"
ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
from evset.data.rotor_dataset import RotorTokens  # noqa: E402
from evset.eval.protocol import CLASSES  # noqa: E402
from evset.data.registry import PUMP_CLASSES  # noqa: E402
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s)


def ev_additive(M):
    R = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
    return 1 - (R ** 2).sum() / ((M - M.mean()) ** 2).sum(), M.mean(1)


# ------------------------------------------------------------------ D4
ds = RotorTokens(os.path.join(ROOT, "cache", "rotor_l2_w1"), 1.0, max_order_bins=256, bins_per_s=10000, classes=CLASSES)
hk = [4 * k - 1 for k in range(1, 17)]; recs = {}
for fi, f in enumerate(ds.files):
    i = np.where((ds.file_idx == fi) & ds.is_eval)[0]
    s = ds.tokens[i][:, :, hk, 0].astype(np.float32).mean(0); lm = ds.attrs[i][..., 0].mean(0)
    recs[(f.domain, f.label)] = dict(M=(s + lm[:, None]) / 2, nev=ds.nev[i].mean(0), ratio=(ds.tokens[i][:, :, hk].astype(np.float32).mean(0) - ds.ref_field[f.domain][:, hk]).mean((1, 2)))
say("=== D4 (Rotor): explained variance of the additive model log amplitude(p, k) = g(p) + h(k), orders 1-16 ===")
rows = {k: [] for k in "ABCFG"}; cg = {"A": [], "F": [], "C": [], "G": []}; dark = []
for (d, lab), r in recs.items():
    order = np.argsort(-r["M"].mean(1)); act = np.where(r["nev"] >= 100)[0]
    rows["A"].append(ev_additive(r["M"][order[:200]])[0]); rows["B"].append(ev_additive(r["M"][order[200:400]])[0]); rows["C"].append(ev_additive(r["M"][act])[0])
    if lab != "Healthy":
        h = recs[(d, "Healthy")]; F = np.argsort(-r["ratio"])[:200]; A = np.argsort(-h["M"].mean(1))[:200]
        rows["F"].append(ev_additive(r["M"][F])[0]); dark.append(float((h["nev"][F] < 20).mean()))
        both = np.where((h["nev"] >= 100) & (r["nev"] >= 100))[0]; G = both[np.argsort(-r["ratio"][both])[:200]]
        rows["G"].append(ev_additive(r["M"][G])[0]); cg["C"].append(np.corrcoef(h["M"][both].mean(1), r["M"][both].mean(1))[0, 1])
        cg["G"].append(np.corrcoef(h["M"][G].mean(1), r["M"][G].mean(1))[0, 1])
        cg["A"].append(np.corrcoef(h["M"][A].mean(1), r["M"][A].mean(1))[0, 1]); cg["F"].append(np.corrcoef(h["M"][F].mean(1), r["M"][F].mean(1))[0, 1])
q = lambda v: f"median {np.median(v):.2f}, range {np.min(v):.2f} to {np.max(v):.2f} (n = {len(v)})"
say(f"A  200 strongest patches            : {q(rows['A'])}")
say(f"B  patches ranked 201-400           : {q(rows['B'])}")
say(f"C  all active patches (>= 100 ev)   : {q(rows['C'])}")
say(f"F  200 fault-response patches       : {q(rows['F'])}")
say(f"G  200 fault-response patches among those active in both recordings: {q(rows['G'])}")
say(f"gain correlation healthy vs fault recording, all patches active in both      : {q(cg['C'])}")
say(f"gain correlation healthy vs fault recording, on G                            : {q(cg['G'])}")
say(f"gain correlation healthy vs fault recording of the same domain, on A: {q(cg['A'])}")
say(f"gain correlation healthy vs fault recording of the same domain, on F: {q(cg['F'])}")
say(f"share of the fault-response patches that are dark (< 20 events / window) in the healthy recording: {q(dark)}")
del ds

# ------------------------------------------------------------------ F1
ds = RotorTokens(os.path.join(ROOT, "cache", "pump_l2_w1"), 1.0, max_order_bins=256, bins_per_s=5000, classes=PUMP_CLASSES)
frac = np.round(np.asarray(ds.orders) % 1.0, 3); nh = np.isin(frac, (0.5, 0.75)) & (ds.orders >= 2.4); ok = [4 * k - 1 for k in range(1, 9)]
feat = {}; frh = {}
for fi, f in enumerate(ds.files):
    if f.label == "Healthy":
        frh[f.domain] = float(ds.f_r[ds.file_idx == fi].mean())
for fi, f in enumerate(ds.files):
    i = np.where((ds.file_idx == fi) & ds.is_eval)[0]; d = f.domain; rf = ds.ref_field[d]; ra = ds.ref_attr[d][:, 0]
    act = ds.nev[ds.ref_idx[d]].mean(0) >= 100
    t = np.zeros((int(act.sum()), ds.tokens.shape[2]), np.float32)
    for b in range(0, len(i), 16):
        t += ds.tokens[i[b:b + 16]][:, act][..., 1].astype(np.float32).sum(0)
    r = t / len(i) - rf[act][:, :, 1]
    v = {f"r{k}": float(r[:, ok[k - 1]].mean()) for k in range(1, 9)}
    v.update(d21=v["r2"] - v["r1"], floor=float(np.median(r[:, nh], 1).mean()), rate=float((ds.attrs[i][:, act, 0].mean(0) - ra[act]).mean()),
             df=100 * (float(ds.f_r[i].mean()) / frh[d] - 1))
    feat.setdefault(f.label, []).append(v)
keys = ["r1", "r2", "d21", "r3", "r4", "r5", "r6", "r7", "r8", "floor", "rate", "df"]
say("\n=== F1 (Pump): harmonic signature per class against the healthy reference of the same domain; median over the 18 domains (domains with a positive value) ===")
say(f"{'class':13s} " + " ".join(f"{k:>11s}" for k in keys))
for lab in PUMP_CLASSES:
    vs = feat[lab]
    say(f"{lab:13s} " + " ".join(f"{np.median([v[k] for v in vs]):+6.2f} ({sum(v[k] > 0 for v in vs):2d})" for k in keys))
say("(Healthy row: evaluation windows of the healthy recording against its own reference segment, i.e. the within-recording control.)")
open(os.path.join(ROOT, "outputs", "r2_df_physics.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
