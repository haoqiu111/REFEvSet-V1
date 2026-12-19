"""Revision round 2, group E (measured data, CPU): E1 range of validity of the Exp(1) null, E3 bias of the reference
ratio when the event rate differs between window and reference, E4 self-consistency checks on the rotating rig.

E1: every recording of Rotor (24) and Pump (108), 1-s and 0.5-s tokens. SNR = |X|^2 / (rate * sum w^2) at the NON-harmonic
    order bins (fractional part 0.375 / 0.5 / 0.625, orders 2.5 ... 60.5), binned by events per (patch, window).
    Per bin: share of tokens, KS distance to Exp(1), mean and variance of the SNR (null: 1 and 1; finite-count prediction of
    the variance 1 + 1.94 / N), mean log SNR (null -0.577); correlation of the SNR between neighbouring order bins.
E3: bias(N) = mean log SNR(N) + 0.577 on the HEALTHY recordings; ratio bias for a window with k N events against a reference
    with N events = bias(k N) - bias(N).
E4: Rotor. Share of active patches whose signed channel peaks at 1x and whose unsigned channel peaks at 2x (orders 0.5-4.5);
    ratio of the 1x amplitude and of the event rate between 2000 and 1000 rpm on the same patches.

usage: python scripts/r2_e_null.py      -> outputs/r2_e_null.txt
"""
import glob, os
import numpy as np
from scipy.stats import kstest

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = []
EDGES = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 1e9]
RNG = np.random.default_rng(0)


def say(s=""):
    print(s, flush=True); OUT.append(s)


def collect(cache, bps, win_s, healthy_only=False, nwin=6):
    L = int(win_s * bps); acc = [[] for _ in EDGES[:-1]]; cnt = np.zeros(len(EDGES) - 1); ntok = 0; n0 = 0; pairs = [[], []]
    for p in sorted(glob.glob(os.path.join(ROOT, "cache", cache, "*.npz"))):
        z = np.load(p, allow_pickle=True)
        if healthy_only and z["meta"].item()["label"] != "Healthy":
            continue
        o = z["orders"]; fr = np.round(o % 1.0, 3); nh = np.isin(fr, (0.375, 0.5, 0.625)) & (o >= 2.4) & (o <= 60.7)
        i0 = np.where(np.isin(fr, (0.375,)) & (o >= 2.4) & (o <= 60.7))[0]
        sel = RNG.choice(len(z["t_start_s"]), min(nwin, len(z["t_start_s"])), replace=False)
        t = z["tokens"][sel][..., :2].astype(np.float32); lm = z["attrs"][sel][..., 0].astype(np.float32)
        snr = np.exp(2 * t - lm[..., None, None] - np.log(0.375 * L))   # (n, P, O, 2)
        nev = np.clip((np.exp(lm) - 1e-4) * L, 0, None)                  # (n, P)
        ntok += nev.size; n0 += int((nev < 0.5).sum())
        for b in range(len(EDGES) - 1):
            m = (nev >= EDGES[b]) & (nev < EDGES[b + 1]); cnt[b] += m.sum()
            if m.any():
                v = snr[m][:, nh].reshape(-1)
                acc[b].append(v if len(v) < 40000 else RNG.choice(v, 40000, replace=False))
        m = (nev >= 100) & (nev < 3000)
        if m.any():
            a = snr[m][:, i0, 1].reshape(-1); b2 = snr[m][:, i0 + 1, 1].reshape(-1); k = RNG.choice(len(a), min(len(a), 20000), replace=False)
            pairs[0].append(a[k]); pairs[1].append(b2[k])
    return acc, cnt, ntok, n0, (np.concatenate(pairs[0]), np.concatenate(pairs[1]))


BIAS = {}
say("=== E1: SNR at non-harmonic order bins against the Exp(1) null, by events per (patch, window) ===")
for cache, bps, win in (("rotor_l2_w1", 10000, 1.0), ("rotor_l2", 10000, 0.5), ("pump_l2_w1", 5000, 1.0), ("pump_l2", 5000, 0.5)):
    acc, cnt, ntok, n0, pr = collect(cache, bps, win)
    say(f"\n--- {cache} ({win} s windows): {ntok} tokens sampled, {n0 / ntok:.1%} without any event; SNR correlation between neighbouring order bins "
        f"(0.125 order apart, unsigned, 100-3000 events) = {np.corrcoef(pr[0], pr[1])[0, 1]:.3f}")
    say(f"{'events':>14s} {'share':>7s} {'KS':>6s} {'mean':>6s} {'var':>6s} {'1+1.94/N':>9s} {'mean log':>9s}")
    for b in range(len(EDGES) - 1):
        if not acc[b]:
            continue
        v = np.concatenate(acc[b]); v = v if len(v) < 300000 else RNG.choice(v, 300000, replace=False)
        nmid = np.sqrt(EDGES[b] * min(EDGES[b + 1], 3e4))
        say(f"{EDGES[b]:>6.0f}-{min(EDGES[b + 1], 99999):<7.0f} {cnt[b] / ntok:7.1%} {kstest(v, 'expon').statistic:6.3f} {v.mean():6.3f} {v.var():6.3f} "
            f"{1 + 1.94 / nmid:9.3f} {np.log(np.maximum(v, 1e-12)).mean():9.3f}")

say("\n=== E3: bias of the mean log SNR on healthy recordings, and of the reference ratio when the event rate changes ===")
for cache, bps, win in (("rotor_l2_w1", 10000, 1.0), ("pump_l2_w1", 5000, 1.0)):
    acc, cnt, ntok, n0, _ = collect(cache, bps, win, healthy_only=True, nwin=12)
    mids, bias = [], []
    for b in range(len(EDGES) - 1):
        if acc[b]:
            v = np.concatenate(acc[b]); mids.append(np.sqrt(EDGES[b] * min(EDGES[b + 1], 3e4))); bias.append(np.log(np.maximum(v, 1e-12)).mean() + 0.5772)
    mids, bias = np.array(mids), np.array(bias)
    say(f"\n--- {cache}, healthy recordings: bias(N) = mean log SNR + 0.577")
    say("  N (geometric bin centre): " + "  ".join(f"{m:.0f}: {b:+.3f}" for m, b in zip(mids, bias)))
    f = lambda n: np.interp(np.log(n), np.log(mids), bias)
    for k in (0.5, 0.7, 2.0):
        say(f"  window rate = {k} x reference rate -> ratio bias: " + "  ".join(f"N_ref {n}: {f(k * n) - f(n):+.3f}" for n in (10, 30, 100, 300, 1000, 3000)))

say("\n=== E4: Rotor, peak order of the signed / unsigned channel on active patches (>= 100 events per window) ===")
import collections
rec = {}
for p in sorted(glob.glob(os.path.join(ROOT, "cache", "rotor_l2_w1", "*.npz"))):
    z = np.load(p, allow_pickle=True); m = z["meta"].item(); o = z["orders"]; band = (o >= 0.5) & (o <= 4.5)
    t = z["tokens"][..., :2].astype(np.float32).mean(0); lm = z["attrs"][..., 0].astype(np.float32); nev = np.clip((np.exp(lm) - 1e-4) * 10000, 0, None).mean(0)
    act = nev >= 100; ob = o[band]; pk = ob[t[act][:, band].argmax(1)]   # (n_active, 2)
    i1 = int(np.argmin(np.abs(o - 1.0)))
    rec[m["name"]] = dict(label=m["label"], view=m["view"], rpm=int(round(m["speed"] * 60)), n_act=int(act.sum()), s1=float((np.abs(pk[:, 0] - 1) < 0.13).mean()),
                          u2=float((np.abs(pk[:, 1] - 2) < 0.13).mean()), u1=float((np.abs(pk[:, 1] - 1) < 0.13).mean()),
                          a1=t[:, i1, 0], nev=nev, rate=float(nev.sum()))
say(f"{'recording':22s} {'active':>6s} {'signed peak at 1x':>18s} {'unsigned at 2x':>15s} {'unsigned at 1x':>15s}")
for n, r in rec.items():
    say(f"{n:22s} {r['n_act']:6d} {r['s1']:18.2f} {r['u2']:15.2f} {r['u1']:15.2f}")
for lab in ("Healthy", "Inner", "Outer", "Ball"):
    rs = [r for r in rec.values() if r["label"] == lab]
    say(f"  {lab:8s}: signed at 1x {np.mean([r['s1'] for r in rs]):.2f}, unsigned at 2x {np.mean([r['u2'] for r in rs]):.2f}, unsigned at 1x {np.mean([r['u1'] for r in rs]):.2f}")
say("\n1x amplitude and event rate, 2000 rpm relative to 1000 rpm (patches active in both recordings; median over patches)")
say(f"{'view / class':20s} {'patches':>7s} {'amplitude ratio':>16s} {'event-rate ratio':>17s}")
amp = []
for v in ("angle1", "angle2", "angle3"):
    for lab in ("Healthy", "Inner", "Outer", "Ball"):
        a = rec.get(f"{v}_{lab}_1000"); b = rec.get(f"{v}_{lab}_2000")
        if a is None or b is None:
            continue
        m = (a["nev"] >= 100) & (b["nev"] >= 100)
        if m.sum() < 5:
            continue
        ra = float(np.exp(np.median(b["a1"][m] - a["a1"][m]))); rr = float(np.median(b["nev"][m] / a["nev"][m])); amp.append(ra)
        say(f"{v + ' ' + lab:20s} {int(m.sum()):7d} {ra:16.2f} {rr:17.2f}")
say(f"median amplitude ratio over the 12 pairs: {np.median(amp):.2f}  (displacement ~ speed^2 and amplitude ~ displacement^1.15 would give 4^1.15 = {4 ** 1.15:.1f}; "
    f"displacement independent of speed and amplitude ~ velocity would give 2.0)")
open(os.path.join(ROOT, "outputs", "r2_e_null.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
