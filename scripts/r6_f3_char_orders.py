"""F3 (second audit, 2026-12-15): test for bearing characteristic orders in the event streams. CPU, from the level-1 caches.

The dataset paper gives the bearing models (Rotor: ER-8K, Pump: ER-16K), so the kinematic characteristic orders can be
computed and searched for. The 1-s tokens resolve 0.06-0.125 orders, which is too coarse to separate e.g. 3.05 from the
shaft harmonic 3.00; here the longest gap-free segment of every recording (up to SEG_S seconds) is transformed at once.

For every recording and channel (signed / unsigned patch counts):
  SNR_p(f) = |X_p(f)|^2 / (N_p * sum w^2)   (Hann window, N_p events of the patch in the segment; unit mean under shot noise)
  M(o)     = mean over the active patches (>= MIN_RATE events/s) of SNR_p at order o = f / f_r
  f_r      = shaft frequency refined on the segment (maximum of the harmonic sum of the patch-mean spectrum, orders 1-6,
             within +-1 % of the median shaft frequency of the main pipeline; on Pump the shaft runs 2-9 % below the drive frequency)
Band of a candidate order c (and its harmonics 2c, 3c): |o - c| <= SLIP * c, without the bins within EXCL orders of an
integer shaft order and within 0.6 Hz of a multiple of 50 Hz (mains / lighting). Statistic: B = max of M in the band.
Null: the same maximum in N_CTRL control bands of the same width at random non-integer, non-candidate orders of the same
recording -> empirical p = share of control bands with a maximum >= B.

Blind search (does not need the geometry): the largest peaks of M at non-integer orders of every recording; an order is
reported for a class when it is among the peaks of at least 5 of the 6 Rotor domains (within 0.012 orders) and of at
most one healthy recording.

usage: python scripts/r6_f3_char_orders.py rotor|pump -> outputs/r6_f3_<subset>.txt / .json
"""
import glob, json, os, re, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), ".."); OUT = []
def say(s=""):
    print(s, flush=True); OUT.append(s)

sub = sys.argv[1]; pump = sub == "pump"
SEG_S, MIN_RATE, SLIP, EXCL, N_CTRL, OMAX = 8.0, 30.0, 0.02, 0.04, 400, 11.0
# kinematic orders: n balls, d ball diameter, D pitch diameter (inch), contact angle 0
def orders(n, d, D):
    r = d / D
    return dict(FTF=0.5 * (1 - r), BSF=D / (2 * d) * (1 - r * r), BPFO=n / 2 * (1 - r), BPFI=n / 2 * (1 + r))
GEO = {"pump": ("ER-16K: 9 balls, d = 0.3125 in, D = 1.516 in", orders(9, 0.3125, 1.516)),
       "rotor": ("ER-8K assumed to share the insert of ER-10K / ER-12K: 8 balls, d = 0.3125 in, D = 1.319 in (NOT given in the dataset paper)", orders(8, 0.3125, 1.319))}
desc, CH = GEO[sub]; CH["2BSF"] = 2 * CH["BSF"]
CAND = [(f"{k}" if h == 1 else f"{h}x{k}", h * v) for k, v in CH.items() for h in (1, 2, 3) if h * v < OMAX - 0.5 and not (k == "2BSF" and h > 1)]
rng = np.random.default_rng(0)
SUB = (0.38, 0.50); LOWGRID = np.arange(0.20, 1.2001, 0.01)   # sub-synchronous band found by the blind search on Pump; low-order spectrum kept for the class means


def parse(name):
    if pump:
        m = re.match(r"(?i)(\d+)HZ_([A-Za-z]+)_(\d+)_(-?\d+)", name); return dict(cls=m.group(2), dom=f"{m.group(1)}Hz d{m.group(3)} a{m.group(4)}", fnom=float(m.group(1)))
    a, c, r = name.split("_"); return dict(cls=c, dom=f"{a}@{r}", fnom=float(r) / 60)


def segment(valid, n_per_s):
    """longest run of valid seconds -> (start bin, number of bins), at most SEG_S seconds"""
    best, cur, st = (0, 0), 0, 0
    for i, v in enumerate(list(valid) + [False]):
        if v:
            if cur == 0: st = i
            cur += 1
        else:
            if cur > best[1]: best = (st, cur)
            cur = 0
    n = int(min(best[1], SEG_S)); return best[0] * n_per_s, n * n_per_s, n


res = []; peaks = {}
files = sorted(glob.glob(os.path.join(ROOT, "cache", f"{sub}_l1", "*.npz")))
say(f"=== F3 ({sub}): bearing characteristic orders; {desc} ===")
say("kinematic orders: " + ", ".join(f"{k} {v:.3f}" for k, v in CH.items()))
say(f"segment <= {SEG_S:.0f} s, active patches >= {MIN_RATE:.0f} events/s, band = +-{100 * SLIP:.0f} %, excluded +-{EXCL} orders around integers and +-0.6 Hz around multiples of 50 Hz, {N_CTRL} control bands")
for fp in files:
    name = os.path.basename(fp)[:-4]; info = parse(name); z = np.load(fp, allow_pickle=True); meta = z["meta"].item(); bin_us = meta["bin_us"]; nps = int(round(1e6 / bin_us))
    b0, nb, secs = segment(z["valid_s"], nps)
    c = z["counts"][:, :, b0:b0 + nb]; nb = c.shape[2]; secs = nb / nps; w = np.hanning(nb).astype(np.float32); sw2 = float((w ** 2).sum()); fs = nps; df = fs / nb
    kmax = int(OMAX * info["fnom"] * 1.1 / df) + 2; freqs = np.arange(kmax) * df
    chans = {}
    N = c.sum((0, 2), dtype=np.float64); act = np.where(N / secs >= MIN_RATE)[0]
    for lab, sgn in (("unsigned", 1), ("signed", -1)):
        P = np.zeros((len(act), kmax), np.float32)
        for b in range(0, len(act), 100):
            i = act[b:b + 100]; x = c[1, i].astype(np.float32) + sgn * c[0, i].astype(np.float32)
            P[b:b + 100] = (np.abs(np.fft.rfft(x * w, axis=1)[:, :kmax]) ** 2 * nb / (N[i, None] * sw2)).astype(np.float32)
        chans[lab] = P
    # shaft frequency: harmonic sum of the patch-mean spectrum (both channels), orders 1-6, +-3 % around nominal
    l2 = os.path.join(ROOT, "cache", f"{sub}_l2_w1c", name + ".npz")   # seed: shaft frequency of the main pipeline (Pump: slip of 2-9 % against the drive frequency)
    f_seed = float(np.median(np.load(l2, allow_pickle=True)["f_r"])) if os.path.exists(l2) else info["fnom"]
    Mall = chans["unsigned"].mean(0) + chans["signed"].mean(0); grid = f_seed * np.linspace(0.99, 1.01, 4001)
    hs = sum(np.interp(k * grid, freqs, Mall) for k in range(1, 7)); f_r = float(grid[hs.argmax()]); o = freqs / f_r
    ok = (np.abs(o - np.round(o)) > EXCL) & (np.abs(freqs - 50 * np.round(freqs / 50)) > 0.6) & (o > 0.25) & (o < OMAX)
    cand_mask = np.zeros_like(ok)
    for _, v in CAND:
        cand_mask |= np.abs(o - v) <= SLIP * v + 0.01
    row = dict(name=name, f_r=f_r, f_seed=f_seed, secs=float(secs), active=int(len(act)), **info)
    for lab, P in chans.items():
        M = P.mean(0); row[f"floor_{lab}"] = float(np.median(M[ok]))
        row[f"low_{lab}"] = [round(float(x), 3) for x in np.interp(LOWGRID, o, np.where(ok, M, np.nan))]
        for cn, v in CAND + [("SUB", None)]:
            band = ok & ((o >= SUB[0]) & (o <= SUB[1]) if v is None else np.abs(o - v) <= SLIP * v)
            if band.sum() < 3:
                row[f"{lab}|{cn}"] = None; continue
            B = float(M[band].max()); wdt = int(band.sum()); ctrl = []
            free = np.where(ok & ~cand_mask)[0]
            for _ in range(N_CTRL):
                s0 = rng.integers(0, len(free) - wdt); ctrl.append(M[free[s0:s0 + wdt]].max())
            ctrl = np.array(ctrl); row[f"{lab}|{cn}"] = dict(B=B, o=float(o[band][M[band].argmax()]), p=float((ctrl >= B).mean()), ctrl_med=float(np.median(ctrl)), ctrl_p95=float(np.percentile(ctrl, 95)))
        # blind search: local maxima at admissible non-integer orders
        Mo = np.where(ok, M, 0); loc = np.where((Mo[1:-1] > Mo[:-2]) & (Mo[1:-1] >= Mo[2:]))[0] + 1; top = loc[np.argsort(-Mo[loc])[:25]]
        peaks[(name, lab)] = [(float(o[i]), float(M[i])) for i in top]
    res.append(row)
    say(f"{name:26s} f_r {f_r:7.3f} Hz, {secs:.1f} s, {len(act)} active patches, floor unsigned {row['floor_unsigned']:.2f} signed {row['floor_signed']:.2f}")

classes = sorted({r["cls"] for r in res}, key=lambda s: (s not in ("Healthy", "H"), s))
for lab in ("unsigned", "signed"):
    say(f"\n--- {lab} channel: recordings with p < 0.05 at the candidate band / recordings; median ratio B / median control maximum")
    say(f"{'candidate':<10}{'order':>7} | " + " | ".join(f"{c:^16s}" for c in classes))
    for cn, v in CAND:
        cells = []
        for c in classes:
            rr = [r[f"{lab}|{cn}"] for r in res if r["cls"] == c and r.get(f"{lab}|{cn}")]
            cells.append(f"{sum(x['p'] < 0.05 for x in rr):>3d}/{len(rr):<3d} x{np.median([x['B'] / x['ctrl_med'] for x in rr]):5.2f}" if rr else "      n/a       ")
        say(f"{cn:<10}{v:>7.3f} | " + " | ".join(f"{x:^16s}" for x in cells))
    cells = []
    for c in classes:
        rr = [r[f"{lab}|SUB"] for r in res if r["cls"] == c and r.get(f"{lab}|SUB")]
        cells.append(f"{sum(x['p'] < 0.05 for x in rr):>3d}/{len(rr):<3d} x{np.median([x['B'] / x['ctrl_med'] for x in rr]):5.2f}")
    say(f"{'sub-sync':<10}{'.38-.50':>7} | " + " | ".join(f"{x:^16s}" for x in cells) + "   (band chosen after the blind search on Pump; descriptive)")
    tot = [(r["cls"], x["p"]) for r in res for k, x in r.items() if k.startswith(lab + "|") and not k.endswith("|SUB") and isinstance(x, dict)]
    say("share of all (recording, candidate) pairs with p < 0.05 per class (0.05 expected without any line): " + ", ".join(f"{c} {np.mean([p < 0.05 for cc, p in tot if cc == c]):.3f}" for c in classes))

say("\n--- blind search: non-integer orders among the 25 largest peaks of M in most recordings of a class and in at most one healthy recording")
hl = classes[0]
for lab in ("unsigned", "signed"):
    for c in classes[1:]:
        recs = [r["name"] for r in res if r["cls"] == c]; hrec = [r["name"] for r in res if r["cls"] == hl]; found = []
        allp = sorted(o_ for n in recs for o_, _ in peaks[(n, lab)])
        for o0 in allp:
            n_c = sum(any(abs(o_ - o0) <= 0.012 for o_, _ in peaks[(n, lab)]) for n in recs); n_h = sum(any(abs(o_ - o0) <= 0.012 for o_, _ in peaks[(n, lab)]) for n in hrec)
            if n_c >= max(5, int(np.ceil(0.8 * len(recs)))) and n_h <= 1 and not any(abs(o0 - f[0]) <= 0.02 for f in found):
                amp = np.median([m for n in recs for o_, m in peaks[(n, lab)] if abs(o_ - o0) <= 0.012]); found.append((o0, n_c, n_h, amp))
        say(f"{lab:9s} {c:14s}: " + ("none" if not found else "; ".join(f"order {o0:.3f} ({n_c}/{len(recs)} recordings, healthy {n_h}/{len(hrec)}, level {a:.1f})" for o0, n_c, n_h, a in found[:12])))
# sub-synchronous band as a detector of the bearing-defect classes (recording level), per speed
say("\n--- sub-synchronous band 0.38-0.50 orders, signed channel: B / median control maximum per class and nominal speed (median over recordings),")
say("    and AUROC of this ratio for bearing-defect recordings against all other recordings")
bear = {"Ball", "Inner", "Outer", "b", "I", "O"}
def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg); return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))
for lab in ("signed", "unsigned"):
    for sp in sorted({round(r["fnom"], 1) for r in res}) + ["all"]:
        rr = [r for r in res if (sp == "all" or round(r["fnom"], 1) == sp) and r.get(f"{lab}|SUB")]
        val = lambda r: r[f"{lab}|SUB"]["B"] / r[f"{lab}|SUB"]["ctrl_med"]
        line = " ".join(f"{c} {np.median([val(r) for r in rr if r['cls'] == c]):6.2f}" for c in classes if any(r["cls"] == c for r in rr))
        pos = [val(r) for r in rr if r["cls"] in bear]; neg = [val(r) for r in rr if r["cls"] not in bear]
        say(f"{lab:9s} {str(sp):>6s} Hz: {line} | AUROC {auroc(pos, neg):.3f} (n {len(pos)} / {len(neg)})")
    for c in classes:
        rr = [r[f"low_{lab}"] for r in res if r["cls"] == c]
        mm = np.nanmedian(np.array(rr, float), 0); top = np.argsort(-np.nan_to_num(mm))[:4]
        say(f"   class-median low-order spectrum, {lab}, {c:8s}: largest at orders " + ", ".join(f"{LOWGRID[i]:.2f} ({mm[i]:.1f})" for i in sorted(top)))
open(os.path.join(ROOT, "outputs", f"r6_f3_{sub}.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
json.dump(res, open(os.path.join(ROOT, "outputs", f"r6_f3_{sub}.json"), "w"), indent=1)
