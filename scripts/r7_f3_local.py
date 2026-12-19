"""R7 / F3 revisited (third audit, 2026-12-16): bearing characteristic orders with LOCAL control bands. CPU, level-1 caches.

r6_f3_char_orders.py compared the maximum of a candidate band with control bands drawn from all orders between 0.25 and 11.
The spectral floor is not flat (it rises towards low orders, in the unsigned channel also in healthy recordings), so that
test rejects too often at low orders and too rarely at high ones. Here the controls of a candidate at order c are all
windows with the same number of admissible bins inside c * (1 +- LOC), outside the guard of every candidate band. The size
of the test is measured with placebo bands at random non-candidate orders of the same recordings.

Same spectra as r6_f3: longest gap-free segment (<= SEG_S s), M(o) = mean over the active patches of the shot-noise
normalised periodogram, order axis from the shaft frequency refined on the segment.

Additional outputs:
  * lines at exact fractions of the shaft order (1/3, 1/2, 2/3, 3/2, 5/2): looseness / rub would give such sub-harmonics;
  * low-order spectrum of every recording on an order grid and on a frequency grid, to see whether the sub-synchronous
    feature of Pump follows the shaft speed (constant in orders) or stays at fixed frequencies (constant in Hz);
  * control-free level of the band 0.38-0.50 orders (mean of M, unit = shot noise) and its AUROC for the bearing-defect classes.

usage: python scripts/r7_f3_local.py rotor|pump -> outputs/r7_f3_<subset>.txt / .json
"""
import glob, json, os, re, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), ".."); OUT = []
def say(s=""):
    print(s, flush=True); OUT.append(s)

sub = sys.argv[1]; pump = sub == "pump"
SEG_S, MIN_RATE, SLIP, EXCL, OMAX, LOC, N_GLOB, N_PLAC = 8.0, 30.0, 0.02, 0.04, 11.0, 0.30, 400, 150
OMIN_GLOB, OMIN_LOC, OMIN_LOW = 0.25, 0.20, 0.12
def orders(n, d, D):
    r = d / D
    return dict(FTF=0.5 * (1 - r), BSF=D / (2 * d) * (1 - r * r), BPFO=n / 2 * (1 - r), BPFI=n / 2 * (1 + r))
GEO = {"pump": ("ER-16K: 9 balls, d = 0.3125 in, D = 1.516 in", orders(9, 0.3125, 1.516)),
       "rotor": ("ER-8K assumed to share the insert of ER-10K / ER-12K: 8 balls, d = 0.3125 in, D = 1.319 in (NOT given in the dataset paper)", orders(8, 0.3125, 1.319))}
desc, CH = GEO[sub]; CH["2BSF"] = 2 * CH["BSF"]
CAND = [(f"{k}" if h == 1 else f"{h}x{k}", h * v, SLIP * h * v) for k, v in CH.items() for h in (1, 2, 3) if h * v < OMAX - 0.5 and not (k == "2BSF" and h > 1)]
FRAC = [("1/3", 1 / 3, 0.012), ("1/2", 0.5, 0.012), ("2/3", 2 / 3, 0.012), ("3/2", 1.5, 0.012), ("5/2", 2.5, 0.012)]   # exact fractions: half-width in orders
rng = np.random.default_rng(0)
SUB = (0.38, 0.50); LOWGRID = np.arange(OMIN_LOW, 1.2001, 0.005); HZGRID = np.arange(2.0, 30.01, 0.25)


def parse(name):
    if pump:
        m = re.match(r"(?i)(\d+)HZ_([A-Za-z]+)_(\d+)_(-?\d+)", name); return dict(cls=m.group(2), dom=f"{m.group(1)}Hz d{m.group(3)} a{m.group(4)}", fnom=float(m.group(1)))
    a, c, r = name.split("_"); return dict(cls=c, dom=f"{a}@{r}", fnom=float(r) / 60)


def segment(valid, n_per_s):
    best, cur, st = (0, 0), 0, 0
    for i, v in enumerate(list(valid) + [False]):
        if v:
            if cur == 0: st = i
            cur += 1
        else:
            if cur > best[1]: best = (st, cur)
            cur = 0
    n = int(min(best[1], SEG_S)); return best[0] * n_per_s, n * n_per_s, n


def test(M, o, adm, guard, c, hw, free_glob):
    """band = admissible bins with |o - c| <= hw. local p: windows of the same number of admissible bins within c (1 +- LOC),
    outside all guards; global p: N_GLOB windows drawn from all admissible non-candidate bins (as r6_f3)."""
    band = np.where(adm & (np.abs(o - c) <= hw))[0]
    if len(band) < 3:
        return None
    B = float(M[band].max()); w = len(band); span = o[band[-1]] - o[band[0]]; do = o[1] - o[0]
    own = np.abs(o - c) <= hw + 0.01
    free = np.where(adm & ~guard & ~own & (o >= max(OMIN_LOC, c * (1 - LOC))) & (o <= c * (1 + LOC)))[0]
    loc = [M[free[s:s + w]].max() for s in range(0, len(free) - w + 1) if o[free[s + w - 1]] - o[free[s]] <= 1.5 * span + 2 * do]
    res = dict(B=B, o=float(o[band][M[band].argmax()]), n_loc=len(loc))
    if len(loc) >= 12:
        loc = np.array(loc); res.update(p_loc=float((1 + (loc >= B).sum()) / (1 + len(loc))), loc_med=float(np.median(loc)))
    fg = free_glob[~np.isin(free_glob, np.where(own)[0])]
    glob_ = np.array([M[fg[s0:s0 + w]].max() for s0 in rng.integers(0, len(fg) - w, N_GLOB)])
    res.update(p_glob=float((glob_ >= B).mean()), glob_med=float(np.median(glob_)))
    return res


res = []
files = sorted(glob.glob(os.path.join(ROOT, "cache", f"{sub}_l1", "*.npz")))
say(f"=== F3 with local control bands ({sub}); {desc} ===")
say("kinematic orders: " + ", ".join(f"{k} {v:.3f}" for k, v in CH.items()))
say(f"segment <= {SEG_S:.0f} s, active patches >= {MIN_RATE:.0f} events/s, band = +-{100 * SLIP:.0f} % (exact fractions: +-0.012 orders), excluded +-{EXCL} orders around integers and +-0.6 Hz around multiples of 50 Hz")
say(f"local controls: all windows with the same number of admissible bins within c x (1 +- {LOC}), p = (1 + number of control windows >= B) / (1 + number of windows); global controls: {N_GLOB} windows from all orders {OMIN_GLOB}-{OMAX:.0f} (as before)")
for fp in files:
    name = os.path.basename(fp)[:-4]; info = parse(name); z = np.load(fp, allow_pickle=True); meta = z["meta"].item(); bin_us = meta["bin_us"]; nps = int(round(1e6 / bin_us))
    b0, nb, secs = segment(z["valid_s"], nps)
    c = z["counts"][:, :, b0:b0 + nb]; nb = c.shape[2]; secs = nb / nps; w = np.hanning(nb).astype(np.float32); sw2 = float((w ** 2).sum()); df = nps / nb
    kmax = int(OMAX * info["fnom"] * 1.1 / df) + 2; freqs = np.arange(kmax) * df
    N = c.sum((0, 2), dtype=np.float64); act = np.where(N / secs >= MIN_RATE)[0]; chans = {}
    for lab, sgn in (("unsigned", 1), ("signed", -1)):
        P = np.zeros(kmax, np.float64)
        for b in range(0, len(act), 100):
            i = act[b:b + 100]; x = c[1, i].astype(np.float32) + sgn * c[0, i].astype(np.float32)
            P += (np.abs(np.fft.rfft(x * w, axis=1)[:, :kmax]) ** 2 * nb / (N[i, None] * sw2)).sum(0)
        chans[lab] = (P / len(act)).astype(np.float32)
    l2 = os.path.join(ROOT, "cache", f"{sub}_l2_w1c", name + ".npz")
    f_seed = float(np.median(np.load(l2, allow_pickle=True)["f_r"])) if os.path.exists(l2) else info["fnom"]
    Mall = chans["unsigned"] + chans["signed"]; grid = f_seed * np.linspace(0.99, 1.01, 4001)
    hs = sum(np.interp(k * grid, freqs, Mall) for k in range(1, 7)); f_r = float(grid[hs.argmax()]); o = freqs / f_r
    base = (np.abs(o - np.round(o)) > EXCL) & (np.abs(freqs - 50 * np.round(freqs / 50)) > 0.6) & (o < OMAX)
    adm = base & (o > OMIN_LOC); guard = np.zeros_like(adm)
    for _, v, hw in CAND + FRAC:
        guard |= np.abs(o - v) <= hw + 0.01
    free_glob = np.where(base & (o > OMIN_GLOB) & ~guard)[0]
    row = dict(name=name, f_r=f_r, secs=float(secs), active=int(len(act)), **info)
    for lab, M in chans.items():
        for cn, v, hw in CAND + FRAC:
            row[f"{lab}|{cn}"] = test(M, o, adm, guard, v, hw, free_glob)
        # placebo bands: random orders (log-uniform), not overlapping a candidate guard
        pl = []
        while len(pl) < N_PLAC:
            v = float(np.exp(rng.uniform(np.log(0.3), np.log(OMAX - 1)))); hw = SLIP * v
            if (guard & (np.abs(o - v) <= hw + 0.01)).any():
                continue
            t = test(M, o, adm, guard, v, hw, free_glob)
            if t and "p_loc" in t:
                pl.append((v, t["p_loc"], t["p_glob"]))
        row[f"placebo_{lab}"] = [[round(a, 4), round(b, 4), round(c_, 4)] for a, b, c_ in pl]
        low = base & (o > OMIN_LOW)
        row[f"low_{lab}"] = [round(float(x), 3) for x in np.interp(LOWGRID, o, np.where(low, M, np.nan))]
        row[f"hz_{lab}"] = [round(float(x), 3) for x in np.interp(HZGRID, freqs, np.where(low, M, np.nan))]
        sb = base & (o >= SUB[0]) & (o <= SUB[1]); row[f"sublevel_{lab}"] = float(M[sb].mean())
    res.append(row)

classes = sorted({r["cls"] for r in res}, key=lambda s: (s not in ("Healthy", "H"), s))
bear = {"Ball", "Inner", "Outer", "b", "I", "O"}
def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg); return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))

for lab in ("unsigned", "signed"):
    for title, cl in (("kinematic candidates", CAND), ("exact fractions of the shaft order", FRAC)):
        say(f"\n--- {lab} channel, {title}: recordings with p < 0.05, local controls [global controls] / recordings evaluated; median B / median local control maximum")
        say(f"{'candidate':<10}{'order':>7} | " + " | ".join(f"{c:^22s}" for c in classes))
        for cn, v, _ in cl:
            cells = []
            for c in classes:
                rr = [r[f"{lab}|{cn}"] for r in res if r["cls"] == c and r.get(f"{lab}|{cn}") and "p_loc" in r[f"{lab}|{cn}"]]
                cells.append(f"{sum(x['p_loc'] < 0.05 for x in rr):>2d} [{sum(x['p_glob'] < 0.05 for x in rr):>2d}] /{len(rr):<3d} x{np.median([x['B'] / x['loc_med'] for x in rr]):5.2f}" if rr else "n/a")
            say(f"{cn:<10}{v:>7.3f} | " + " | ".join(f"{x:^22s}" for x in cells))
    say(f"size of the test on placebo bands ({N_PLAC} random non-candidate orders per recording; 0.05 expected): share with p < 0.05, local [global]")
    for lo_, hi_ in ((0.3, 1.0), (1.0, 4.0), (4.0, OMAX)):
        cells = []
        for c in classes:
            pl = np.array([x for r in res if r["cls"] == c for x in r[f"placebo_{lab}"] if lo_ <= x[0] < hi_])
            cells.append(f"{c} {np.mean(pl[:, 1] < 0.05):.3f} [{np.mean(pl[:, 2] < 0.05):.3f}]")
        say(f"   orders {lo_:.1f}-{hi_:.1f}: " + ", ".join(cells))
    cells = []
    for c in classes:
        pl = np.array([x for r in res if r["cls"] == c for x in r[f"placebo_{lab}"]]); cells.append(f"{c} {np.mean(pl[:, 1] < 0.05):.3f} [{np.mean(pl[:, 2] < 0.05):.3f}]")
    say("   all orders:     " + ", ".join(cells))

say("\n--- sub-synchronous band 0.38-0.50 orders: mean level of M (unit = shot noise), median over recordings per class and nominal speed; AUROC of the level for bearing-defect recordings against all others")
speeds = sorted({round(r["fnom"], 1) for r in res})
for lab in ("signed", "unsigned"):
    for sp in speeds + ["all"]:
        rr = [r for r in res if sp == "all" or round(r["fnom"], 1) == sp]
        line = " ".join(f"{c} {np.median([r[f'sublevel_{lab}'] for r in rr if r['cls'] == c]):6.2f}" for c in classes if any(r["cls"] == c for r in rr))
        pos = [r[f"sublevel_{lab}"] for r in rr if r["cls"] in bear]; neg = [r[f"sublevel_{lab}"] for r in rr if r["cls"] not in bear]
        say(f"{lab:9s} {str(sp):>6s} Hz: {line} | AUROC {auroc(pos, neg):.3f} (n {len(pos)} / {len(neg)})")

say("\n--- low-order spectrum of the bearing-defect recordings (signed channel; median over recordings; unit = shot noise) per nominal speed")
OSEL = [0.15, 0.20, 0.25, 0.30, 1 / 3, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90]; FSEL = [3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 26]
for grp, sel in (("bearing-defect classes", lambda r: r["cls"] in bear), ("all other classes", lambda r: r["cls"] not in bear)):
    say(f"  {grp}, by order:     " + " ".join(f"{x:6.2f}" for x in OSEL))
    for sp in speeds:
        Mx = np.array([r["low_signed"] for r in res if sel(r) and round(r["fnom"], 1) == sp], float)
        if len(Mx): say(f"    {sp:5.1f} Hz (n {len(Mx):2d})    " + " ".join(f"{np.nanmedian(Mx[:, np.argmin(abs(LOWGRID - x))]):6.2f}" for x in OSEL))
    say(f"  {grp}, by frequency: " + " ".join(f"{x:6.0f}" for x in FSEL) + "  Hz")
    for sp in speeds:
        Mx = np.array([r["hz_signed"] for r in res if sel(r) and round(r["fnom"], 1) == sp], float)
        if len(Mx): say(f"    {sp:5.1f} Hz (n {len(Mx):2d})    " + " ".join(f"{np.nanmedian(Mx[:, np.argmin(abs(HZGRID - x))]):6.2f}" for x in FSEL))
# does the excess follow the shaft speed? order / frequency below which half of the excess (M - 1, clipped at 0) between 0.15 and 0.9 orders lies
say("\n--- median order and median frequency of the excess above shot noise between 0.15 and 0.90 orders (signed channel, bearing-defect recordings): median [quartiles] per nominal speed")
for sp in speeds:
    mo, mf = [], []
    for r in res:
        if r["cls"] in bear and round(r["fnom"], 1) == sp:
            m = np.nan_to_num(np.array(r["low_signed"], float) - 1.0, nan=0.0).clip(0); s = (LOWGRID >= 0.15) & (LOWGRID <= 0.90)
            if m[s].sum() > 0:
                cs = np.cumsum(m[s]) / m[s].sum(); oo = LOWGRID[s][np.searchsorted(cs, 0.5)]; mo.append(oo); mf.append(oo * r["f_r"])
    if mo:
        say(f"  {sp:5.1f} Hz (n {len(mo):2d}): order {np.median(mo):.3f} [{np.percentile(mo, 25):.3f}, {np.percentile(mo, 75):.3f}]   frequency {np.median(mf):5.2f} Hz [{np.percentile(mf, 25):.2f}, {np.percentile(mf, 75):.2f}]")
open(os.path.join(ROOT, "outputs", f"r7_f3_{sub}.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
json.dump(res, open(os.path.join(ROOT, "outputs", f"r7_f3_{sub}.json"), "w"))
