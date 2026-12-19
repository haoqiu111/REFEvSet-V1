"""Revision round 1, group G4: physical simulation of independent installations (CPU only).

The 1-D event-sensor simulator (evset/physics/event_sim.py, validated on Beam against the vibrometer) is driven by a
rotating-machine displacement d(t) = a1 sin(2 pi f t) + a2 sin(2 pi 2 f t + phi) + slow drift. An "installation" draws
its own texture, magnification, contrast threshold, background-noise rate and lighting flicker. For each installation one
healthy, one unbalance (a1 x 3) and one misalignment (a2 x 6) recording are simulated; the first 3 s of the healthy
recording are the reference (same 1-s / 0.25-s windows, same whitening and log ratio as the real pipeline).

 (i)   whitening null: noise-only recordings, KS distance to Exp(1) and mean log SNR vs event rate, with and without
       Bernoulli thinning and refractory period.
 (ii)  installation-only difference: harmonic contrast score (mean |log ratio| at 1x-3x, both channels) of healthy windows
       against their own reference, of healthy windows against the reference of ANOTHER installation, and of fault windows
       against their own reference. The same score is computed on the measured Rotor tokens (own reference, same view at
       the other speed, another view at the same speed).
 (iii) extrapolation of the Beam-calibrated model to rotary excitation: order of the signed / unsigned peak per pixel and
       exponent of the rate vs velocity-amplitude law for small and large image displacement.
Outputs outputs/r1_g4_sim.json and outputs/r1_g4_sim.txt
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evset.physics.event_sim import make_texture, simulate  # noqa: E402
from evset.features.order_tokens import window_tokens  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FS, BIN_US, NPIX, PATCH = 10000.0, 100, 256, 16
ORDERS = torch.arange(0.125, 16.0001, 0.125)
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s)


def record(inst, a1, a2, dur, seed, f=16.7):
    """Simulate one recording of an installation. a1, a2: displacement amplitudes of the 1x / 2x components in pixels at
    magnification 1 (scaled by the installation's magnification). Returns counts (2, P, L) [OFF, ON], f."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * FS)) / FS
    f = f * (1 + rng.uniform(-0.003, 0.003))
    d = inst["mag"] * (a1 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) + a2 * np.sin(4 * np.pi * f * t + rng.uniform(0, 6.28)))
    d = d + inst["mag"] * 0.02 * np.cumsum(rng.standard_normal(len(t))) / np.sqrt(FS)   # slow random drift of the mount
    v = np.gradient(d) * FS
    _, on, off = simulate(v, FS, 1.0, inst["tex"], theta=inst["theta"], tau_r=inst["tau_r"], lambda_noise=inst["noise"],
                          flicker=inst["flicker"], dt_out=BIN_US * 1e-6, seed=seed)
    L = len(t)
    c = np.stack([off[:, :L], on[:, :L]]).reshape(2, NPIX // PATCH, PATCH, L).sum(2)
    return np.minimum(c, 255).astype(np.uint8), f


def tokens(c, f, win=1.0, hop=0.25):
    """Whitened log-SNR tokens (N, P, O, 2) of all windows + window start times + events per token."""
    L = int(win * FS); toks, ts, nev = [], [], []
    for s in range(0, c.shape[-1] - L + 1, int(hop * FS)):
        o = window_tokens(c[:, :, s:s + L], BIN_US, f, ORDERS, device="cpu", f_r=f)
        t = o["tokens"][..., :2].float().numpy(); lm = o["attrs"][:, 0].numpy()
        toks.append(2 * t - lm[:, None, None] - np.log(0.375 * L)); ts.append(s / FS); nev.append((np.exp(lm) - 1e-4) * L)
    return np.stack(toks), np.array(ts), np.stack(nev)


def install(i):
    rng = np.random.default_rng(1000 + i)
    return dict(tex=make_texture(NPIX, corr_pix=float(rng.uniform(2, 8)), contrast=float(rng.uniform(0.3, 0.8)), seed=i),
                mag=float(np.exp(rng.uniform(np.log(0.5), np.log(2.0)))), theta=float(rng.uniform(0.15, 0.3)), tau_r=1e-4,
                noise=float(np.exp(rng.uniform(np.log(0.05), np.log(2.0)))), flicker=float(rng.choice([0.0, 0.0, 0.03, 0.08])))


HARM = [int(np.argmin(np.abs(ORDERS.numpy() - k))) for k in (1.0, 2.0, 3.0)]


def score(tok, ref):
    """Harmonic contrast of each window against a reference field: mean |log ratio| over patches, 1x-3x, both channels."""
    return np.abs(tok[:, :, HARM, :] - ref[None][:, :, HARM, :]).mean((1, 2, 3))


def auroc(neg, pos):
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def part_null(res):
    say("(i) whitening null on noise-only recordings (no vibration): SNR = |X|^2 / (mean rate x sum w^2) should be Exp(1), mean log = -0.577")
    say("    noise [ev/patch/s/pol]  events/token   KS(Exp1)  mean log SNR   |  thinned to 50 %: KS  mean log")
    rows = []
    for lam in (5, 20, 100, 500, 2000):
        inst = dict(tex=np.zeros(NPIX * 8), mag=1.0, theta=0.2, tau_r=0.0, noise=lam / PATCH, flicker=0.0)
        c, f = record(inst, 0.0, 0.0, 6.0, seed=int(lam))
        tk, _, nev = tokens(c, f)
        rngt = np.random.default_rng(7); c2 = rngt.binomial(c, 0.5).astype(np.uint8); tk2, _, _ = tokens(c2, f)
        r = []
        for tt in (tk, tk2):
            snr = np.exp(tt[..., 0]).reshape(-1); r += [float(stats.kstest(snr, "expon").statistic), float(tt[..., 0].mean())]
        rows.append(dict(noise=lam, events_per_token=float(nev.mean()), ks=r[0], mean_log=r[1], ks_thin=r[2], mean_log_thin=r[3]))
        say(f"    {lam:8d}               {nev.mean():9.1f}     {r[0]:.3f}     {r[1]:+.3f}        |  {r[2]:.3f}  {r[3]:+.3f}")
    res["null"] = rows


def part_install(res, n_inst=24):
    say(); say(f"(ii) installation-only difference, {n_inst} simulated installations x (healthy, unbalance, misalignment)")
    H, REF, F1, F2 = [], [], [], []
    for i in range(n_inst):
        inst = install(i)
        ch, fh = record(inst, 3.0, 0.5, 10.0, seed=10 * i + 1); th, ts, _ = tokens(ch, fh)
        cu, fu = record(inst, 9.0, 0.5, 6.0, seed=10 * i + 2); tu, _, _ = tokens(cu, fu)
        cm, fm = record(inst, 3.0, 3.0, 6.0, seed=10 * i + 3); tm, _, _ = tokens(cm, fm)
        REF.append(th[ts < 3.0].mean(0)); H.append(th[ts >= 3.5]); F1.append(tu); F2.append(tm)
        print(f"   installation {i}: mag {inst['mag']:.2f} theta {inst['theta']:.2f} noise {inst['noise']:.2f} flicker {inst['flicker']:.2f} "
              f"rate {ch.sum() / 10:.0f} ev/s", flush=True)
    h_own = np.concatenate([score(H[i], REF[i]) for i in range(n_inst)])
    h_oth = np.concatenate([score(H[i], REF[j]) for i in range(n_inst) for j in ((i + 1) % n_inst, (i + 7) % n_inst)])
    u_own = np.concatenate([score(F1[i], REF[i]) for i in range(n_inst)])
    m_own = np.concatenate([score(F2[i], REF[i]) for i in range(n_inst)])
    u_oth = np.concatenate([score(F1[i], REF[(i + 1) % n_inst]) for i in range(n_inst)])
    q = lambda x: f"{np.median(x):.2f} [{np.quantile(x, 0.05):.2f}, {np.quantile(x, 0.95):.2f}]"
    say("    harmonic contrast score, median [5 %, 95 %] (nat):")
    say(f"      healthy, own reference                    {q(h_own)}")
    say(f"      healthy, reference of another installation {q(h_oth)}")
    say(f"      unbalance (1x amplitude x 3), own reference {q(u_own)}")
    say(f"      misalignment (2x amplitude x 6), own ref.   {q(m_own)}")
    say(f"      unbalance, reference of another install.    {q(u_oth)}")
    a = dict(unb_vs_h_own=auroc(h_own, u_own), mis_vs_h_own=auroc(h_own, m_own), unb_own_vs_h_other=auroc(h_oth, u_own),
             mis_own_vs_h_other=auroc(h_oth, m_own), unb_other_vs_h_other=auroc(h_oth, u_oth))
    say(f"    AUROC fault vs healthy, both with own reference: unbalance {a['unb_vs_h_own']:.3f}, misalignment {a['mis_vs_h_own']:.3f}")
    say(f"    AUROC fault (own reference) vs healthy (other installation's reference): unbalance {a['unb_own_vs_h_other']:.3f}, misalignment {a['mis_own_vs_h_other']:.3f}")
    say(f"    AUROC unbalance vs healthy, both with another installation's reference: {a['unb_other_vs_h_other']:.3f}")
    res["install"] = dict(h_own=np.quantile(h_own, [0.05, 0.5, 0.95]).tolist(), h_other=np.quantile(h_oth, [0.05, 0.5, 0.95]).tolist(),
                          unb_own=np.quantile(u_own, [0.05, 0.5, 0.95]).tolist(), mis_own=np.quantile(m_own, [0.05, 0.5, 0.95]).tolist(),
                          unb_other=np.quantile(u_oth, [0.05, 0.5, 0.95]).tolist(), auroc=a)


def part_rotor(res):
    say(); say("     same score on the measured Rotor recordings (cache/rotor_l2_w1, 30 x 40 patches):")
    d = os.path.join(ROOT, "cache", "rotor_l2_w1"); rec = {}
    for p in sorted(glob.glob(os.path.join(d, "*.npz"))):
        z = np.load(p, allow_pickle=True); m = z["meta"].item(); o = z["orders"]
        hi = [int(np.argmin(np.abs(o - k))) for k in (1.0, 2.0, 3.0)]
        t = z["tokens"][:, :, hi, :2].astype(np.float32); lm = z["attrs"][..., 0].astype(np.float32)
        s = 2 * t - lm[..., None, None] - np.log(0.375 * 10000); ts = z["t_start_s"]
        rec[(m["view"], int(round(m["speed"] * 60)), m["label"])] = (s, ts)
    sc = lambda s, r: np.abs(s - r[None]).mean((1, 2, 3))
    ref = {(v, r): rec[(v, r, "Healthy")][0][rec[(v, r, "Healthy")][1] < rec[(v, r, "Healthy")][1][0] + 3.0].mean(0) for (v, r, l) in rec if l == "Healthy"}
    ev = lambda k: rec[k][0][rec[k][1] >= rec[k][1][0] + 3.5]
    views = sorted({k[0] for k in ref}); rpms = sorted({k[1] for k in ref})
    h_own = np.concatenate([sc(ev((v, r, "Healthy")), ref[(v, r)]) for v, r in ref])
    h_sp = np.concatenate([sc(ev((v, r, "Healthy")), ref[(v, [x for x in rpms if x != r][0])]) for v, r in ref])
    h_vw = np.concatenate([sc(ev((v, r, "Healthy")), ref[(v2, r)]) for v, r in ref for v2 in views if v2 != v])
    f_own = np.concatenate([sc(ev(k), ref[(k[0], k[1])]) for k in rec if k[2] != "Healthy"])
    q = lambda x: f"{np.median(x):.2f} [{np.quantile(x, 0.05):.2f}, {np.quantile(x, 0.95):.2f}]"
    say(f"      healthy, own reference                      {q(h_own)}")
    say(f"      healthy, reference of the other speed        {q(h_sp)}")
    say(f"      healthy, reference of another view           {q(h_vw)}")
    say(f"      bearing faults, own-domain healthy reference {q(f_own)}")
    a = dict(fault_vs_h_own=auroc(h_own, f_own), fault_vs_h_speed=auroc(h_sp, f_own), fault_vs_h_view=auroc(h_vw, f_own))
    say(f"    AUROC fault vs healthy (own reference) {a['fault_vs_h_own']:.3f}; fault (own reference) vs healthy scored against the other-speed "
        f"reference {a['fault_vs_h_speed']:.3f}; against another view's reference {a['fault_vs_h_view']:.3f}")
    res["rotor"] = dict(h_own=np.quantile(h_own, [0.05, 0.5, 0.95]).tolist(), h_speed=np.quantile(h_sp, [0.05, 0.5, 0.95]).tolist(),
                        h_view=np.quantile(h_vw, [0.05, 0.5, 0.95]).tolist(), f_own=np.quantile(f_own, [0.05, 0.5, 0.95]).tolist(), auroc=a)


def part_rotary(res):
    say(); say("(iii) Beam-calibrated sensor model under rotary (sinusoidal 1x) excitation")
    say("      displacement amplitude [px]   rate [ev/s]   pixels with signed peak at 1x   unsigned peak at 2x   (of active pixels)")
    tex = make_texture(NPIX, corr_pix=4.0, contrast=0.5, seed=0); f = 16.7; rows = []
    for amp in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        inst = dict(tex=tex, mag=1.0, theta=0.2, tau_r=1e-4, noise=0.0, flicker=0.0)
        t = np.arange(int(6 * FS)) / FS; v = np.gradient(amp * np.sin(2 * np.pi * f * t)) * FS
        _, on, off = simulate(v, FS, 1.0, tex, theta=0.2, tau_r=1e-4, dt_out=1e-3, seed=0)
        ps = (on - off).astype(float); pu = (on + off).astype(float); act = pu.sum(1) > 20
        fr = np.fft.rfftfreq(ps.shape[1], 1e-3); band = (fr > 5) & (fr < 80)
        pk = lambda x: fr[band][np.abs(np.fft.rfft((x - x.mean(1, keepdims=True)) * np.hanning(x.shape[1]), axis=1))[:, band].argmax(1)]
        ks, ku = pk(ps[act]), pk(pu[act]) if act.any() else (np.array([]), np.array([]))
        rows.append(dict(amp=amp, rate=float(pu.sum() / 6), n_active=int(act.sum()), frac_signed_1x=float((np.abs(ks - f) < 0.5).mean()) if act.any() else None,
                         frac_unsigned_2x=float((np.abs(ku - 2 * f) < 0.5).mean()) if act.any() else None))
        r = rows[-1]
        say(f"      {amp:6.1f}                      {r['rate']:10.0f}        {r['frac_signed_1x']}        {r['frac_unsigned_2x']}        ({r['n_active']})")
    amps = np.array([r["amp"] for r in rows]); rate = np.array([r["rate"] for r in rows])
    g_lo = float(np.polyfit(np.log(amps[:3]), np.log(rate[:3] + 1), 1)[0]); g_hi = float(np.polyfit(np.log(amps[3:]), np.log(rate[3:] + 1), 1)[0])
    say(f"      rate ~ amplitude^gamma: gamma = {g_lo:.2f} for 0.1-1 px, {g_hi:.2f} for 3-30 px (velocity amplitude = 2 pi f x displacement amplitude)")
    res["rotary"] = dict(rows=rows, gamma_small=g_lo, gamma_large=g_hi)


def main():
    res = {}
    part_null(res); part_install(res); part_rotor(res); part_rotary(res)
    json.dump(res, open(os.path.join(ROOT, "outputs", "r1_g4_sim.json"), "w"), indent=1)
    open(os.path.join(ROOT, "outputs", "r1_g4_sim.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
