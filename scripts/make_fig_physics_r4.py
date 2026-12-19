# -*- coding: utf-8 -*-
"""Regenerate Fig. 6 of the revised manuscript (figures/fig_physics.{png,pdf}).

Changes relative to scripts/make_fig_physics.py:
  (b) labels the three Beam configurations by their contrast-threshold bias settings (Sets 1-3)
      and overlays both 70 lx (solid) and 180 lx (dashed) fits;
  (d) sweeps the simulator contrast threshold (outputs/r7_sim_theta.json, from scripts/r7_sim_theta.py).

Requires the Beam level-1 cache, LDV records, cache/rotor_l2, outputs/beam_calibration.json,
and outputs/r7_sim_theta.json.
usage: python scripts/make_fig_physics_r4.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt, hilbert

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from evset import plot_style as ps  # noqa: E402
import make_fig_physics as MF  # noqa: E402
from linear_v2 import log_snr  # noqa: E402

OUT = os.path.join(ROOT, "figures")
FS_EV = MF.FS_EV
spec, beam_signals = MF.spec, MF.beam_signals


def main():
    ps.apply(9)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4))

    # (a) spectra
    ax = axs[0, 0]
    b = beam_signals("Off_set2_trail1")
    f, S = spec(b["v"], b["fs_l"]); ax.plot(f, S, color=ps.GREYS[0], lw=1.2, label="LDV velocity")
    f, S = spec(b["gu"], FS_EV); ax.plot(f, S + 1.05, color=ps.GREYS[2], lw=1.2, label="unsigned event rate (global)")
    f, S = spec(b["sig"], FS_EV); ax.plot(f, S + 2.1, color=ps.BLUE, lw=1.2, label="signed rate, 25 best patches")
    bo = beam_signals("On_set2_trail1")
    f, S = spec(bo["gs"], FS_EV, fmax=120, fmin=1); ax.plot(f, S * 0.9 + 3.15, color=ps.BLUE_LIGHT, lw=1.0, label="signed rate (global), lights on")
    for k, lab in [(1, "$f_0$"), (2, "$2f_0$")]:
        ax.axvline(k * b["f0"], color="#999", lw=0.6, ls=":"); ax.text(k * b["f0"] + 0.6, 4.35, lab, fontsize=8, color="#555")
    ax.axvline(100, color="#999", lw=0.6, ls=":"); ax.text(100.6, 4.35, "100 Hz", fontsize=8, color="#555")
    ax.set_xlim(0, 120); ax.set_ylim(0, 4.5); ax.set_yticks([])
    ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("normalised spectra (offset)")
    ax.legend(loc="upper right", fontsize=7); ax.set_title("(a) rectification, fundamental recovery, flicker", loc="left")

    # (b) amplitude law, both illuminations
    ax = axs[0, 1]
    cal = json.load(open(os.path.join(ROOT, "outputs", "beam_calibration.json")))["saturation"]
    cols = {"set1": ps.GREYS[0], "set2": ps.BLUE, "set3": ps.GREYS[2]}
    for setup, col in cols.items():
        for light, ls in (("Off", "-"), ("On", "--")):
            vv, rr = [], []
            for name in [f"{light}_{setup}_trail{i}" for i in (1, 3, 5)]:
                bb = beam_signals(name)
                env = np.abs(hilbert(bb["v"] - bb["v"].mean())); env_i = np.interp(bb["t_e"], bb["t_l"], env)
                fb, fa = butter(2, 2.0 / (FS_EV / 2)); lp = filtfilt(fb, fa, bb["gu"]) * FS_EV
                m = (bb["t_e"] > 0.3) & (bb["t_e"] < 5.0) & (env_i > 1e-3) & (lp > 100)
                vv.append(env_i[m][::20]); rr.append(lp[m][::20])
            vv, rr = np.concatenate(vv), np.concatenate(rr); g = cal[f"{light}/{setup}"]["gamma_lin"]
            if light == "Off":
                ax.scatter(vv * 1e3, rr / 1e6, s=3, color=col, alpha=0.35, lw=0)
            xx = np.linspace(vv.min(), vv.max(), 50); A = np.exp(np.mean(np.log(rr) - g * np.log(vv)))
            ax.plot(xx * 1e3, A * xx ** g / 1e6, color=col, lw=1.4 if light == "Off" else 1.0, ls=ls,
                    label=f"Set {setup[-1]}, {'70' if light == 'Off' else '180'} lx: $\\gamma$ = {g:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("LDV velocity envelope (mm/s)"); ax.set_ylabel("event rate (Mev/s)")
    ax.legend(loc="lower right", fontsize=6, ncol=1, handlelength=2.6)
    ax.set_title("(b) amplitude law rate $\\propto |v|^{\\gamma}$, bias Sets 1 to 3", loc="left")

    # (c) whitening null
    ax = axs[1, 0]
    z = np.load(os.path.join(ROOT, "cache", "rotor_l2", "angle2_Healthy_2000.npz")); s, _ = log_snr(z)
    orders = np.arange(0.125, 64.0001, 0.125); nonh = np.array([abs(o - round(o)) >= 0.375 for o in orders]) & (orders > 12)
    rate = np.exp(z["attrs"][..., 0]).mean(0); mlow = (rate >= 0.01) & (rate < 1.0); mhi = rate >= 1.0
    snr = np.exp(s[:, mlow][:, :, nonh, 0]).reshape(-1); snr = snr[np.isfinite(snr)]; bins = np.linspace(0, 8, 65)
    ax.hist(snr, bins=bins, density=True, color=ps.BLUE_LIGHT, alpha=0.8, label="real, healthy Rotor (0.01-1 count/bin)")
    snr_hi = np.exp(s[:, mhi][:, :, nonh, 0]).reshape(-1); snr_hi = snr_hi[np.isfinite(snr_hi)]
    ax.hist(snr_hi, bins=bins, density=True, histtype="step", color=ps.GREYS[1], lw=1.0, label="real, rotating-disc patches (> 1 count/bin)")
    xx = np.linspace(0, 8, 200); ax.plot(xx, np.exp(-xx), color="k", lw=1.2, ls="--", label="Exp(1) (Poisson null)")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1.5)
    ax.set_xlabel("whitened SNR at non-harmonic orders"); ax.set_ylabel("density")
    ax.legend(loc="upper right", fontsize=7); ax.set_title("(c) shot-noise whitening: null distribution", loc="left")

    # (d) simulator: exponent against the contrast threshold
    ax = axs[1, 1]
    sim = json.load(open(os.path.join(ROOT, "outputs", "r7_sim_theta.json"))); MAG = 3000
    ths = sorted({float(k.split("|")[2]) for k in sim})
    for tau, col, lab in [(1e-4, ps.GREYS[2], "$\\tau_r$ = 0.1 ms"), (1e-3, ps.BLUE_LIGHT, "$\\tau_r$ = 1 ms"), (3e-3, ps.BLUE, "$\\tau_r$ = 3 ms")]:
        ax.plot(ths, [sim[f"{MAG}|{tau}|{t}"]["gamma"] for t in ths], "o-", color=col, lw=1.3, ms=4, label=lab)
    for setup in ("set1", "set2", "set3"):
        g = cal[f"Off/{setup}"]["gamma_lin"]
        ax.axhline(g, color="#bbb", lw=0.7, ls=":")
        ax.text(0.031, g + 0.02, f"measured, Set {setup[-1]} (70 lx)", fontsize=7, color="#777")
    ax.set_xscale("log"); ax.set_ylim(0.2, 1.45)
    ax.set_xlabel("contrast threshold $\\theta$ of the simulator (log intensity)"); ax.set_ylabel("exponent $\\gamma$")
    ax.legend(loc="lower right", fontsize=7); ax.set_title("(d) simulator: exponent against the threshold", loc="left")

    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "fig_physics.png"))
    fig.savefig(os.path.join(OUT, "fig_physics.pdf"))
    plt.close(fig)
    print("saved Fig. 6 to", os.path.join(OUT, "fig_physics.{png,pdf}"))


if __name__ == "__main__":
    main()
