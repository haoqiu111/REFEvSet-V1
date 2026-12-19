"""Revision round 1, P4: is there a fixed 100-Hz lighting line, and can it be told apart from a shaft harmonic? (CPU)

An 8-s segment of every recording (level-1 counts, 100-us bins) is analysed per patch at
  100.00 Hz (and 200.00 Hz)        mains lighting flicker, fixed in Hz
  the shaft harmonic nearest to 100 Hz (k x f_r; Rotor: 6x at 1000 rpm, 3x at 2000 rpm, 0.3-0.4 Hz away from 100 Hz)
  control frequencies 93 and 107 Hz (neither a mains nor a shaft line)
With 8 s and a Hann window the resolution is about 0.25 Hz, enough to separate 100.0 Hz from 6 f_r = 100.4 Hz.
Per frequency: whitened SNR of the unsigned rate, median over active patches (Exp(1) null: median 0.69), and the phase
coherence across patches R = |sum_p X_p / |X_p|| / P (lighting modulates every patch in phase -> R near 1; a shaft
harmonic has a patch-dependent phase; pure noise gives R about 0.89 / sqrt(P)).
Output outputs/r1_p4_flicker.txt
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evset.data.registry import rotor_files, pump_files  # noqa: E402
from evset.features.patch_rate import load_cache  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
T_S = 8.0
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s)


def analyse(sub, r):
    z = load_cache(os.path.join(ROOT, "cache", f"{sub}_l1", r.name + ".npz")); c, meta = z["counts"], z["meta"]
    l2 = np.load(os.path.join(ROOT, "cache", f"{sub}_l2_w1", r.name + ".npz"), allow_pickle=True)
    f_r = float(np.median(l2["f_r"])); bps = int(1e6 // meta["bin_us"]); L = min(int(T_S * bps), c.shape[-1]); s0 = max((c.shape[-1] - L) // 2, 0)
    x = torch.from_numpy(np.asarray(c[:, :, s0:s0 + L])).float(); ru = x[0] + x[1]   # (P, L)
    k = max(int(round(100.0 / f_r)), 1)
    freqs = dict(f100=100.0, f200=200.0, shaft=k * f_r, c93=93.0, c107=107.0)
    t = torch.arange(L, dtype=torch.float64) / bps; w = torch.hann_window(L, periodic=False, dtype=torch.float64)
    act = ru.sum(1) >= 200 * (L / bps) / 8 * 8   # at least 200 events in the segment
    out = dict(f_r=f_r, k=k, shaft_hz=k * f_r, n_act=int(act.sum()))
    if act.sum() < 10:
        return None
    y = (ru[act] - ru[act].mean(1, keepdim=True)).double(); rate = ru[act].mean(1).double()
    for name, f in freqs.items():
        m = torch.polar(w, -2 * np.pi * f * t)
        X = y.to(torch.complex128) @ m
        snr = (X.abs() ** 2 / (rate * (w ** 2).sum() + 1e-12)).numpy()
        R = float((X / (X.abs() + 1e-12)).sum().abs() / len(X))
        out[name] = (float(np.median(snr)), R)
    return out


def main():
    groups = {}
    for sub, files in (("rotor", rotor_files()), ("pump", pump_files())):
        for r in files:
            if not os.path.exists(os.path.join(ROOT, "cache", f"{sub}_l1", r.name + ".npz")):
                continue
            o = analyse(sub, r)
            if o is None:
                continue
            key = f"{sub} {r.speed:.1f} Hz nominal" + (f", setting {r.extra['setting']}" if sub == "pump" else "")
            groups.setdefault(key, []).append(o)
            print(f"  {r.name:22s} f_r {o['f_r']:.3f} shaft line {o['k']}x = {o['shaft_hz']:.2f} Hz  100 Hz: SNR {o['f100'][0]:8.1f} R {o['f100'][1]:.2f}   "
                  f"shaft: SNR {o['shaft'][0]:8.1f} R {o['shaft'][1]:.2f}   93 Hz: SNR {o['c93'][0]:.2f} R {o['c93'][1]:.2f}", flush=True)
    say("median over recordings: whitened SNR of the unsigned rate (median over active patches) / phase coherence R across patches")
    say(f"{'group':34s} {'n':3s} {'shaft line':16s} {'100.00 Hz':14s} {'200.00 Hz':14s} {'k x f_r':14s} {'93 Hz':14s} {'107 Hz':14s} recordings with R(100 Hz) > 0.5")
    for g, v in groups.items():
        med = lambda n, j: np.median([o[n][j] for o in v])
        say(f"{g:34s} {len(v):<3d} {v[0]['k']}x = {np.median([o['shaft_hz'] for o in v]):6.2f} Hz   " +
            " ".join(f"{med(n, 0):6.1f} / {med(n, 1):.2f} " for n in ("f100", "f200", "shaft", "c93", "c107")) +
            f"  {sum(o['f100'][1] > 0.5 for o in v)}/{len(v)}")
    open(os.path.join(ROOT, "outputs", "r1_p4_flicker.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
