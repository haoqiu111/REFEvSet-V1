"""R7 (third audit, 2026-12-16): amplitude-law exponent of the event simulator as a function of the contrast threshold.

The three camera configurations of Beam are settings of the contrast-threshold biases (dataset paper, Table 8), not camera
distances. Panel (d) of the sensor-model figure therefore sweeps the threshold theta of the simulator (evset/physics/event_sim.py)
instead of the magnification: gamma = slope of log(low-passed event rate) against log(velocity envelope), as in the calibration
of the real recordings, for three refractory periods and three magnifications. Input motion: LDV record of Off_set2_trail1.

usage: python scripts/r7_sim_theta.py -> outputs/r7_sim_theta.json  (keys "magnification|tau_r|theta")
"""
import json, os, sys
import numpy as np
from scipy.signal import hilbert, butter, filtfilt
ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..")); sys.path.insert(0, ROOT)
from evset.data.registry import beam_files  # noqa: E402
from evset.physics.event_sim import make_texture, simulate  # noqa: E402

MAGS, TAUS, THETAS = (300, 1000, 3000), (1e-4, 1e-3, 3e-3), (0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.45, 0.6)
if __name__ == "__main__":
    r = [b for b in beam_files() if b.name == "Off_set2_trail1"][0]
    ldv = np.loadtxt(r.extra["ldv"], skiprows=5); t_l, v_l = ldv[:, 0], ldv[:, 1]
    on_l = t_l[np.argmax(np.abs(v_l) > 0.2 * np.abs(v_l).max())]; seg = (t_l >= on_l) & (t_l < on_l + 6.0)
    FS = 10000.0; t = np.arange(0, 6.0, 1 / FS); v = np.interp(t, t_l[seg] - on_l, v_l[seg]); tex = make_texture(256, 4.0, 0.5, 0)
    env = np.abs(hilbert(v - v.mean())); out = {}
    for mag in MAGS:
        for tau in TAUS:
            for th in THETAS:
                tg, on, off = simulate(v, FS, mag, tex, theta=th, tau_r=tau, dt_out=1e-3, seed=1)
                gu = (on + off).sum(0).astype(float); env_ms = np.interp(tg, t, env)
                fb, fa = butter(2, 2.0 / 500.0); lp = filtfilt(fb, fa, gu) * 1000.0
                m = (tg > 0.3) & (tg < 5.0) & (env_ms > 1e-3) & (lp > 10)
                g = float(np.polyfit(np.log(env_ms[m]), np.log(lp[m]), 1)[0]) if m.sum() > 50 else float("nan")
                out[f"{mag}|{tau}|{th}"] = dict(gamma=g, rate_per_px=float(gu[(tg > 0.3) & (tg < 5.0)].mean() * 1000 / 256), n=int(m.sum()))
                print(mag, tau, th, round(g, 3), flush=True)
    json.dump(out, open(os.path.join(ROOT, "outputs", "r7_sim_theta.json"), "w"), indent=1)
