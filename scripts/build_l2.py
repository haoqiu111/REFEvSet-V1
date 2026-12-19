"""Generic level-2 token cache builder (Rotor or Pump).

usage: python scripts/build_l2.py --subset pump --win 0.5 --hop 0.25 --name pump_l2 [--fnom_scale 1.0]
Shaft frequency: harmonic-sum search in [0.8, 1.2] x (fnom_scale * nominal) on a subset of windows -> file median
-> per-window refinement (+-1 %). For Pump the nominal is the drive frequency (20/30/40 Hz); fnom_scale allows a
half-speed hypothesis. The chosen f_file and its harmonic-peak ratio are stored so the choice can be audited.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evset.data.registry import rotor_files, pump_files  # noqa: E402
from evset.features.patch_rate import load_cache  # noqa: E402
from evset.features.order_tokens import window_tokens, window_starts, estimate_shaft_freq  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
ORDERS = torch.arange(0.125, 64.0001, 0.125)


def perturb(cw, meta, args, seed):
    """Semi-synthetic recording-condition change applied to one window of level-1 counts cw (2, P, L).
    thin_neg / thin_pos : Bernoulli thinning (keep probability) of OFF / ON events: contrast-threshold or illumination change.
                          A thinned Poisson process is Poisson, so the whitened null must not move.
    flicker             : additional thinning modulated at 100 Hz, keep = 1 - flicker * (1 + cos(2 pi 100 t)) / 2.
    noise_hz            : background-activity events per patch, polarity and second (homogeneous Poisson).
    shift_patches dx,dy : rigid shift of the scene by whole patches (16 px), zero fill: re-mounted camera."""
    g = torch.Generator(device=args.device); g.manual_seed(seed)
    x = torch.from_numpy(np.ascontiguousarray(cw)).to(args.device).float()
    L = x.shape[-1]; bin_s = meta["bin_us"] * 1e-6
    keep = torch.tensor([args.thin_neg, args.thin_pos], device=args.device).view(2, 1, 1).expand_as(x).clone()
    if args.flicker > 0:
        t = torch.arange(L, device=args.device) * bin_s
        keep = keep * (1 - args.flicker * (1 + torch.cos(2 * np.pi * 100.0 * t)) / 2)
    if args.thin_neg < 1 or args.thin_pos < 1 or args.flicker > 0:
        x = torch.binomial(x, keep, generator=g)
    if args.noise_hz > 0:
        x = x + torch.poisson(torch.full_like(x, args.noise_hz * bin_s), generator=g)
    if args.shift_patches != "0,0":
        dx, dy = [int(v) for v in args.shift_patches.split(",")]; gh, gw = meta["grid"]
        y = torch.zeros_like(x).view(2, gh, gw, L); xs = x.view(2, gh, gw, L)
        y[:, max(dy, 0):gh + min(dy, 0), max(dx, 0):gw + min(dx, 0)] = xs[:, max(-dy, 0):gh + min(-dy, 0), max(-dx, 0):gw + min(-dx, 0)]
        x = y.view(2, -1, L)
    return x.clamp(max=255).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="pump"); ap.add_argument("--win", type=float, default=0.5); ap.add_argument("--hop", type=float, default=0.25)
    ap.add_argument("--name", default=None); ap.add_argument("--fnom_scale", type=float, default=1.0); ap.add_argument("--l1", default=None); ap.add_argument("--device", default="cuda"); ap.add_argument("--fixed_hz", type=float, default=None, help="use a fixed Hz grid = ORDERS * fixed_hz instead of the tracked shaft frequency")
    ap.add_argument("--fr_mode", default="file", choices=["file", "causal"], help="file: +-1 %% refinement around the median over the WHOLE recording (first submission); causal: every window is searched in +-20 %% of the nominal value on its own data, the seed of the +-1 %% refinement is the running median of the coarse estimates of the current and the preceding --fr_hist windows (only data available at prediction time)")
    ap.add_argument("--fr_hist", type=int, default=8)
    # semi-synthetic session perturbation (revision, group G2); applied to windows that start at or after --pert_after seconds,
    # i.e. the healthy reference segment is left as recorded and the recording conditions change afterwards
    ap.add_argument("--thin_pos", type=float, default=1.0); ap.add_argument("--thin_neg", type=float, default=1.0)
    ap.add_argument("--flicker", type=float, default=0.0); ap.add_argument("--noise_hz", type=float, default=0.0)
    ap.add_argument("--shift_patches", default="0,0"); ap.add_argument("--pert_after", type=float, default=3.0); ap.add_argument("--pert_seed", type=int, default=0)
    args = ap.parse_args()
    name = args.name or f"{args.subset}_l2"
    l1_dir = os.path.join(ROOT, "cache", args.l1 or f"{args.subset}_l1")
    out_dir = os.path.join(ROOT, "cache", name); os.makedirs(out_dir, exist_ok=True)
    files = rotor_files() if args.subset == "rotor" else pump_files()
    pert = args.thin_pos < 1 or args.thin_neg < 1 or args.flicker > 0 or args.noise_hz > 0 or args.shift_patches != "0,0"
    for fi, r in enumerate(files):
        out = os.path.join(out_dir, r.name + ".npz")
        l1 = os.path.join(l1_dir, r.name + ".npz")
        if os.path.exists(out) or not os.path.exists(l1):
            continue
        t0 = time.time()
        z = load_cache(l1)
        c, valid, meta = z["counts"], z["valid_s"], z["meta"]
        bps = int(1e6 // meta["bin_us"])
        win, hop = int(args.win * bps), int(args.hop * bps)
        starts = window_starts(valid, bps, win, hop, meta["T"])
        if len(starts) == 0:
            print("no valid windows", r.name); continue

        def get_win(wi, s):
            cw = np.asarray(c[:, :, s:s + win])
            if pert and s / bps >= args.pert_after - 1e-6:
                cw = perturb(cw, meta, args, args.pert_seed * 1000003 + fi * 1009 + wi)
            return cw
        f_nom = r.speed * args.fnom_scale
        est, ratios = [], []
        for wi, s in (list(enumerate(starts)) if args.fr_mode == "causal" else list(enumerate(starts))[::2]):
            cw = torch.from_numpy(np.asarray(get_win(wi, s))).to(args.device).float()
            gs = (cw[1] - cw[0]).sum(0); gu = (cw[1] + cw[0]).sum(0)
            f, ratio = estimate_shaft_freq(gs, gu, meta["bin_us"], f_nom)
            est.append(f); ratios.append(ratio)
        f_file = float(np.median(est))   # whole-recording median: used by fr_mode=file, stored for audit otherwise
        toks, attrs, globs, frs, rates, seeds = [], [], [], [], [], []
        for wi, s in enumerate(starts):
            cw = get_win(wi, s)
            cwt = torch.from_numpy(np.asarray(cw)).to(args.device).float()
            gs = (cwt[1] - cwt[0]).sum(0); gu = (cwt[1] + cwt[0]).sum(0)
            f_seed = f_file if args.fr_mode == "file" else float(np.median(est[max(0, wi - args.fr_hist):wi + 1]))
            seeds.append(f_seed)
            f_r, _ = estimate_shaft_freq(gs, gu, meta["bin_us"], f_seed, rel_range=0.01, step_hz=0.002)
            if args.fixed_hz is not None:
                f_r = args.fixed_hz  # fixed frequency axis: bins at k * fixed_hz, identical for every speed
            o = window_tokens(cw, meta["bin_us"], f_nom, ORDERS, device=args.device, f_r=f_r)
            toks.append(o["tokens"][..., :2].numpy()); attrs.append(o["attrs"].numpy()); globs.append(o["glob"].numpy())
            frs.append(f_r); rates.append(o["rate"])
        np.savez(out, tokens=np.stack(toks), attrs=np.stack(attrs), glob=np.stack(globs),
                 f_r=np.array(frs, dtype=np.float32), rate=np.array(rates, dtype=np.float32),
                 f_seed=np.array(seeds, dtype=np.float32), f_coarse=np.array(est if args.fr_mode == "causal" else [], dtype=np.float32),
                 t_start_s=(starts / bps).astype(np.float32), orders=ORDERS.numpy(),
                 meta=np.array(dict(name=r.name, label=r.label, view=r.view, speed=r.speed, grid=meta["grid"], extra=r.extra,
                                    win_s=args.win, hop_s=args.hop, f_file=f_file, f_nom=f_nom, fr_mode=args.fr_mode,
                                    pert=dict(thin_pos=args.thin_pos, thin_neg=args.thin_neg, flicker=args.flicker, noise_hz=args.noise_hz,
                                              shift_patches=args.shift_patches, pert_after=args.pert_after) if pert else None,
                                    harmonic_ratio=float(np.median(ratios)), subset=args.subset), dtype=object))
        print(f"{r.name:20s} N={len(starts):3d} f_nom={f_nom:6.2f} f_file={f_file:6.3f} ratio={np.median(ratios):5.1f} "
              f"f_r std={np.std(frs):.4f} {time.time() - t0:5.1f}s", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
