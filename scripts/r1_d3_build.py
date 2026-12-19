"""Revision, group D3: camera pose change after the healthy reference segment, applied to the RAW events (Rotor).

Events later than --after seconds from the start of the recording are mapped by a similarity transform about the image
centre (shift in pixels, rotation in degrees, scale), rounded to pixels and re-binned into the level-1 patch counts; events
that leave the sensor are lost. The level-1 files go to a temporary directory, level-2 tokens are built with
scripts/build_l2.py (same shaft-frequency tracking as the main cache) and the temporary level-1 files are removed.
--after 3.75: every reference window (start < 3 s, 1-s windows) is untouched; the first evaluation window of a recording
(start 3.5 s) is perturbed in its last 0.75 s only.

usage: python scripts/r1_d3_build.py --name sx4 --dx 4            -> cache/d3_rotor_sx4
       python scripts/r1_d3_build.py --check                      (identity transform reproduces cache/rotor_l1 for one file)
"""
import argparse, os, shutil, subprocess, sys, time
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
from evset.data.registry import rotor_files  # noqa: E402
from evset.data.dat_reader import parse_header, read_raw, decode  # noqa: E402
from evset.features.patch_rate import load_cache  # noqa: E402


def counts_with_pose(path, meta, args, chunk=20_000_000):
    h = parse_header(path); patch = meta["patch"]; gh, gw = meta["grid"]; P = gh * gw; T = meta["T"]; t0 = meta["t_start_us"]; bin_us = meta["bin_us"]
    H, W = h.height, h.width; cx, cy = (W - 1) / 2, (H - 1) / 2
    th = np.deg2rad(args.rot); c, s = np.cos(th) * args.scale, np.sin(th) * args.scale
    acc = np.zeros((2, P, T), dtype=np.uint16); t_after = t0 + int(args.after * 1e6)
    ident = args.dx == 0 and args.dy == 0 and args.rot == 0 and args.scale == 1
    for st in range(0, h.n_events, chunk):
        t, x, y, p = decode(np.asarray(read_raw(path, st, min(chunk, h.n_events - st))))
        t = t.astype(np.int64); x = x.astype(np.int64); y = y.astype(np.int64)
        if not ident:
            m = t >= t_after
            if m.any():
                xf = x[m] - cx; yf = y[m] - cy
                x2 = np.rint(cx + c * xf - s * yf + args.dx).astype(np.int64); y2 = np.rint(cy + s * xf + c * yf + args.dy).astype(np.int64)
                bad = (x2 < 0) | (x2 >= W) | (y2 < 0) | (y2 >= H); x2[bad] = 10 ** 6   # leaves the sensor
                x = x.copy(); y = y.copy(); x[m] = x2; y[m] = np.where(bad, 0, y2)
        tb = (t - t0) // bin_us
        ok = (tb >= 0) & (tb < T) & (x < gw * patch) & (y < gh * patch)
        t, x, y, p, tb = t[ok], x[ok], y[ok], p[ok], tb[ok]
        if len(tb) == 0:
            continue
        pid = (y // patch) * gw + (x // patch); tb0, tb1 = int(tb.min()), int(tb.max()) + 1; Tc = tb1 - tb0
        bc = np.bincount((p.astype(np.int64) * P + pid) * Tc + (tb - tb0), minlength=2 * P * Tc).reshape(2, P, Tc)
        acc[:, :, tb0:tb1] += np.minimum(bc, 65535).astype(np.uint16)
    return np.minimum(acc, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name"); ap.add_argument("--dx", type=float, default=0); ap.add_argument("--dy", type=float, default=0)
    ap.add_argument("--rot", type=float, default=0); ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--after", type=float, default=3.75); ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    files = rotor_files(); l1 = os.path.join(ROOT, "cache", "rotor_l1")
    if args.check:
        r = files[0]; z = load_cache(os.path.join(l1, r.name + ".npz")); t0 = time.time()
        c = counts_with_pose(r.path, z["meta"], args)
        print(f"{r.name}: identical to cache/rotor_l1 = {bool((c == np.asarray(z['counts'])).all())}, {time.time() - t0:.0f} s, T = {z['meta']['T']}")
        return
    out = os.path.join(ROOT, "cache", f"d3_rotor_{args.name}")
    if os.path.exists(os.path.join(out, ".done")):
        return
    tmp = os.path.join(ROOT, "cache", f"_tmp_l1_{args.name}"); os.makedirs(tmp, exist_ok=True)
    for r in files:
        src = os.path.join(l1, r.name + ".npz")
        if not os.path.exists(src) or os.path.exists(os.path.join(tmp, r.name + ".npz")):
            continue
        z = load_cache(src); t0 = time.time(); c = counts_with_pose(r.path, z["meta"], args)
        np.savez(os.path.join(tmp, r.name + ".npz"), counts=c, valid_s=np.asarray(z["valid_s"]), meta=np.array(z["meta"], dtype=object))
        print(f"l1 {r.name} {time.time() - t0:.0f}s", flush=True)
    log = os.path.join(ROOT, "cache", f"d3_rotor_{args.name}_build.log")
    with open(log, "w") as fh:
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "build_l2.py"), "--subset", "rotor", "--win", "1.0", "--hop", "0.25",
                        "--l1", f"_tmp_l1_{args.name}", "--name", f"d3_rotor_{args.name}"], stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)
    if "DONE" in open(log).read() and len([f for f in os.listdir(out) if f.endswith(".npz")]) == len(os.listdir(tmp)):
        open(os.path.join(out, ".done"), "w").close(); shutil.rmtree(tmp); print("DONE", args.name)
    else:
        print("BUILD FAILED", args.name)


if __name__ == "__main__":
    main()
