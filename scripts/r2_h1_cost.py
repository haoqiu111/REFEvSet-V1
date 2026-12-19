"""Revision round 2, group H1: end-to-end cost of one 1-s decision, from the raw event file to the class probabilities.

Stages (Rotor recording with the highest event rate and one with a typical rate):
  read    : read + decode the events of one second from the .dat file
  bin     : 16 x 16 px patch counts in 100-us bins (2 x 1200 x 10000)
  f_r     : shaft-frequency refinement (+-1 % around the running estimate, as in the token builder)
  tokens  : order-domain DFT of all patches, whitening
  model   : set encoder (full: 1200 tokens x 256 order bins; light: orders up to 16, only patches with >= 20 events)
on the GPU and on one CPU thread; peak memory; event rate statistics of both subsets; level-1 cache volume.

usage: python scripts/r2_h1_cost.py     -> outputs/r2_h1_cost.txt
"""
import glob, os, sys, time
import numpy as np, psutil, torch
ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
from evset.data.dat_reader import parse_header, read_raw, decode  # noqa: E402
from evset.features.order_tokens import window_tokens, estimate_shaft_freq  # noqa: E402
from evset.features.patch_rate import load_cache  # noqa: E402
from evset.models.evset_net import EvSetNet  # noqa: E402
from evset.data.registry import rotor_files  # noqa: E402
OUT = []; ORD = torch.arange(0.125, 64.0001, 0.125)


def say(s=""):
    print(s, flush=True); OUT.append(s)


def bench(fn, n=5, warm=1, sync=False):
    for _ in range(warm):
        fn()
    if sync:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    if sync:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e3


say("=== event rates (events per second, from the level-1 caches) ===")
RATE = {}
for sub in ("rotor", "pump"):
    r = []
    for p in sorted(glob.glob(os.path.join(ROOT, "cache", f"{sub}_l1", "*.npz"))):
        m = load_cache(p)["meta"]; se = np.array(m["sec_events"][:-1] or m["sec_events"], float); r.append(np.median(se)); RATE[(sub, os.path.basename(p)[:-4])] = np.median(se)
    r = np.array(r)
    say(f"{sub}: {len(r)} recordings, median {np.median(r) / 1e6:.2f} M ev/s, range {r.min() / 1e6:.2f} to {r.max() / 1e6:.2f} M ev/s; 8 bytes per raw event -> "
        f"{np.median(r) * 8 / 1e6:.0f} MB/s (max {r.max() * 8 / 1e6:.0f} MB/s)")
say("level-1 patch counts: 2 x 1200 x 10000 uint8 = 24 MB per second of recording (Rotor, 100-us bins); 12 MB per second (Pump, 200-us bins)")

rot = {r.name: r for r in rotor_files()}; names = sorted((n for s, n in RATE if s == "rotor"), key=lambda n: RATE[("rotor", n)])
proc = psutil.Process()
for which, name in (("typical", names[len(names) // 2]), ("highest rate", names[-1])):
    rec = rot[name]; h = parse_header(rec.path); z = load_cache(os.path.join(ROOT, "cache", "rotor_l1", name + ".npz")); meta = z["meta"]
    nps = int(RATE[("rotor", name)]); start = min(4 * nps, max(0, h.n_events - 2 * nps))
    say(f"\n=== {which}: {name}, {nps / 1e6:.2f} M events per second ===")
    def rd():
        return decode(np.asarray(read_raw(rec.path, start, nps)))
    t_read = bench(rd, n=3)
    t, x, y, p = rd(); P = 1200; gw = 40; t = t.astype(np.int64); tb = np.clip((t - t.min()) // 100, 0, 9999)
    pid = (y.astype(np.int64) // 16) * gw + x.astype(np.int64) // 16; ok = pid < P; lin = ((p.astype(np.int64) * P + pid) * 10000 + tb)[ok]
    def bin_cpu():
        return np.minimum(np.bincount(lin, minlength=2 * P * 10000), 255).astype(np.uint8).reshape(2, P, 10000)
    t_bin_cpu = bench(bin_cpu, n=3); c = bin_cpu()
    def bin_gpu():   # audit: includes building the linear index on the CPU and the host-to-device copy
        tb_ = np.clip((t - t.min()) // 100, 0, 9999); pid_ = (y.astype(np.int64) // 16) * gw + x.astype(np.int64) // 16; ok_ = pid_ < P
        lg = torch.from_numpy(((p.astype(np.int64) * P + pid_) * 10000 + tb_)[ok_]).cuda()
        a = torch.zeros(2 * P * 10000, dtype=torch.int32, device="cuda"); a.index_put_((lg,), torch.ones_like(lg, dtype=torch.int32), accumulate=True); return a
    t_bin_gpu = bench(bin_gpu, n=5, sync=True)
    def idx_cpu():
        tb_ = np.clip((t - t.min()) // 100, 0, 9999); pid_ = (y.astype(np.int64) // 16) * gw + x.astype(np.int64) // 16; ok_ = pid_ < P
        return ((p.astype(np.int64) * P + pid_) * 10000 + tb_)[ok_]
    t_bin_cpu = t_bin_cpu + bench(idx_cpu, n=3)
    res = {}
    for dev in ("cuda", "cpu"):
        if dev == "cpu":
            torch.set_num_threads(1)
        sync = dev == "cuda"; ct = torch.from_numpy(c).to(dev).float(); gs = (ct[1] - ct[0]).sum(0); gu = (ct[1] + ct[0]).sum(0)
        # audit: causal mode = coarse search (+-20 %, 0.01 Hz) of every window, then the +-1 % refinement (0.002 Hz)
        def fr():
            estimate_shaft_freq(gs, gu, 100, rec.speed); return estimate_shaft_freq(gs, gu, 100, rec.speed, rel_range=0.01, step_hz=0.002)
        t_fr = bench(fr, n=3, sync=sync)
        if sync:
            torch.cuda.reset_peak_memory_stats()
        t_tok = bench(lambda: window_tokens(c, 100, rec.speed, ORD, device=dev, f_r=rec.speed), n=3, sync=sync)
        ORD_L = ORD[:128]   # light version of 11.5: order bins up to 16 (128 raw bins -> 64 after pooling), all 1200 patches
        t_tok_l = bench(lambda: window_tokens(c, 100, rec.speed, ORD_L, device=dev, f_r=rec.speed), n=3, sync=sync)
        nval = 1200; row = [t_fr, t_tok]
        for O, Pn in ((256, 1200), (64, 1200)):
            m = EvSetNet(4, in_ch=4, n_attr=6, use_rcn=False).to(dev).eval()
            xx = torch.randn(1, Pn, O, 4, device=dev); aa = torch.randn(1, Pn, 6, device=dev); rr = torch.randn(1, Pn, O, 2, device=dev)
            with torch.no_grad():
                row.append(bench(lambda: m(xx, aa, rr), n=10 if sync else 3, sync=sync))
        res[dev] = row + [torch.cuda.max_memory_allocated() / 2 ** 20 if sync else proc.memory_info().rss / 2 ** 20, nval, t_tok_l]
    say(f"read + decode one second of events (CPU): {t_read:.0f} ms;  patch counts: {t_bin_cpu:.0f} ms (CPU, numpy), {t_bin_gpu:.1f} ms (GPU, incl. index building on the CPU and upload)")
    say(f"{'device':14s} {'f_r':>8s} {'tokens':>8s} {'model full':>11s} {'model light':>12s} {'total full':>11s} {'total light':>12s} {'peak mem (MB)':>14s}")
    for dev, binms in (("cuda", t_bin_gpu), ("cpu", t_bin_cpu)):
        r = res[dev]; base = t_read + binms + r[0]
        say(f"{'GPU' if dev == 'cuda' else 'CPU, 1 thread':14s} {r[0]:8.1f} {r[1]:8.1f} {r[2]:11.1f} {r[3]:12.1f} {base + r[1] + r[2]:11.0f} {base + r[6] + r[3]:12.0f} {r[4]:14.0f}   (light tokens {r[6]:.1f})")
    say("(totals in ms per 1-s window: read + decode, patch counts incl. index building and upload, f_r = coarse +-20 % search plus +-1 % refinement, tokens, model; "
        "light version = 64 order bins up to order 16 on all 1200 patches, token stage shortened accordingly)")
m = EvSetNet(4, in_ch=4, n_attr=6, use_rcn=False)
say(f"\nset encoder parameters: {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M;  CPU: {psutil.cpu_count(logical=False)} cores, GPU: {torch.cuda.get_device_name(0)}")
open(os.path.join(ROOT, "outputs", "r4_h1_cost.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
