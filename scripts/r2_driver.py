"""Revision round 2 queue (groups C, D, E2, F2, H): one GPU job at a time, submitted implementation (EVSET_PROTOCOL=v1),
seeds 0-2. Log: outputs/r2.log; every finished run leaves a .done marker, so the driver can be restarted.

  D3 caches : pose change after the reference segment on the raw Rotor events (scripts/r1_d3_build.py)
  probe     : main configuration + test-time probes (coordinates, order occlusion, reference length), evaluation on the
              shifted / pose-perturbed caches with and without re-registration
  variants  : C1 mixup, C2 coordinates, C3 reference entry, C4 simpler aggregators, E2 self-calibrated whitening, D2 geometry,
              H light version, C7 remaining rows of Table 7 (all three Rotor protocols)
  D1        : view-to-view matrix, REF-EvSet and the three reference-subtracted baselines, Rotor and Pump
"""
import os, subprocess, sys, time
ROOT = os.path.join(os.path.dirname(__file__), ".."); PY = sys.executable
LOG = open(os.path.join(ROOT, "outputs", "r2.log"), "a", encoding="utf-8")
W1 = "--l2 rotor_l2_w1 --win 1.0"; ROT = W1 + " --epochs 30 --mixup 0.4 --no-rcn"
PUMP = "--subset pump --l2 pump_l2_w1 --win 1.0 --epochs 20 --mixup 0.4 --no-rcn"
SEEDS = (0, 1, 2); RK = ("lovo", "cs", "lodo")


def log(msg):
    print(msg, flush=True); LOG.write(msg + "\n"); LOG.flush()


def run(script, sub, tag, flags):
    out = os.path.join(ROOT, "outputs", sub, tag)
    if os.path.exists(os.path.join(out, ".done")):
        return
    log(f"### {tag} {time.strftime('%m-%d %H:%M:%S')}")
    p = subprocess.Popen([PY, os.path.join(ROOT, "scripts", script), "--tag", tag] + flags.split(), cwd=ROOT, env=dict(os.environ, EVSET_PROTOCOL="v1"),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    tail = []
    for line in p.stdout:
        line = line.rstrip(); tail = (tail + [line])[-15:]
        if line.startswith(("[", "==")) or "Traceback" in line or "Error" in line:
            log(line)
    if p.wait() == 0:
        open(os.path.join(out, ".done"), "w").close()
    else:
        log(f"FAILED {tag}\n" + "\n".join(tail))


def ev(tag, flags):
    run("train_evset.py", "evset", tag, flags)


def bl(tag, flags):
    run("train_sota.py", "baselines", tag, flags)


def rotor_variant(name, flags, base=ROT):
    for s in SEEDS:
        for k in RK:
            ev(f"r2_{name}_{k}_s{s}", f"{base} {flags} --kind {k} --seed {s} --swap_ref speed")
    log(f"VARIANT_DONE {name} {time.strftime('%m-%d %H:%M:%S')}")


def pump_variant(name, flags, kind):
    for s in SEEDS:
        ev(f"r2_{name}_{kind}_s{s}", f"{PUMP} {flags} --kind {kind} --seed {s} --swap_ref setting")


def main():
    log(f"START_R2 {time.strftime('%m-%d %H:%M:%S')}")
    D3 = [("sx2", "--dx 2"), ("sx4", "--dx 4"), ("sx8", "--dx 8"), ("rot2", "--rot 2"), ("sc103", "--scale 1.03")]
    for n, f in D3:
        if not os.path.exists(os.path.join(ROOT, "cache", f"d3_rotor_{n}", ".done")):
            log(f"### build d3_rotor_{n} {time.strftime('%H:%M:%S')}")
            r = subprocess.run([PY, os.path.join(ROOT, "scripts", "r1_d3_build.py"), "--name", n] + f.split(), cwd=ROOT, capture_output=True, text=True)
            log((r.stdout.strip().splitlines() or ["(no output)"])[-1] + (("\n" + r.stderr[-800:]) if r.returncode else ""))
    d3 = [f"d3_rotor_{n}" for n, _ in D3 if os.path.exists(os.path.join(ROOT, "cache", f"d3_rotor_{n}", ".done"))]
    EL = ",".join(["g2_rotor_ctrl", "g2_rotor_shift1x", "g2_rotor_shift2x"] + d3)
    for s in SEEDS:
        for k in RK:
            ev(f"r2_probe_{k}_s{s}", f"{ROT} --kind {k} --seed {s} --swap_ref speed --probe --register --eval_l2 {EL}")
    for s in SEEDS:
        ev(f"r2_probe_pump_cs_s{s}", f"{PUMP} --kind pump_cs --seed {s} --swap_ref setting --probe --register --eval_l2 g2_pump_ctrl,g2_pump_shift1x,g2_pump_shift2x")
        ev(f"r2_probe_pump_lovo_s{s}", f"{PUMP} --kind pump_lovo --seed {s} --swap_ref setting --probe")
    log(f"PROBE_DONE {time.strftime('%m-%d %H:%M:%S')}")
    # C3 reference entry
    for n, f in (("lindiff", "--ref_mode lindiff"), ("concat", "--ref_mode concat"), ("zscore", "--ref_mode zscore"), ("ratioonly", "--ref_mode ratio_only"),
                 ("norefch", "--no-refch"), ("noref", "--no-refch --no-refattr"), ("nowhiten", "--no_whiten")):
        rotor_variant(n, f)
    # C4 simpler aggregators
    for n, f in (("deepsets", "--agg deepsets"), ("mil", "--agg mil"), ("global", "--agg global"), ("pmaonly", "--n_isab 0")):
        rotor_variant(n, f)
    # C1 mixup
    for n, f in (("mixcross", "--mix_pair cross"), ("mixunion", "--mix_mode union"), ("mixembed", "--mix_mode embed"), ("mixcoord", "--mix_mode coord")):
        rotor_variant(n, f)
    # C2 coordinates, D2 geometry (Rotor + Pump hold-out angle)
    for n, f in (("noxy", "--no-xy"), ("xyonly", "--attr_mode xy"), ("xynorm", "--xy_norm"), ("refroi20", "--ref_roi 20")):
        rotor_variant(n, f); pump_variant(n, f, "pump_lovo")
    # D1 view-to-view
    for s in SEEDS:
        ev(f"r2_v2v_rotor_s{s}", f"{ROT} --kind lovo --seed {s} --v2v"); ev(f"r2_v2v_pump_s{s}", f"{PUMP} --kind pump_lovo --seed {s} --v2v")
        for n, f in (("xynorm", "--xy_norm"), ("refroi20", "--ref_roi 20")):
            ev(f"r2_v2v{n}_rotor_s{s}", f"{ROT} {f} --kind lovo --seed {s} --v2v"); ev(f"r2_v2v{n}_pump_s{s}", f"{PUMP} {f} --kind pump_lovo --seed {s} --v2v")
        for m, f in (("snn", "--method snn --norm ref --snn_readout mem --snn_thr 0.5 --lr 3e-4"), ("evit", "--method evit --norm ref"), ("cnn", "--method cnn --norm ref")):
            bl(f"r2_v2v_{m}_rotor_s{s}", f"{f} --kind lovo --seed {s} --v2v"); bl(f"r2_v2v_{m}_pump_s{s}", f"--subset pump {f} --kind pump_lovo --seed {s} --v2v")
    log(f"D1_DONE {time.strftime('%m-%d %H:%M:%S')}")
    # E2, H
    rotor_variant("selfcal", "--self_cal"); pump_variant("selfcal", "--self_cal", "pump_cs")
    rotor_variant("o64", "--max_orders 64")
    for n, f in (("noref", "--no-refch --no-refattr"), ("norefch", "--no-refch"), ("nowhiten", "--no_whiten")):
        pump_variant(n, f, "pump_cs")
    # C7 remaining rows of Table 7
    rotor_variant("noattr", "--no-attr"); rotor_variant("grid", "--agg grid"); rotor_variant("fixhz", "", base="--l2 rotor_l2_w1_fixhz --win 1.0 --epochs 30 --mixup 0.4 --no-rcn")
    rotor_variant("film", "", base=W1 + " --epochs 30 --mixup 0.4"); rotor_variant("subpatch", "--subpatch")
    rotor_variant("cs2", "--contrast_scale 2.0"); rotor_variant("align", "--align 0.1 --bs 32")
    rotor_variant("w05", "", base="--l2 rotor_l2 --win 0.5 --epochs 30 --mixup 0.4 --no-rcn")
    rotor_variant("w05filmnomix", "", base="--l2 rotor_l2 --win 0.5 --epochs 30")
    log(f"ALLDONE_R2 {time.strftime('%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
