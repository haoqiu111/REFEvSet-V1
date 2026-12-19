"""Revision round 2 (groups C, D, E2, F2, H): summary tables over outputs/evset/r2_* and outputs/baselines/r2_v2v_*.

Every number = mean over seeds 0-2 of the task mean (std over seeds in brackets for accuracy).
hrec = healthy recall with the own-domain reference, hswap = healthy recall with the reference of the sibling speed,
AUROC = in-domain AUROC of 1 - p(healthy). Statistics (same unit as r1_b1_summary.py, revised after the audit of
2026-12-14): the accuracy of a task is first averaged over the seeds; dAcc = mean over tasks of the difference to the
unchanged model (r2_probe_*, same seeds); p = two-sided Wilcoxon signed-rank test over the TASKS (Rotor: 11 tasks, smallest
possible p = 0.001; the tasks share the 24 recordings, so p is descriptive). With fewer than 6 tasks (Pump: 3) no p value
is given, only the number of tasks with a positive difference. sd = sample standard deviation over seeds (ddof = 1).

usage: python scripts/r2_summary.py   -> outputs/r2_summary.txt, outputs/r2_summary.json
"""
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(__file__), "..")
EV = os.path.join(ROOT, "outputs", "evset")
BL = os.path.join(ROOT, "outputs", "baselines")
RC = ["Healthy", "Inner", "Outer", "Ball"]
OUT, J = [], {}


def say(s=""):
    print(s); OUT.append(s)


def met(q, y, dom):
    q = np.asarray(q); h = y == 0; ph = 1 - q[:, 0]
    au = [roc_auc_score(~h[dom == d], ph[dom == d]) for d in np.unique(dom) if h[dom == d].any() and (~h[dom == d]).any()]
    return dict(acc=float((q.argmax(1) == y).mean()), hrec=float((q[h].argmax(1) == 0).mean()) if h.any() else np.nan,
                facc=float((q[~h].argmax(1) == y[~h]).mean()), auroc=float(np.mean(au)) if au else np.nan)


_cache = {}


def runs(tag, base=EV):
    """-> {seed: {task: json}}"""
    if (tag, base) not in _cache:
        r = {}
        for d in sorted(glob.glob(os.path.join(base, tag + "_s[0-9]"))):
            r[int(d[-1])] = {a["task"]: a for a in (json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "*.json"))))}
        _cache[(tag, base)] = r
    return _cache[(tag, base)]


def stats(tag, base=EV):
    """-> dict(acc, sd, hrec, hswap, auroc, auroc_swap, per = {(seed, task): acc})"""
    r = runs(tag, base)
    if not r:
        return None
    rows, per = [], {}
    for s, ts in r.items():
        ms = []
        for t, a in ts.items():
            y = np.array(a["ys"]); dom = np.array(a["domains"]); m = met(a["probs"], y, dom)
            if "probs_swap" in a:
                w = met(a["probs_swap"], y, dom); m["hswap"] = w["hrec"]; m["auroc_swap"] = w["auroc"]
            ms.append(m); per[(s, t)] = m["acc"]
        rows.append({k: float(np.nanmean([m.get(k, np.nan) for m in ms])) for k in ("acc", "hrec", "facc", "auroc", "hswap", "auroc_swap")})
    o = {k: float(np.nanmean([x[k] for x in rows])) for k in rows[0]}
    o["sd"] = float(np.std([x["acc"] for x in rows], ddof=1)) if len(rows) > 1 else 0.0; o["n"] = len(rows)
    tk = sorted({t for _, t in per}); o["per"] = {t: float(np.mean([v for (s, tt), v in per.items() if tt == t])) for t in tk}
    return o


def paired(a, b):
    k = sorted(set(a["per"]) & set(b["per"]))
    d = np.array([a["per"][i] - b["per"][i] for i in k])
    p = wilcoxon(d).pvalue if len(d) > 5 and np.any(d != 0) else np.nan
    return float(d.mean()), float(p), int((d > 0).sum()), len(d)


def variant_table(title, names, kinds, labels):
    say(); say("=" * 150); say(title); say("=" * 150)
    base = {k: stats(f"r2_probe_{k}") for k in kinds}
    head = f"{'variant':<34}" + "".join(f"| {labels[k]:^35}" for k in kinds) + ("| mean acc  dAcc     p     wins" if len(kinds) > 1 else "|  dAcc     p     wins")
    say(head); say(f"{'':<34}" + "".join(f"| {'acc (sd)   hrec  hswap AUROC swapAU':<35}" for k in kinds))
    for lab, name in names:
        st = {k: (base[k] if name is None else stats(f"r2_{name}_{k}")) for k in kinds}
        if any(v is None for v in st.values()):
            say(f"{lab:<34}| (missing)"); continue
        line = f"{lab:<34}"
        for k in kinds:
            s = st[k]; line += f"| {s['acc']:.3f} ({s['sd']:.3f}) {s['hrec']:.3f} {s['hswap']:.3f} {s['auroc']:.3f} {s['auroc_swap']:.3f} "
        allv = dict(per={kk: v for k in kinds for kk, v in st[k]["per"].items()}); allb = dict(per={kk: v for k in kinds for kk, v in base[k]["per"].items()})
        mean = float(np.mean([st[k]["acc"] for k in kinds]))
        if name is None:
            line += f"|  {mean:.3f}" if len(kinds) > 1 else "|"
        else:
            d, p, w, n = paired(allv, allb)
            line += (f"|  {mean:.3f}  " if len(kinds) > 1 else "| ") + f"{d:+.3f}  {p:.3f}  {w}/{n}"
        say(line)
        J.setdefault(title, {})[lab] = {k: {m: st[k][m] for m in ("acc", "sd", "hrec", "hswap", "auroc", "auroc_swap")} for k in kinds}


RL = dict(lovo="Rotor LOVO", cs="Rotor CS", lodo="Rotor LODO")
RK = ["lovo", "cs", "lodo"]
variant_table("C3  How the healthy reference is used (Rotor, v1 protocol, seeds 0-2)", [
    ("REF-EvSet (cat[t, t - ref])", None), ("linear difference asinh(e^t - e^ref)", "lindiff"), ("concat [t, ref] (no subtraction)", "concat"),
    ("z-score (t - ref) / sd_ref", "zscore"), ("log-ratio only (t - ref)", "ratioonly"), ("no reference channel (t only)", "norefch"),
    ("no reference at all", "noref"), ("no whitening (log rate kept)", "nowhiten"), ("self-calibration (E2)", "selfcal")], RK, RL)
variant_table("C4  Aggregation (Rotor)", [("REF-EvSet (ISAB x2 + PMA)", None), ("PMA only (no ISAB)", "pmaonly"), ("DeepSets (mean + max)", "deepsets"),
                                          ("gated-attention MIL", "mil"), ("global spectrum (patch mean) + 1-D CNN", "global"), ("grid CNN aggregation (no patch dropout)", "grid")], RK, RL)
variant_table("C1  Mixing (Rotor)", [("token mix, any pair (submitted)", None), ("partner from another source domain", "mixcross"), ("union of the two sets", "mixunion"),
                                     ("embedding-level mixup", "mixembed"), ("coordinate-consistent subset", "mixcoord")], RK, RL)
variant_table("C2 / D2  Coordinates and viewpoint remedies (Rotor)", [("REF-EvSet", None), ("no (x, y) attributes", "noxy"), ("(x, y) attributes only", "xyonly"),
                                                                    ("reference-normalised coordinates", "xynorm"), ("reference ROI (>= 20 ev / window)", "refroi20")], RK, RL)
variant_table("C2 / D2  Coordinates and viewpoint remedies (Pump HO-A)", [("REF-EvSet", None), ("no (x, y) attributes", "noxy"), ("(x, y) attributes only", "xyonly"),
                                                                        ("reference-normalised coordinates", "xynorm"), ("reference ROI (>= 20 ev / window)", "refroi20")],
              ["pump_lovo"], dict(pump_lovo="Pump HO-A"))
variant_table("C3 / E2  Reference usage on Pump HO-S", [("REF-EvSet", None), ("no reference channel (t only)", "norefch"), ("no reference at all", "noref"),
                                                        ("no whitening", "nowhiten"), ("self-calibration (E2)", "selfcal")], ["pump_cs"], dict(pump_cs="Pump HO-S"))
variant_table("C7  Remaining rows of Table 7 on all three Rotor protocols", [
    ("REF-EvSet (1 s window)", None), ("no attributes", "noattr"), ("grid aggregation (no patch dropout)", "grid"), ("fixed-Hz axis (no order resampling)", "fixhz"),
    ("+ FiLM speed conditioning", "film"), ("+ sub-patch tokens", "subpatch"), ("contrast scale 2.0", "cs2"), ("batch size 32 (alignment loss inactive)", "align"),
    ("0.5 s window", "w05"), ("0.5 s window, FiLM, no mixing", "w05filmnomix"), ("64 orders only (H, light)", "o64")], RK, RL)


# ------------------------------------------------------------------ probes on the unchanged model
def probe_table(title, kinds, field, keys, sub=None):
    say(); say("=" * 150); say(title); say("=" * 150)
    say(f"{'condition':<22}" + "".join(f"| {k:^26}" for k in kinds)); say(f"{'':<22}" + "".join(f"| {'acc    hrec   facc  AUROC':<26}" for k in kinds))
    for key in ["orig"] + keys:
        line = f"{key:<22}"
        for k in kinds:
            rows = []
            for s, ts in runs(f"r2_probe_{k}").items():
                ms = []
                for t, a in ts.items():
                    q = a["probs"] if key == "orig" else (a.get(field) or {}).get(key)
                    if q is not None:
                        ms.append(met(q, np.array(a["ys"]), np.array(a["domains"])))
                if ms:
                    rows.append({m: np.nanmean([x[m] for x in ms]) for m in ms[0]})
            if rows:
                r = {m: float(np.nanmean([x[m] for x in rows])) for m in rows[0]}
                line += f"| {r['acc']:.3f}  {r['hrec']:.3f}  {r['facc']:.3f}  {r['auroc']:.3f} "; J.setdefault(title, {}).setdefault(key, {})[k] = r
            else:
                line += f"| {'-':^26}"
        say(line)


PK = ["lovo", "cs", "lodo", "pump_cs", "pump_lovo"]
probe_table("C2  Test-time coordinate tests (same trained model)", PK, "probe", ["xy_zero", "xy_shift", "xy_shuffle"])
OC = [f"occl_o{i}" for i in range(1, 11)] + ["occl_int", "occl_nonint", "occl_le10", "occl_gt10"]
probe_table("F2  Order occlusion: bins replaced by their reference value", PK, "probe", OC)

say(); say("F2  Rotor per-class recall under occlusion (mean over the three protocols, seeds 0-2)")
say(f"{'condition':<14}" + "".join(f"{c:>9}" for c in RC))
for key in ["orig"] + OC:
    rec = []
    for k in RK:
        for s, ts in runs(f"r2_probe_{k}").items():
            for t, a in ts.items():
                q = np.array(a["probs"] if key == "orig" else a["probe"][key]); y = np.array(a["ys"])
                rec.append([(q[y == c].argmax(1) == c).mean() if (y == c).any() else np.nan for c in range(4)])
    r = np.nanmean(rec, 0); say(f"{key:<14}" + "".join(f"{v:9.3f}" for v in r)); J.setdefault("F2 per-class", {})[key] = r.tolist()

say(); say("=" * 150); say("C5  Reference length at test time (model trained with the 3 s reference). Windows that start before R are dropped;")
say("    'same windows, default ref' = the 3 s default reference evaluated on exactly the same windows."); say("=" * 150)
say(f"{'R (s)':<8}" + "".join(f"| {k:^38}" for k in PK)); say(f"{'':<8}" + "".join(f"| {'acc   hrec  AUROC | default: acc hrec':<38}" for k in PK))
for R in (1, 2, 3, 5, 7, 10):
    line = f"{R:<8}"
    for k in PK:
        rows = []
        for s, ts in runs(f"r2_probe_{k}").items():
            ms = []
            for t, a in ts.items():
                q = a["probe"].get(f"ref_R{R}")
                if q is None:
                    continue
                y = np.array(a["ys"]); dom = np.array(a["domains"]); keep = np.array(a["t_start"]) >= R - 1e-6
                if keep.sum() < 20 or not (y[keep] == 0).any():
                    continue
                m = met(np.array(q)[keep], y[keep], dom[keep]); m0 = met(np.array(a["probs"])[keep], y[keep], dom[keep])
                ms.append((m["acc"], m["hrec"], m["auroc"], m0["acc"], m0["hrec"]))
            if ms:
                rows.append(np.nanmean(ms, 0))
        if rows:
            r = np.nanmean(rows, 0); line += f"| {r[0]:.3f} {r[1]:.3f} {r[2]:.3f} |          {r[3]:.3f} {r[4]:.3f} "; J.setdefault("C5 ref length", {}).setdefault(str(R), {})[k] = r.tolist()
        else:
            line += f"| {'-':^38}"
    say(line)


def pert_table(title, kinds, keys):
    say(); say("=" * 150); say(title); say("=" * 150)
    say(f"{'condition':<20}" + "".join(f"| {k:^44}" for k in kinds)); say(f"{'':<20}" + "".join(f"| {'no registration      | patch-grid registration':<44}" for k in kinds))
    say(f"{'':<20}" + "".join(f"| {'acc   hrec  AUROC   | acc   hrec  AUROC':<44}" for k in kinds))
    for key in keys:
        line = f"{key.split('_', 2)[-1]:<20}"
        for k in kinds:
            pre = "g2_pump_" if k.startswith("pump") else ""
            kk = key if not k.startswith("pump") else key.replace("g2_rotor_", pre)
            out = []
            for field in ("pert", "pert_reg"):
                rows = []
                for s, ts in runs(f"r2_probe_{k}").items():
                    ms = [met(a[field][kk], np.array(a["ys"]), np.array(a["domains"])) for a in ts.values() if kk in (a.get(field) or {})]
                    if ms:
                        rows.append([np.nanmean([m[x] for m in ms]) for x in ("acc", "hrec", "auroc")])
                out.append(np.nanmean(rows, 0) if rows else None)
            if out[0] is None:
                line += f"| {'-':^44}"
            else:
                a, b = out; line += f"| {a[0]:.3f} {a[1]:.3f} {a[2]:.3f}   | " + (f"{b[0]:.3f} {b[1]:.3f} {b[2]:.3f}      " if b is not None else f"{'-':^23}")
                J.setdefault(title, {}).setdefault(key, {})[k] = dict(raw=list(map(float, a)), reg=list(map(float, b)) if b is not None else None)
        say(line)


pert_table("D3  Pose change after the reference segment, and patch-grid re-registration (same trained model)", ["lovo", "cs", "lodo", "pump_cs"],
           ["g2_rotor_ctrl", "g2_rotor_shift1x", "g2_rotor_shift2x", "d3_rotor_sx2", "d3_rotor_sx4", "d3_rotor_sx8", "d3_rotor_rot2", "d3_rotor_sc103"])


# ------------------------------------------------------------------ D1 view-to-view
def v2v(tag, base, views):
    r = runs(tag, base); M = np.full((len(views), len(views)), np.nan); H = M.copy()
    for i, a in enumerate(views):
        for j, b in enumerate(views):
            if a != b:
                v = [met(ts[f"v2v:{a}->{b}"]["probs"], np.array(ts[f"v2v:{a}->{b}"]["ys"]), np.array(ts[f"v2v:{a}->{b}"]["domains"])) for ts in r.values() if f"v2v:{a}->{b}" in ts]
                if v:
                    M[i, j] = np.mean([x["acc"] for x in v]); H[i, j] = np.mean([x["hrec"] for x in v])
    return M, H


say(); say("=" * 150); say("D1  Single-source-view training: rows = training view, columns = test view (accuracy / healthy recall), seeds 0-2"); say("=" * 150)
for sub, views, extra in (("rotor", ["angle1", "angle2", "angle3"], None), ("pump", ["-30", "0", "30"], None)):
    say(f"--- {sub}")
    summ = []
    for lab, tag, base in (("REF-EvSet", f"r2_v2v_{sub}", EV), ("REF-EvSet + normalised coordinates", f"r2_v2vxynorm_{sub}", EV), ("REF-EvSet + reference ROI", f"r2_v2vrefroi20_{sub}", EV),
                           ("SNN + ref.", f"r2_v2v_snn_{sub}", BL), ("BiFovea-T + ref.", f"r2_v2v_evit_{sub}", BL), ("CNN + ref.", f"r2_v2v_cnn_{sub}", BL)):
        M, H = v2v(tag, base, views)
        if np.all(np.isnan(M)):
            say(f"{lab}: (missing)"); continue
        say(f"{lab}"); say(f"{'train / test':<14}" + "".join(f"{v:>16}" for v in views))
        for i, a in enumerate(views):
            say(f"{a:<14}" + "".join(f"{'-':>16}" if i == j else f"{M[i, j]:>9.3f}/{H[i, j]:.3f} " for j in range(len(views))))
        off = M[~np.isnan(M)]; line = f"   mean of the six pairs {off.mean():.3f}, worst {off.min():.3f}"
        if sub == "pump":
            near = np.nanmean([M[0, 1], M[1, 0], M[1, 2], M[2, 1]]); far = np.nanmean([M[0, 2], M[2, 0]]); line += f"; 30 deg apart {near:.3f}, 60 deg apart {far:.3f}"
        say(line); summ.append((lab, float(off.mean()), float(off.min()))); J.setdefault("D1", {}).setdefault(sub, {})[lab] = dict(acc=M.tolist(), hrec=H.tolist())
    say()

open(os.path.join(ROOT, "outputs", "r2_summary.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
json.dump(J, open(os.path.join(ROOT, "outputs", "r2_summary.json"), "w"), indent=1)
