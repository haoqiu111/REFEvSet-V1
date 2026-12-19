"""Revision round 6, strict protocol (v2): summary of the queue  r6_driver.py strict18 table9 d1.

(1) Table 8: the 18 core ablation variants r6v2_<name>_{lovo,cs,lodo}_s{0,1,2} against the unchanged model r1v2_* (seeds 0-2).
(2) Table 9: recording conditions changed after the reference (keys of the 'pert' dict), REF-EvSet and three baselines.
(3) Single source viewpoint (all ordered pairs), Rotor and Pump, REF-EvSet and three baselines.

Statistics as in r2_summary.py: the accuracy of a task is averaged over the seeds; dAcc = mean over the 11 Rotor tasks of the
difference to the unchanged model; p = two-sided Wilcoxon signed-rank test over the tasks (descriptive); sd = sample standard
deviation over seeds of the family mean. Healthy class = label 0; hrec = healthy recall with the own reference (argmax),
hswap = healthy recall with the reference of the sibling speed.

usage: python scripts/r6_summary_strict.py   -> outputs/r6_strict_summary.txt, outputs/r6_strict_summary.json
"""
import glob
import json
import os
import re

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.join(os.path.dirname(__file__), "..")
EV = os.path.join(ROOT, "outputs", "evset"); BL = os.path.join(ROOT, "outputs", "baselines")
KINDS = ["lovo", "cs", "lodo"]
OUT, J = [], {}


def say(s=""):
    print(s); OUT.append(s)


def met(q, y):
    q = np.asarray(q); h = y == 0
    return dict(acc=float((q.argmax(1) == y).mean()), hrec=float((q[h].argmax(1) == 0).mean()) if h.any() else np.nan,
                facc=float((q[~h].argmax(1) == y[~h]).mean()))


_c = {}


def runs(tag, base=EV, seeds=range(3)):
    """-> {seed: {task: json}}"""
    key = (tag, base, tuple(seeds))
    if key not in _c:
        r = {}
        for s in seeds:
            d = os.path.join(base, f"{tag}_s{s}")
            ts = {a["task"]: a for a in (json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "*.json"))))}
            if ts:
                r[s] = ts
        _c[key] = r
    return _c[key]


def fam(tag, base=EV, field=None, cond=None):
    """one protocol family -> dict(acc, sd, hrec, hswap, n_seeds, per = {task: mean acc over seeds}); field/cond: perturbed probabilities"""
    r = runs(tag, base)
    if not r:
        return None
    rows, per = [], {}
    for s, ts in r.items():
        ms = []
        for t, a in ts.items():
            y = np.array(a["ys"])
            if field is None:
                q = a["probs"]
            else:
                d = {re.sub(r"^g2_(rotor|pump)_", "", k): v for k, v in (a.get(field) or {}).items()}
                if cond not in d:
                    return None
                q = d[cond]
            m = met(q, y)
            m["hswap"] = met(a["probs_swap"], y)["hrec"] if (field is None and "probs_swap" in a) else np.nan
            ms.append(m); per.setdefault(t, []).append(m["acc"])
        rows.append({k: float(np.nanmean([m[k] for m in ms])) if not all(np.isnan(m[k]) for m in ms) else np.nan for k in ("acc", "hrec", "facc", "hswap")})
    o = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
    o["sd"] = float(np.std([x["acc"] for x in rows], ddof=1)) if len(rows) > 1 else 0.0
    o["n"] = len(rows); o["per"] = {t: float(np.mean(v)) for t, v in per.items()}; o["ntask"] = {t: len(v) for t, v in per.items()}
    return o


def paired(a, b):
    k = sorted(set(a) & set(b)); d = np.array([a[i] - b[i] for i in k])
    p = wilcoxon(d).pvalue if len(d) > 5 and np.any(d != 0) else np.nan
    return float(d.mean()), float(p), int((d > 0).sum()), len(d)


# ------------------------------------------------------------------ (1) Table 8
ROWS = [("REF-EvSet, unchanged (r1v2, seeds 0-2)", None),
        ("REF-EvSet, unchanged, second set of runs (r6v2_g2)", "g2"),
        ("Linear difference", "lindiff"), ("Concatenation [t, ref], no subtraction", "concat"), ("z-score against the reference windows", "zscore"),
        ("Log ratio only", "ratioonly"), ("No reference at all", "noref"), ("No whitening (log event rate kept)", "nowhiten"),
        ("PMA only", "pmaonly"), ("Gated-attention pooling", "mil"), ("DeepSets (mean and max)", "deepsets"),
        ("Patch-averaged spectrum, 1-D CNN", "global"), ("Grid CNN, 50% patch dropout", "griddrop"),
        ("No mixup", "nomix"), ("No token subsampling", "keep1"), ("No (x, y)", "noxy"),
        ("Fixed frequency axis", "fixhz"), ("64 order bins", "o64"),
        ("+ prototype alignment, loss active", "align"), ("+ DANN, loss active", "dann"),
        ("Patches with >= 20 events only (r6v2_g2m20)", "g2m20")]

say("=" * 160)
say("(1) Table 8 under the strict protocol: Rotor, seeds 0-2. acc (sd over seeds) / healthy recall own reference / healthy recall sibling-speed reference")
say("=" * 160)
base = {k: fam(f"r1v2_{k}") for k in KINDS}; bper = {t: v for k in KINDS for t, v in base[k]["per"].items()}
say(f"{'variant':<52}" + "".join(f"| {k.upper():^31}" for k in KINDS) + "|  mean    dAcc      p    higher  hrec  hswap")
T8 = {}
for lab, name in ROWS:
    st = base if name is None else {k: fam(f"r6v2_{name}_{k}") for k in KINDS}
    if any(v is None for v in st.values()):
        say(f"{lab:<52}| (missing)"); continue
    nt = sum(len(st[k]["per"]) for k in KINDS); ns = {v for k in KINDS for v in st[k]["ntask"].values()}
    line = f"{lab:<52}" + "".join(f"| {st[k]['acc']:.3f} ({st[k]['sd']:.3f}) {st[k]['hrec']:.3f} {st[k]['hswap']:.3f}   " for k in KINDS)
    mean = float(np.mean([st[k]["acc"] for k in KINDS])); hrec = float(np.mean([st[k]["hrec"] for k in KINDS])); hsw = float(np.nanmean([st[k]["hswap"] for k in KINDS])) if not all(np.isnan(st[k]["hswap"]) for k in KINDS) else np.nan
    per = {t: v for k in KINDS for t, v in st[k]["per"].items()}
    T8[lab] = dict(name=name, fam={k: st[k]["acc"] for k in KINDS}, sd={k: st[k]["sd"] for k in KINDS}, hrec_fam={k: st[k]["hrec"] for k in KINDS}, mean=mean, hrec=hrec, hswap=hsw, per=per)
    if name is None:
        line += f"|  {mean:.3f}                           {hrec:.3f} {hsw:.3f}"
    else:
        d, p, w, n = paired(per, bper); T8[lab].update(d=d, p=p, wins=w, n=n)
        line += f"|  {mean:.3f}  {d:+.3f}  {p:.4f}  {w:>2d}/{n}   {hrec:.3f} {hsw:.3f}"
    say(line + ("" if (nt == 11 and ns == {3}) else f"   !! tasks {nt}, seeds per task {sorted(ns)}"))
J["table8"] = T8

say(); say("Pairwise comparisons between variants (dAcc of first minus second over the 11 tasks, Wilcoxon p, tasks higher)")
name2lab = {n: l for l, n in ROWS}
for a, b in (("pmaonly", "mil"), ("pmaonly", "deepsets"), ("mil", "deepsets"), ("griddrop", "global"), ("concat", "ratioonly"), ("lindiff", "zscore"), ("g2", None), ("g2m20", "g2")):
    pa = T8[name2lab[a]]["per"]; pb = bper if b is None else T8[name2lab[b]]["per"]; d, p, w, n = paired(pa, pb)
    say(f"   {a:<10} - {str(b or 'unchanged'):<10} {d:+.3f}  p = {p:.4f}  {w}/{n}")

say(); say("Per-task accuracy (mean over seeds 0-2)")
tasks = sorted(bper); say(f"{'variant':<14}" + "".join(f"{t.replace('angle', 'a'):>14}" for t in tasks))
for lab, name in ROWS:
    if lab in T8:
        say(f"{str(name or 'unchanged'):<14}" + "".join(f"{T8[lab]['per'][t]:>14.3f}" for t in tasks))

# ------------------------------------------------------------------ (2) Table 9
COND = [("orig", "None"), ("ctrl", "Control (tokens rebuilt without perturbation)"), ("thin70", "70% of the events kept"), ("thin50", "50% of the events kept"),
        ("flick60", "Flicker at 100 Hz, depth 60%"), ("noise0p2", "Background noise, 0.2 Hz per patch and polarity"), ("noise1", "Background noise, 1 Hz"),
        ("noise5", "Background noise, 5 Hz"), ("noise20", "Background noise, 20 Hz"), ("shift1x", "Shift by one patch (16 px) in x")]
METH = [("REF-EvSet", "r6v2_g2_{k}", EV), ("REF-EvSet, patches with >= 20 events", "r6v2_g2m20_{k}", EV), ("SNN + ref.", "r6v2_g2_snn_ref_{k}", BL),
        ("BiFovea-T + ref.", "r6v2_g2_evit_ref_{k}", BL), ("EF-CNN + ref.", "r6v2_g2_cnn_ref_{k}", BL)]
say(); say("=" * 160)
say("(2) Table 9 under the strict protocol: conditions changed after the reference, Rotor, seeds 0-2: accuracy / healthy recall / accuracy on the fault windows")
say("=" * 160)
T9 = {}
for scope in KINDS + ["mean"]:
    say(f"--- {'mean of the three families' if scope == 'mean' else 'Rotor ' + scope.upper()}")
    say(f"{'condition':<48}" + "".join(f"| {m:^36}" for m, _, _ in METH))
    for c, clab in COND:
        line = f"{clab:<48}"
        for m, pat, b in METH:
            if scope == "mean":
                v = [T9.get((k, c, m)) for k in KINDS]
                o = None if any(x is None for x in v) else {q: float(np.mean([x[q] for x in v])) for q in ("acc", "hrec", "facc")}
            else:
                f = fam(pat.format(k=scope), b) if c == "orig" else fam(pat.format(k=scope), b, "pert", c)
                o = None if f is None else {q: f[q] for q in ("acc", "hrec", "facc")}
            T9[(scope, c, m)] = o
            line += f"| {'-':^36}" if o is None else f"| {o['acc']:.3f} / {o['hrec']:.3f} / {o['facc']:.3f}             "
        say(line)
J["table9"] = {f"{s}|{c}|{m}": v for (s, c, m), v in T9.items()}

# ------------------------------------------------------------------ (3) single source viewpoint
say(); say("=" * 160)
say("(3) Single source viewpoint under the strict protocol: rows = training viewpoint, columns = test viewpoint (accuracy / healthy recall), seeds 0-2")
say("=" * 160)
V = {}
for sub, views in (("rotor", ["angle1", "angle2", "angle3"]), ("pump", ["-30", "0", "30"])):
    say(f"--- {sub}  (viewpoints {views}; the middle one is the central viewpoint)")
    for lab, tag, b in (("REF-EvSet", f"r6v2_v2v_{sub}", EV), ("SNN + ref.", f"r6v2_v2v_snn_{sub}", BL), ("BiFovea-T + ref.", f"r6v2_v2v_evit_{sub}", BL), ("EF-CNN + ref.", f"r6v2_v2v_cnn_{sub}", BL)):
        r = runs(tag, b); M = np.full((3, 3), np.nan); H = M.copy(); S = {s: [] for s in r}
        for i, a in enumerate(views):
            for j, c in enumerate(views):
                if i != j:
                    v = {s: met(ts[f"v2v:{a}->{c}"]["probs"], np.array(ts[f"v2v:{a}->{c}"]["ys"])) for s, ts in r.items() if f"v2v:{a}->{c}" in ts}
                    M[i, j] = np.mean([x["acc"] for x in v.values()]); H[i, j] = np.mean([x["hrec"] for x in v.values()])
                    for s, x in v.items():
                        S[s].append(x["acc"])
        say(f"{lab}  (seeds {sorted(r)})"); say(f"{'train / test':<14}" + "".join(f"{v:>16}" for v in views))
        for i, a in enumerate(views):
            say(f"{a:<14}" + "".join(f"{'-':>16}" if i == j else f"{M[i, j]:>9.3f}/{H[i, j]:.3f} " for j in range(3)))
        off = M[~np.isnan(M)]; near = np.mean([M[0, 1], M[1, 0], M[1, 2], M[2, 1]]); far = np.mean([M[0, 2], M[2, 0]])
        sd = np.std([np.mean(v) for v in S.values()], ddof=1)
        say(f"   mean of the six pairs {off.mean():.3f} (sd over seeds {sd:.3f}), worst {off.min():.3f}; 30 deg apart {near:.3f}, 60 deg apart {far:.3f}; healthy recall mean {np.nanmean(H):.3f}, lowest {np.nanmin(H):.3f}")
        V[f"{sub}|{lab}"] = dict(acc=M.tolist(), hrec=H.tolist(), mean=float(off.mean()), worst=float(off.min()), near=float(near), far=float(far), sd=float(sd), hrec_mean=float(np.nanmean(H)), hrec_min=float(np.nanmin(H)))
    say()
J["v2v"] = V

open(os.path.join(ROOT, "outputs", "r6_strict_summary.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
json.dump(J, open(os.path.join(ROOT, "outputs", "r6_strict_summary.json"), "w"), indent=1)
