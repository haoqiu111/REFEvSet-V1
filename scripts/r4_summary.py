"""Revision round 4 summary: grid aggregation with patch dropout, alignment / DANN active with mixing, nested selection
per outer task. Task-level statistics as in r2_summary.py. usage: python scripts/r4_summary.py -> outputs/r4_summary.txt"""
import glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon
ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, os.path.dirname(__file__))
import r4_driver as D  # noqa: E402
OUT = []
def say(s=""):
    print(s); OUT.append(s)
KINDS = ["lovo", "cs", "lodo"]


def task_acc(pattern, seeds=range(10)):
    """-> {task: mean accuracy over seeds}, {seed: mean over tasks}"""
    per, ps = {}, {}
    for s in seeds:
        d = os.path.join(ROOT, "outputs", pattern + f"_s{s}")
        for p in glob.glob(os.path.join(d, "*.json")):
            a = json.load(open(p)); per.setdefault(a["task"], []).append(a["acc"]); ps.setdefault(s, []).append(a["acc"])
    return {t: float(np.mean(v)) for t, v in per.items()}, ps


say("=== (1), (2) Rotor, seeds 0-2: mean accuracy per protocol; dAcc and task-level Wilcoxon p vs the unchanged model ===")
say(f"{'variant':<52}{'LOVO':>7}{'CS':>7}{'LODO':>7}{'mean':>7}{'dAcc':>8}{'p':>7}{'better':>8}")
base = {}
for k in KINDS:
    base.update(task_acc(f"evset/r2_probe_{k}", range(3))[0])
for lab, name in (("REF-EvSet (unchanged)", "r2_probe"), ("grid CNN, no patch dropout (section 11)", "r2_grid"), ("grid CNN, round 4 (25 % of patches kept, no scaling)", "r4_griddrop"),
                  ("grid CNN, 50 % patch dropout, corrected (round 6)", "r6_griddrop"), ("no mixup (seeds 0-2)", "b3o_ev_c4_nomix"), ("no token subsampling (seeds 0-2)", "b3o_ev_c8_keep1"),
                  ("batch size 32, DG terms inactive (old 'alignment' row)", "r2_align"), ("+ prototype alignment, active with mixing", "r4_align"), ("+ DANN, active with mixing", "r4_dann")):
    tk, means = {}, []
    for k in KINDS:
        t, _ = task_acc(f"evset/{name}_{k}", range(3)); tk.update(t); means.append(np.mean(list(t.values())) if t else np.nan)
    if len(tk) < 11:
        say(f"{lab:<52} (incomplete: {len(tk)} tasks)"); continue
    d = np.array([tk[t] - base[t] for t in sorted(base)]); p = wilcoxon(d).pvalue if np.any(d != 0) else np.nan
    say(f"{lab:<52}{means[0]:>7.3f}{means[1]:>7.3f}{means[2]:>7.3f}{np.mean(means):>7.3f}" + ("" if name == "r2_probe" else f"{d.mean():>+8.3f}{p:>7.3f}{(d > 0).sum():>5d}/11"))

say(); say("=== (3) Nested selection per outer task (inner folds of that task only, inner seeds 0-2), outer test seeds 0-4 ===")
SELF = os.environ.get("B3_SEL", "r4_b3_selection.json")   # r6_b3_selection.json: without the 2-s candidate c7_w2 (second audit)
sel = json.load(open(os.path.join(ROOT, "outputs", SELF)))
res = {}
for key, v in sel.items():
    m, k, t = key.split("|"); sub = "evset" if m == "ev" else "baselines"; acc = []
    for s in range(5):
        for d in (D.outer_dir(m, sub, v["best"], k, s), os.path.join(ROOT, "outputs", sub, f"b3p_{m}_{v['best']}_{k}_t{v['ti']}_s{s}")):
            a = [json.load(open(p)) for p in glob.glob(os.path.join(d, "*.json"))]; a = [x for x in a if x["task"] == t]
            if a:
                acc.append(a[0]["acc"]); break
    res.setdefault(m, {})[t] = (float(np.mean(acc)) if acc else np.nan, len(acc), v["best"])
names = dict(ev="REF-EvSet", snn="SNN + ref.", evit="BiFovea-T + ref.", cnn="CNN + ref.")
sub_cfg = {}
for k in KINDS:
    sub_cfg.update(task_acc(f"evset/r1v1_{k}", range(5))[0])
tasks = sorted(res["ev"])
say(f"{'method':<34}{'LOVO':>7}{'CS':>7}{'LODO':>7}{'mean':>7}   REF-EvSet selected minus this: dAcc, p (11 tasks), tasks won")
def prot(d):
    return [np.mean([d[t] for t in tasks if t.startswith(k + ":")]) for k in KINDS]
rows = [("REF-EvSet, selected per task", {t: res["ev"][t][0] for t in tasks}), ("REF-EvSet, submitted configuration", sub_cfg)] + [(names[m] + ", selected per task", {t: res[m][t][0] for t in tasks}) for m in ("snn", "evit", "cnn")]
ref = rows[0][1]
for lab, d in rows:
    pr = prot(d); line = f"{lab:<34}{pr[0]:>7.3f}{pr[1]:>7.3f}{pr[2]:>7.3f}{np.mean(pr):>7.3f}"
    if d is not ref:
        df = np.array([ref[t] - d[t] for t in tasks]); line += f"   {df.mean():+.3f}, p = {wilcoxon(df).pvalue:.3f}, {(df > 0).sum()}/11"
    say(line)
df = np.array([sub_cfg[t] - res["snn"][t][0] for t in tasks]); say(f"REF-EvSet submitted configuration minus SNN + ref. selected: {df.mean():+.3f}, p = {wilcoxon(df).pvalue:.3f}, {(df > 0).sum()}/11")
say(); say("selected configuration per outer task (number of outer seeds found):")
for m in ("ev", "snn", "evit", "cnn"):
    say(f"  {names[m]}: " + "; ".join(f"{t.split(':')[1]} -> {res[m][t][2]} ({res[m][t][1]})" for t in tasks))
say(); say("=== (4) Selected per task vs submitted configuration of the same method (outer seeds 0-4); REF-EvSet vs baselines at their submitted configuration ===")
subm = {"ev": sub_cfg}
for m in ("snn", "evit", "cnn"):
    subm[m] = {}
    for k in KINDS:
        subm[m].update(task_acc(f"baselines/r1v1_{m}_ref_{k}", range(5))[0])
sel_acc = {m: {t: res[m][t][0] for t in tasks} for m in names}
say(f"{'method':<20}{'submitted':>10}{'selected':>10}{'sel-sub':>9}{'p':>7}{'better':>8}")
for m in ("ev", "snn", "evit", "cnn"):
    df = np.array([sel_acc[m][t] - subm[m][t] for t in tasks])
    say(f"{names[m]:<20}{np.mean(prot(subm[m])):>10.3f}{np.mean(prot(sel_acc[m])):>10.3f}{df.mean():>+9.3f}{wilcoxon(df).pvalue:>7.3f}{(df > 0).sum():>5d}/11")
say("REF-EvSet minus baseline; 'better of the two' takes, per task, the higher of the baseline's submitted and selected accuracy (favours the baseline)")
for al, a in (("REF-EvSet selected", sel_acc["ev"]), ("REF-EvSet submitted", subm["ev"])):
    for m in ("snn", "evit", "cnn"):
        for bl, b in (("submitted", subm[m]), ("better of the two", {t: max(subm[m][t], sel_acc[m][t]) for t in tasks})):
            df = np.array([a[t] - b[t] for t in tasks]); say(f"  {al} - {names[m]} ({bl}): {df.mean():+.3f}, p = {wilcoxon(df).pvalue:.3f}, {(df > 0).sum()}/11")
say("inner validation: mean over tasks of best score, margin to the runner-up, and how often each configuration was chosen")
for m in ("ev", "snn", "evit", "cnn"):
    vs = [v for k, v in sel.items() if k.split("|")[0] == m]; sc = [sorted(v["scores"].values(), reverse=True) for v in vs]; cnt = {}
    for v in vs:
        cnt[v["best"]] = cnt.get(v["best"], 0) + 1
    say(f"  {names[m]}: best {np.mean([x[0] for x in sc]):.3f}, margin {np.mean([x[0] - x[1] for x in sc]):.3f}; " + ", ".join(f"{k} x{n}" for k, n in sorted(cnt.items(), key=lambda kv: -kv[1])))
open(os.path.join(ROOT, "outputs", "r4_summary.txt" if SELF == "r4_b3_selection.json" else "r6_b3_summary.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
