"""Revision round 1: summaries of P4 (100-Hz notch) and B2 / B3 (equal budget, nested selection).

P4: p4v1_<kind>_s{0,1,2} against r1v1_<kind>_s{0,1,2}: accuracy, healthy recall / in-domain AUROC with the own and the
    sibling-domain reference; share of order bins that the notch neutralises.
B2/B3 (Rotor): accuracy of every method with (a) the first-submission configuration (r1v1_*, seeds 0-4), (b) equal budget
    (30 epochs + mixup, own default learning rate, seeds 0-2), (c) the configuration chosen on the inner validation folds
    (seeds 0-4); task-paired comparison (seed-mean accuracy per task, Wilcoxon signed-rank) of REF-EvSet with the baselines.

usage: python scripts/r1_p4b3_summary.py     -> outputs/r1_p4b3_summary.txt
"""
import glob, json, os
import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(__file__), "..")
NAMES = dict(lovo="Rotor LOVO", cs="Rotor CS", lodo="Rotor LODO", pump_cs="Pump HO-S", pump_lodo="Pump HO-AS", pump_hoset="Pump hold-out setting")
OUT = []


def say(s=""):
    print(s); OUT.append(s)


def load(prefix, seeds):
    """-> {seed: {task: dict}}"""
    res = {}
    for s in seeds:
        d = os.path.join(ROOT, "outputs", f"{prefix}_s{s}")
        fs = sorted(glob.glob(os.path.join(d, "*.json")))
        if not fs:
            continue
        res[s] = {}
        for p in fs:
            a = json.load(open(p)); y = np.array(a["ys"]); dom = np.array(a["domains"]); h = y == 0
            r = dict(acc=float((np.array(a["probs"]).argmax(1) == y).mean()), notch=a.get("notch_frac"))
            for k in ("probs", "probs_swap"):
                if a.get(k) is None or len(a[k]) == 0:
                    continue
                q = np.array(a[k]); ph = 1 - q[:, 0]
                au = [roc_auc_score(~h[dom == d], ph[dom == d]) for d in np.unique(dom) if h[dom == d].any() and (~h[dom == d]).any()]
                r["hrec_" + k] = float((q[h].argmax(1) == 0).mean()); r["auroc_" + k] = float(np.mean(au))
                r["facc_" + k] = float((q[~h].argmax(1) == y[~h]).mean())
            res[s][a["task"]] = r
    return res


def sm(res, key):
    v = [np.mean([t[key] for t in ts.values()]) for ts in res.values()]
    return (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"), len(v))


def taskmean(res, key="acc"):
    tasks = sorted(next(iter(res.values())))
    return {t: float(np.mean([res[s][t][key] for s in res])) for t in tasks}


say("=== P4: order bins within 2.5 Hz of a multiple of 100 Hz neutralised (REF-EvSet, seeds 0-2) ===")
say(f"{'protocol':22s} {'':7s} {'acc (sd)':14s} {'hrec own':8s} {'facc own':8s} | {'hrec swap':9s} {'facc swap':9s} {'auroc swap':10s}")
for k in ("lovo", "cs", "lodo", "pump_cs", "pump_lodo", "pump_hoset"):
    for lab, pre in (("full", f"evset/r1v1_{k}"), ("notch", f"evset/p4v1_{k}")):
        r = load(pre, (0, 1, 2))
        if not r:
            continue
        a = sm(r, "acc")
        say(f"{NAMES[k]:22s} {lab:7s} {a[0]:.3f} ({a[1]:.3f}) {sm(r, 'hrec_probs')[0]:8.3f} {sm(r, 'facc_probs')[0]:8.3f} | "
            f"{sm(r, 'hrec_probs_swap')[0]:9.3f} {sm(r, 'facc_probs_swap')[0]:9.3f} {sm(r, 'auroc_probs_swap')[0]:10.3f}")
    r0, r1 = load(f"evset/r1v1_{k}", (0, 1, 2)), load(f"evset/p4v1_{k}", (0, 1, 2))
    if r0 and r1:
        t0, t1 = taskmean(r0), taskmean(r1)
        say("    per task full -> notch: " + "  ".join(f"{t.split(':')[-1]} {t0[t]:.3f}->{t1[t]:.3f}" for t in t0))

say("\n=== B2 / B3 (Rotor): window accuracy, mean over seeds of the task mean (sd over seeds; n seeds) ===")
sel = json.load(open(os.path.join(ROOT, "outputs", "r1_b3_selection.json")))
METH = [("ev", "REF-EvSet", "evset/r1v1_{k}", ["c4_nomix", "c8_keep1"], "evset/b3o_ev_{c}_{k}"),
        ("snn", "SNN+ref", "baselines/r1v1_snn_ref_{k}", ["lr3e-4_mix"], "baselines/b3o_snn_{c}_{k}"),
        ("evit", "BiFovea-T+ref", "baselines/r1v1_evit_ref_{k}", ["lr1e-3_mix"], "baselines/b3o_evit_{c}_{k}"),
        ("cnn", "CNN+ref", "baselines/r1v1_cnn_ref_{k}", ["lr1e-3_mix"], "baselines/b3o_cnn_{c}_{k}")]
fmt = lambda a: f"{a[0]:.3f} ({a[1]:.3f}; {a[2]})"
SUB, SEL = {}, {}
for k in ("lovo", "cs", "lodo"):
    say(f"\n--- {NAMES[k]}")
    for m, name, sub, b2, pat in METH:
        rs = load(sub.format(k=k), range(5)); SUB[(m, k)] = rs
        best = sel[f"{m}|{k}"]["best"]; sc = sel[f"{m}|{k}"]["scores"]
        rb = rs if (m == "ev" and best == "c1_sub") else load(pat.format(c=best, k=k), range(5)); SEL[(m, k)] = rb
        line = f"{name:14s} first submission {fmt(sm(rs, 'acc'))}"
        for c in b2:
            r = load(pat.format(c=c, k=k), range(3))
            if r:
                line += f" | {c} {fmt(sm(r, 'acc'))}"
        line += f" | selected [{best}; inner val {sc[best]:.3f}, range {min(sc.values()):.3f}-{max(sc.values()):.3f}] {fmt(sm(rb, 'acc'))}"
        say(line)

say("\n--- Rotor mean over the three protocols; task-paired comparison over the 11 tasks (seed-mean accuracy per task)")
for lab, D in (("first submission", SUB), ("selected (nested)", SEL)):
    tm = {m: {t: v for k in ("lovo", "cs", "lodo") for t, v in taskmean(D[(m, k)]).items()} for m, *_ in METH}
    pm = {m: float(np.mean([sm(D[(m, k)], "acc")[0] for k in ("lovo", "cs", "lodo")])) for m, *_ in METH}
    say(f"{lab}: " + "  ".join(f"{n} {pm[m]:.3f}" for m, n, *_ in METH))
    for m, n, *_ in METH[1:]:
        d = np.array([tm["ev"][t] - tm[m][t] for t in tm["ev"]])
        say(f"    REF-EvSet - {n:14s}: mean {d.mean():+.3f}, wins {(d > 0).sum()}/{len(d)}, Wilcoxon p = {wilcoxon(d).pvalue:.3f}")
tm_sub = {t: v for k in ("lovo", "cs", "lodo") for t, v in taskmean(SUB[("ev", k)]).items()}
for m, n, *_ in METH:
    tm = {t: v for k in ("lovo", "cs", "lodo") for t, v in taskmean(SEL[(m, k)]).items()}
    d = np.array([tm_sub[t] - tm[t] for t in tm])
    say(f"    REF-EvSet (first submission) - {n} (selected): mean {d.mean():+.3f}, wins {(d > 0).sum()}/{len(d)}, Wilcoxon p = {wilcoxon(d).pvalue:.3f}")

open(os.path.join(ROOT, "outputs", "r1_p4b3_summary.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
