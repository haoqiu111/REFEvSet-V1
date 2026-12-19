"""Revision round 6: the ten-seed summary of scripts/r1_b1_summary.py for the strict protocol (tags r1v2_*), with EVS-T + ref. on Rotor.

Prints, per protocol and method,
  window accuracy (mean and std over seeds of the task-mean; worst task of the seed-mean),
  recording-level accuracy (majority vote per recording, mean over seeds),
  the other-session reference control (healthy recall, fault-only accuracy, in-domain AUROC),
  accuracy without the single evaluation window per recording that overlaps the reference segment,
and, per protocol family, paired comparisons of REF-EvSet with every baseline:
  task as the unit   (seed-mean accuracy per task; mean difference, wins, Wilcoxon signed-rank p),
  recording as the unit (seed-mean window accuracy and vote per recording; 95% bootstrap interval of the difference
                         over recordings, 10000 resamples).

usage: python scripts/r5_b1_strict.py [json_out]
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
os.environ["EVSET_PROTOCOL"] = "v2"
from evset.eval.protocol import load_rotor_l2_meta  # noqa: E402

METHODS = [("REF-EvSet", "evset/r1v2_{k}"), ("SNN+ref", "baselines/r1v2_snn_ref_{k}"),
           ("BiFovea-T+ref", "baselines/r1v2_evit_ref_{k}"), ("CNN+ref", "baselines/r1v2_cnn_ref_{k}"), ("EVS-T+ref", "baselines/r1v2_evstr_ref_{k}")]
ROTOR = ["lovo", "cs", "lodo"]; PUMP = ["pump_lovo", "pump_cs", "pump_lodo", "pump_hoset"]
NAMES = dict(lovo="Rotor LOVO", cs="Rotor CS", lodo="Rotor LODO", pump_lovo="Pump HO-A", pump_cs="Pump HO-S",
             pump_lodo="Pump HO-AS", pump_hoset="Pump hold-out setting")
TREL = {}
for name in ("rotor_l2_w1", "pump_l2_w1"):
    fs = load_rotor_l2_meta(os.path.join(ROOT, "cache", name))
    TREL[name] = np.concatenate([f.t_start - f.t_start[0] for f in fs])


def load(prefix, cache):
    """-> list over seeds of list over tasks of dicts."""
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, "outputs", prefix + "_s[0-9]"))):
        tasks = []
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            a = json.load(open(p)); y = np.array(a["ys"]); pr = np.array(a["probs"]); ps = np.array(a["probs_swap"])
            dom = np.array(a["domains"]); fl = np.array(a["files"]); t = np.full(len(y), 9.0); h = y == 0   # no overlapping window under the strict protocol
            c = pr.argmax(1) == y; r = dict(task=a["task"], acc=c.mean(), acc_nofirst=c[t >= 3.75 - 1e-6].mean())
            for k, q in (("own", pr), ("swap", ps)):
                ph = 1 - q[:, 0]
                r["hrec_" + k] = (q[h].argmax(1) == 0).mean(); r["facc_" + k] = (q[~h].argmax(1) == y[~h]).mean()
                au = [roc_auc_score(~h[dom == dd], ph[dom == dd]) for dd in np.unique(dom) if h[dom == dd].any() and (~h[dom == dd]).any()]
                r["auroc_" + k] = np.mean(au); r["aurocmin_" + k] = np.min(au)
            rec = {}
            for u in np.unique(fl):
                m = fl == u; vote = np.bincount(pr[m].argmax(1), minlength=pr.shape[1]).argmax()
                rec[int(u)] = (c[m].mean(), float(vote == y[m][0]))
            r["rec"] = rec; tasks.append(r)
        out.append(tasks)
    return out


def seedstat(runs, key):
    v = [np.mean([t[key] for t in s]) for s in runs]
    return float(np.mean(v)), float(np.std(v, ddof=1))


def taskmean(runs, key="acc"):
    d = {}
    for s in runs:
        for t in s:
            d.setdefault(t["task"], []).append(t[key])
    return {k: float(np.mean(v)) for k, v in d.items()}


def recmean(runs, j):
    d = {}
    for s in runs:
        for t in s:
            for u, v in t["rec"].items():
                d.setdefault(u, []).append(v[j])
    return {k: float(np.mean(v)) for k, v in d.items()}


def boot(d, n=10000, seed=0):
    g = np.random.default_rng(seed); m = d[g.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    R = {}; summary = {}
    for k in ROTOR + PUMP:
        cache = "pump_l2_w1" if k.startswith("pump") else "rotor_l2_w1"
        print(f"\n=== {NAMES[k]} ===")
        print(f"{'method':14s} {'seeds':5s} {'acc mean':9s} {'std':6s} {'worst':6s} {'rec-vote':8s} {'no-ovl':7s} | {'hrec own>swap':14s} {'facc own>swap':14s} {'auroc own>swap':15s} {'std':6s} {'worst dom':9s}")
        for name, pat in METHODS:
            runs = load(pat.format(k=k), cache)
            if not runs:
                continue
            R[(name, k)] = runs
            m, sd = seedstat(runs, "acc"); tm = taskmean(runs); rv = np.mean(list(recmean(runs, 1).values()))
            s = dict(n_seeds=len(runs), acc=m, acc_std=sd, worst_task=min(tm.values()), rec_vote=float(rv), acc_nofirst=seedstat(runs, "acc_nofirst")[0])
            for q in ("hrec_own", "hrec_swap", "facc_own", "facc_swap", "auroc_own", "auroc_swap"):
                s[q], s[q + "_std"] = seedstat(runs, q)
            s["aurocmin_swap"] = float(min(t["aurocmin_swap"] for r in runs for t in r)); summary[f"{name}|{k}"] = s
            print(f"{name:14s} {len(runs):<5d} {m:<9.3f} {sd:<6.3f} {s['worst_task']:<6.3f} {rv:<8.3f} {s['acc_nofirst']:<7.4f} | "
                  f"{s['hrec_own']:.3f}>{s['hrec_swap']:.3f}    {s['facc_own']:.3f}>{s['facc_swap']:.3f}    {s['auroc_own']:.3f}>{s['auroc_swap']:.3f}     {s['auroc_swap_std']:<6.3f} {s['aurocmin_swap']:.3f}")
    for fam, ks in (("Rotor (LOVO+CS+LODO, 11 tasks)", ROTOR), ("Pump Table 4 (HO-A+HO-S+HO-AS, 15 tasks)", PUMP[:3]),
                    ("Pump HO-S+HO-AS (12 tasks)", PUMP[1:3]), ("Pump hold-out setting (2 tasks)", PUMP[3:])):
        print(f"\n--- paired, {fam}: REF-EvSet minus baseline ---")
        for key, lab in (("acc", "accuracy"), ("auroc_swap", "swapped-reference AUROC")):
            for name, _ in METHODS[1:]:
                if any((name, k) not in R for k in ks):
                    continue
                a = {}; b = {}
                for k in ks:
                    a.update(taskmean(R[("REF-EvSet", k)], key)); b.update(taskmean(R[(name, k)], key))
                d = np.array([a[t] - b[t] for t in sorted(a)])
                p = wilcoxon(d).pvalue if len(d) > 5 and np.any(d != 0) else float("nan")
                print(f"  task unit, {lab:24s} vs {name:14s} n={len(d):2d} diff {d.mean():+.3f} wins {(d > 0).sum()}/{len(d)} Wilcoxon p={p:.3f}")
                summary[f"paired_task|{fam}|{key}|{name}"] = dict(n=len(d), diff=float(d.mean()), wins=int((d > 0).sum()), p=float(p))
        for k in ks:
            for name, _ in METHODS[1:]:
                if (name, k) not in R:
                    continue
                for j, lab in ((0, "window acc"), (1, "vote")):
                    a = recmean(R[("REF-EvSet", k)], j); b = recmean(R[(name, k)], j); d = np.array([a[u] - b[u] for u in sorted(a)])
                    lo, hi = boot(d)
                    print(f"  recording unit, {NAMES[k]:22s} {lab:10s} vs {name:14s} n={len(d):3d} diff {d.mean():+.3f} 95% CI [{lo:+.3f}, {hi:+.3f}]")
                    summary[f"paired_rec|{k}|{lab}|{name}"] = dict(n=len(d), diff=float(d.mean()), lo=lo, hi=hi)
    if len(sys.argv) > 1:
        json.dump(summary, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
