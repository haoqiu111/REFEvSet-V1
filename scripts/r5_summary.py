"""Revision round 5 summary: the two columns of the main tables (submitted implementation v1 / strict protocol v2).
Task-level statistics: every task is averaged over seeds first; Wilcoxon over the 11 Rotor tasks (descriptive, the tasks
share 24 recordings); on Pump only sign counts. Standard deviations over seeds use ddof = 1.
usage: python scripts/r5_summary.py -> outputs/r5_summary.txt"""
import glob
import json
import os

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = os.path.join(os.path.dirname(__file__), ".."); OUT = []
RK = ["lovo", "cs", "lodo"]; PK = ["pump_lovo", "pump_cs", "pump_lodo", "pump_hoset"]
PN = dict(lovo="LOVO", cs="CS", lodo="LODO", pump_lovo="HO-A", pump_cs="HO-S", pump_lodo="HO-AS", pump_hoset="HO-setting")
M5 = [("REF-EvSet", "evset/r1{p}_{k}"), ("SNN + ref.", "baselines/r1{p}_snn_ref_{k}"), ("BiFovea-T + ref.", "baselines/r1{p}_evit_ref_{k}"),
      ("CNN + ref.", "baselines/r1{p}_cnn_ref_{k}"), ("EVS-T + ref.", "baselines/r1{p}_evstr_ref_{k}")]


def say(s=""):
    print(s); OUT.append(s)


def load(pat, kinds, swap=False, seeds=range(10)):
    """-> {kind: {seed: {task: acc}}}, {kind: {seed: {task: swap AUROC}}}"""
    A, S = {}, {}
    for k in kinds:
        for s in seeds:
            fs = glob.glob(os.path.join(ROOT, "outputs", pat.format(k=k) + f"_s{s}", "*.json"))
            for p in fs:
                a = json.load(open(p)); A.setdefault(k, {}).setdefault(s, {})[a["task"]] = a["acc"]
                if swap and "probs_swap" in a:
                    y = np.array(a["ys"]); h = y == 0; ph = 1 - np.array(a["probs_swap"])[:, 0]; dom = np.array(a["domains"])
                    au = [roc_auc_score(~h[dom == d], ph[dom == d]) for d in np.unique(dom) if h[dom == d].any() and (~h[dom == d]).any()]
                    S.setdefault(k, {}).setdefault(s, {})[a["task"]] = float(np.mean(au))
    return A, S


def cell(A, k):
    if k not in A:
        return "    n/a      "
    v = [np.mean(list(t.values())) for t in A[k].values()]
    return f"{np.mean(v):.3f}±{np.std(v, ddof=1) if len(v) > 1 else 0:.3f}({len(v)})"


def tmean(A, kinds):
    """-> {task: mean over seeds}"""
    d = {}
    for k in kinds:
        for s in A.get(k, {}).values():
            for t, a in s.items():
                d.setdefault(t, []).append(a)
    return {t: float(np.mean(v)) for t, v in d.items()}


def table(title, kinds, methods, protos=("v1", "v2"), swap=True):
    for p in protos:
        say(); say(f"--- {title}, {'submitted implementation (v1)' if p == 'v1' else 'strict protocol (v2)'}: window accuracy, mean±sd over seeds (number of seeds)")
        say(f"{'method':<18}" + "".join(f"{PN[k]:>16}" for k in kinds) + ("   mean" if len(kinds) == 3 else ""))
        res = {}
        for n, pat in methods:
            A, S = load(pat.format(p=p, k="{k}"), kinds, swap); res[n] = (A, S)
            if not A:
                continue
            mk = [np.mean([np.mean(list(t.values())) for t in A[k].values()]) for k in kinds if k in A]
            say(f"{n:<18}" + "".join(f"{cell(A, k):>16}" for k in kinds) + (f"  {np.mean(mk):.3f}" if len(kinds) == 3 and len(mk) == 3 else ""))
        ref = tmean(res[methods[0][0]][0], kinds)
        for n, _ in methods[1:]:
            b = tmean(res[n][0], kinds); ts = sorted(set(ref) & set(b))
            if not ts:
                continue
            if len(kinds) == 3 and kinds[0] == "lovo":
                d = np.array([ref[t] - b[t] for t in ts]); say(f"  REF-EvSet - {n}: {d.mean():+.3f}, {(d > 0).sum()}/{len(d)} tasks, Wilcoxon p = {wilcoxon(d).pvalue:.3f}")
            else:
                say(f"  REF-EvSet - {n}: " + "; ".join(f"{PN[k]} {np.mean([ref[t] - b[t] for t in ts if t.startswith(k + ':')]):+.3f} ({sum(ref[t] > b[t] for t in ts if t.startswith(k + ':'))}/{sum(t.startswith(k + ':') for t in ts)})" for k in kinds if any(t.startswith(k + ':') for t in ts)))
        if swap:
            say("  other-session reference, per-domain AUROC of P(fault), mean over tasks and seeds:")
            for n, _ in methods:
                S = res[n][1]
                if S:
                    say(f"  {n:<18}" + "".join(f"{np.mean([np.mean(list(t.values())) for t in S[k].values()]) if k in S else float('nan'):>10.3f}" for k in kinds))


say("=== (A) Rotor, Table 3: reference-equipped methods ==="); table("Rotor", RK, M5)
say(); say("=== (B) Pump, Table 4 ==="); table("Pump", PK, M5[:4])
say(); say("=== (C) EVS-T + ref., equal budget (30 epochs + mixup), submitted implementation ===")
for n, pat in (("EVS-T + ref., submitted configuration", "baselines/r1v1_evstr_ref_{k}"), ("EVS-T + ref., 30 epochs + mixup", "baselines/b2_evstr_mix_{k}"), ("REF-EvSet", "evset/r1v1_{k}")):
    A, _ = load(pat, RK, seeds=range(5))
    if A:
        say(f"{n:<40}" + "".join(f"{cell(A, k):>16}" for k in RK) + f"  {np.mean([np.mean([np.mean(list(t.values())) for t in A[k].values()]) for k in RK]):.3f}")
say(); say("=== (D) rows of Table 3 that used 0.5-s windows, with 1-s windows; (E) remaining rows under the strict protocol (three seeds) ===")
say(f"{'row':<44}" + "".join(f"{PN[k]:>16}" for k in RK) + "   mean")
ROWS = [("EF-CNN, 0.5 s (submitted)", "baselines/frames_raw_{k}"), ("EF-CNN, 1 s, v1", "baselines/r5v1_cnn_raw_{k}"), ("EF-CNN, 1 s, v2", "baselines/r5v2_cnn_raw_{k}"),
        ("Vox-CNN, 0.5 s (submitted)", "baselines/voxel_raw_{k}"), ("Vox-CNN, 1 s, v1", "baselines/r5v1_voxel_raw_{k}"), ("Vox-CNN, 1 s, v2", "baselines/r5v2_voxel_raw_{k}"),
        ("EF-CNN + AdaBN-R, v1 (submitted)", "baselines/frames_adabnref_{k}"), ("EF-CNN + AdaBN-R, v2", "baselines/r5v2_tta_{k}_s{s}_adabnref"),
        ("EF-CNN + AdaBN-T, v1 (submitted)", "baselines/frames_adabntest_{k}"), ("EF-CNN + AdaBN-T, v2", "baselines/r5v2_tta_{k}_s{s}_adabntest"),
        ("EF-CNN + TENT, v1 (submitted)", "baselines/frames_tent_{k}"), ("EF-CNN + TENT, v2", "baselines/r5v2_tta_{k}_s{s}_tent")]
for nm in ("snn_raw", "evit_raw", "evstr_raw", "spec_raw", "spec_ref", "ssl_strict", "ssl_relaxed"):
    ROWS += [(f"{nm}, v1 (submitted)", "baselines/" + nm + "_{k}"), (f"{nm}, v2", "baselines/r5v2_" + nm + "_{k}")]
for n, pat in ROWS:
    A = {}
    for k in RK:
        for s in range(3):
            d = os.path.join(ROOT, "outputs", pat.format(k=k, s=s) if "{s}" in pat else pat.format(k=k) + f"_s{s}")
            for p in glob.glob(os.path.join(d, "*.json")):
                a = json.load(open(p)); A.setdefault(k, {}).setdefault(s, {})[a["task"]] = a["acc"]
    if len(A) == 3:
        say(f"{n:<44}" + "".join(f"{cell(A, k):>16}" for k in RK) + f"  {np.mean([np.mean([np.mean(list(t.values())) for t in A[k].values()]) for k in RK]):.3f}")
    else:
        say(f"{n:<44}  (not available)")
say(); say("=== (F) linear rows, 1-s windows (scripts/r5_linear.py): accuracy per protocol ===")
for sub, kinds in (("rotor", RK), ("pump", PK[:3])):
    for p in ("v1", "v2"):
        f = os.path.join(ROOT, "outputs", f"r5_linear_{sub}_{p}.json")
        if not os.path.exists(f):
            continue
        r = json.load(open(f))["results"]
        for ft in sorted({x["feat"] for x in r}):
            for nm in ("healthy-ref", "oracle", "oracle-cb"):
                v = [np.mean([x["acc"] for x in r if x["feat"] == ft and x["norm"] == nm and x["task"].startswith(k + ":")]) for k in kinds]
                say(f"{sub:<6}{p:<4}{ft:<14}{nm:<12}" + "".join(f"{x:>8.3f}" for x in v) + f"{np.mean(v):>8.3f}")
say(); say("=== (G) REF-EvSet against the linear rows, task level (each task averaged over ten seeds) ===")
for sub, kinds, ft in (("rotor", RK, "snr_refratio"), ("pump", PK[:3], "snr_all")):
    for p in ("v1", "v2"):
        f = os.path.join(ROOT, "outputs", f"r5_linear_{sub}_{p}.json")
        if not os.path.exists(f):
            continue
        r = json.load(open(f))["results"]; A, _ = load(f"evset/r1{p}_" + "{k}", kinds); te = tmean(A, kinds)
        for nm in ("healthy-ref", "oracle-cb"):
            L = {x["task"]: x["acc"] for x in r if x["feat"] == ft and x["norm"] == nm}; ts = sorted(set(te) & set(L))
            d = np.array([te[t] - L[t] for t in ts]); per = [np.mean([te[t] - L[t] for t in ts if t.startswith(k + ":")]) for k in kinds]
            pv = f", Wilcoxon p = {wilcoxon(d).pvalue:.3f}" if sub == "rotor" else ""
            say(f"{sub:<6}{p:<4}REF-EvSet - {nm:<12}" + "".join(f"{PN[k]} {x:+.3f}  " for k, x in zip(kinds, per)) + f"all {d.mean():+.3f}, {int((d > 0).sum())}/{len(d)} tasks{pv}")
        lin = {x["task"]: x["acc"] for x in r if x["feat"] == ft and x["norm"] == "healthy-ref"}; orc = {x["task"]: x["acc"] for x in r if x["feat"] == ft and x["norm"] == "oracle-cb"}
        g = [(np.mean([te[t] for t in te if t.startswith(k + ":")]) - np.mean([lin[t] for t in lin if t.startswith(k + ":")])) /
             (np.mean([orc[t] for t in orc if t.startswith(k + ":")]) - np.mean([lin[t] for t in lin if t.startswith(k + ":")])) for k in kinds]
        say(f"{sub:<6}{p:<4}share of the linear-to-oracle gap closed: " + "  ".join(f"{PN[k]} {x:.0%}" for k, x in zip(kinds, g)))
say(); say("=== (H) strict protocol minus submitted implementation, per method, task level (ten seeds each) ===")
for title, kinds, ms in (("Rotor", RK, M5), ("Pump", PK, M5[:4])):
    for n, pat in ms:
        a = tmean(load(pat.replace("{p}", "v1"), kinds)[0], kinds); b = tmean(load(pat.replace("{p}", "v2"), kinds)[0], kinds); ts = sorted(set(a) & set(b))
        d = np.array([b[t] - a[t] for t in ts]); per = [np.mean([b[t] - a[t] for t in ts if t.startswith(k + ":")]) for k in kinds]
        pv = f", Wilcoxon p = {wilcoxon(d).pvalue:.3f}" if title == "Rotor" else ""
        say(f"{title:<6}{n:<18}" + "".join(f"{PN[k]} {x:+.3f}  " for k, x in zip(kinds, per)) + f"all {d.mean():+.3f}, {int((d > 0).sum())}/{len(d)} tasks up{pv}")
open(os.path.join(ROOT, "outputs", "r5_summary.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
