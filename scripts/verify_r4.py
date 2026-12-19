"""Verification script of the revised manuscript (R4): recomputes the entries of the result tables that come from training
runs from the stored per-run outputs (outputs/evset, outputs/baselines, outputs/r5_linear_*.json) and compares them with the
tables as printed in the paper (paper/tables_r4.md, an export of Tables 3, 4, 5, 8 and 9 of the manuscript).

Covered:  Table 3, strict-protocol panel (all rows except FM-LR)          Table 8 (all rows and columns of the strict protocol)
          Table 4, strict-protocol panel (all rows)                        Table 9 (all cells)
          Table 5 (healthy recall and fault-class accuracy, own and other reference; mean AUROC with the other reference)
          numbers quoted in the text of Sections 4.5 and 4.6 (single source viewpoint, reference dependence of the ablations,
          Holm-adjusted p-values, (x, y) ablation on the held-out angle of Pump)
Not covered: the submitted-implementation panels (they repeat the numbers of the submitted manuscript; scripts/verify_results.py
          checks those against paper/RESULTS_v0.md), Tables 6, 7 and 10 and the supplementary tables (each names its generating
          script and output file in the supplement).

A printed value passes when the recomputed value rounds to it (tolerance: half a unit of the last printed digit).
Retraining does not reproduce the stored outputs exactly (non-deterministic GPU operations); this script works on the stored outputs.

usage: python scripts/verify_r4.py   -> outputs/verify_r4.txt, exit code 1 if any check fails
"""
import glob, json, os, re, sys
import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..")); O = os.path.join(ROOT, "outputs")
RK = ["lovo", "cs", "lodo"]; PK = ["pump_lovo", "pump_cs", "pump_lodo", "pump_hoset"]
checks, skipped, OUT = [], [], []
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def say(s=""):
    print(s); OUT.append(s)


def num(txt):
    """'0.745 ± 0.019' -> [(0.745, 3), (0.019, 3)]; signs in unicode; returns (value, printed decimals) pairs"""
    txt = txt.replace("−", "-").replace("–", "-").replace("**", "")
    return [(float(m), len(m.split(".")[1]) if "." in m else 0) for m in re.findall(r"[-+]?\d+\.\d+|[-+]?\d+", txt)]


def chk(sec, name, got, printed, dec):
    ok = got is not None and np.isfinite(got) and abs(got - printed) <= 0.5 * 10 ** (-dec) + 1e-6
    checks.append((sec, name, got, printed, ok))


def tables(path):
    """-> {caption number: [rows of cells]} for markdown tables that follow a line starting with '**Table n'"""
    T, cur = {}, None
    for ln in open(path, encoding="utf-8").read().split("\n"):
        m = re.match(r"\*\*Table (\d+)", ln)
        if m:
            cur = int(m.group(1)); T[cur] = []; continue
        if cur is not None and ln.startswith("|") and not ln.startswith("|---"):
            T[cur].append([c.strip() for c in ln.strip().strip("|").split("|")])
    return T


_c = {}


def runs(pat, seeds):
    """pat with {s} or without (then _s{s} is appended) -> {seed: {task: json}}"""
    key = (pat, tuple(seeds))
    if key not in _c:
        r = {}
        for s in seeds:
            d = os.path.join(O, pat.format(s=s) if "{s}" in pat else f"{pat}_s{s}")
            ts = {}
            for p in sorted(glob.glob(os.path.join(d, "*.json"))):
                with open(p) as fh:
                    a = json.load(fh)
                ts[a["task"]] = a
            if ts:
                r[s] = ts
        _c[key] = r
    return _c[key]


def met(q, y):
    q = np.asarray(q); h = y == 0
    return dict(acc=float((q.argmax(1) == y).mean()), hrec=float((q[h].argmax(1) == 0).mean()) if h.any() else np.nan, facc=float((q[~h].argmax(1) == y[~h]).mean()))


def fam_acc(pat, seeds):
    """mean and sample sd over seeds of the task-averaged stored accuracy; per-task means over seeds"""
    r = runs(pat, seeds)
    if not r:
        return None
    v = [np.mean([a["acc"] for a in ts.values()]) for ts in r.values()]; per = {}
    for ts in r.values():
        for t, a in ts.items():
            per.setdefault(t, []).append(a["acc"])
    return dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, n=len(v), per={t: float(np.mean(x)) for t, x in per.items()})


def fam_probs(pat, seeds, field="probs", cond=None):
    """accuracy / healthy recall / fault-window accuracy from stored probabilities, tasks averaged within a seed, then seeds"""
    r = runs(pat, seeds); rows = []
    for ts in r.values():
        ms = []
        for a in ts.values():
            y = np.array(a["ys"])
            if cond is None:
                q = a.get(field)
            else:
                q = {re.sub(r"^g2_(rotor|pump)_", "", k): v for k, v in (a.get("pert") or {}).items()}.get(cond)
            if q is None:
                return None
            ms.append(met(q, y))
        rows.append({k: float(np.nanmean([m[k] for m in ms])) for k in ("acc", "hrec", "facc")})
    return {k: float(np.mean([x[k] for x in rows])) for k in rows[0]} if rows else None


def linear(sub, feat, norm, kinds):
    r = []
    for f in (f"r5_linear_{sub}_v2.json", f"r5_linear_{sub}_v2_hoset.json"):
        if os.path.exists(os.path.join(O, f)):
            with open(os.path.join(O, f)) as fh:
                r += json.load(fh)["results"]
    out = []
    for k in kinds:
        a = [x["acc"] for x in r if x["feat"] == feat and x["norm"] == norm and x["task"].startswith(k + ":")]; out.append(float(np.mean(a)) if a else float("nan"))
    return out


T = tables(os.path.join(ROOT, "paper", "tables_r4.md"))

# ------------------------------------------------------------------ Table 3, strict panel
B = "baselines/"
T3 = {"EF-CNN [4]": (B + "r5v2_cnn_raw_{k}", 3), "EF-CNN + ref.": (B + "r1v2_cnn_ref_{k}", 10), "EF-CNN + AdaBN-R [10]": (B + "r5v2_tta_{k}_s{s}_adabnref", 3),
      "EF-CNN + AdaBN-T [10]": (B + "r5v2_tta_{k}_s{s}_adabntest", 3), "EF-CNN + TENT [11]": (B + "r5v2_tta_{k}_s{s}_tent", 3), "Vox-CNN": (B + "r5v2_voxel_raw_{k}", 3),
      "SNN [12, 13]": (B + "r5v2_snn_raw_{k}", 3), "SNN + ref.": (B + "r1v2_snn_ref_{k}", 10), "Spec-CNN [15]": (B + "r5v2_spec_raw_{k}", 3), "Spec-CNN + ref.": (B + "r5v2_spec_ref_{k}", 3),
      "BiFovea-T [5]": (B + "r5v2_evit_raw_{k}", 3), "BiFovea-T + ref.": (B + "r1v2_evit_ref_{k}", 10), "EVS-T [14]": (B + "r5v2_evstr_raw_{k}", 3), "EVS-T + ref.": (B + "r1v2_evstr_ref_{k}", 10),
      "SSL-CS [9], healthy-only": (B + "r5v2_ssl_strict_{k}", 3), "SSL-CS [9], with target faults": (B + "r5v2_ssl_relaxed_{k}", 3), "REF-EvSet": ("evset/r1v2_{k}", 10)}
for row in T[3][1:]:
    lab = row[0]
    if lab in ("Linear", "Linear oracle"):
        v = linear("rotor", "snr_refratio", "healthy-ref" if lab == "Linear" else "oracle-cb", RK)
        for k, x, cell in zip(RK, v, row[7:10]):
            chk("Table 3", f"{lab} {k}", x, *num(cell)[0])
        chk("Table 3", f"{lab} mean", float(np.mean(v)), *num(row[10])[0]); continue
    if lab not in T3:
        skipped.append(f"Table 3: row '{lab}'"); continue
    pat, n = T3[lab]; ms = []
    for k, cell in zip(RK, row[7:10]):
        f = fam_acc(pat.replace("{k}", k), range(n)); p = num(cell)
        chk("Table 3", f"{lab} {k} mean", f and f["mean"], *p[0]); chk("Table 3", f"{lab} {k} sd", f and f["sd"], *p[1]); chk("Table 3", f"{lab} {k} seeds", f and f["n"], n, 0); ms.append(f["mean"] if f else np.nan)
    chk("Table 3", f"{lab} mean", float(np.mean(ms)), *num(row[10])[0])

# ------------------------------------------------------------------ Table 4, strict panel
T4 = {"EF-CNN + ref. [4]": B + "r1v2_cnn_ref_{k}", "SNN + ref. [12, 13]": B + "r1v2_snn_ref_{k}", "BiFovea-T + ref. [5]": B + "r1v2_evit_ref_{k}", "REF-EvSet": "evset/r1v2_{k}"}
for row in T[4][1:]:
    lab = row[0]
    if lab in ("Linear", "Linear oracle"):
        v = linear("pump", "snr_all", "healthy-ref" if lab == "Linear" else "oracle-cb", PK)
        for k, x, cell in zip(PK, v, row[4:8]):
            if np.isfinite(x):
                chk("Table 4", f"{lab} {k}", x, *num(cell)[0])
            else:
                skipped.append(f"Table 4: {lab} {k} (not in r5_linear_pump_v2.json)")
        continue
    if lab.startswith("Harmonic features + LR"):
        with open(os.path.join(O, "r6_harm_lr_pump_v2.json")) as fh:
            hr = json.load(fh)["results"]
        for k, cell in zip(PK, row[4:8]):
            chk("Table 4", f"{lab} {k}", float(np.mean([x["acc"] for x in hr if x["kind"] == k])), *num(cell)[0])
        continue
    if lab not in T4:
        skipped.append(f"Table 4: row '{lab}'"); continue
    for k, cell in zip(PK, row[4:8]):
        f = fam_acc(T4[lab].replace("{k}", k), range(10)); p = num(cell)
        chk("Table 4", f"{lab} {k} mean", f and f["mean"], *p[0]); chk("Table 4", f"{lab} {k} sd", f and f["sd"], *p[1]); chk("Table 4", f"{lab} {k} seeds", f and f["n"], 10, 0)

# ------------------------------------------------------------------ Table 5 (other-session reference)
M5 = {"REF-EvSet": "evset/r1v2_{k}", "SNN + ref.": B + "r1v2_snn_ref_{k}", "BiFovea-T + ref.": B + "r1v2_evit_ref_{k}", "EVS-T + ref.": B + "r1v2_evstr_ref_{k}", "EF-CNN + ref.": B + "r1v2_cnn_ref_{k}"}
P5 = {"Rotor LOVO": "lovo", "Rotor CS": "cs", "Rotor LODO": "lodo", "Pump HO-A": "pump_lovo", "Pump HO-S": "pump_cs", "Pump HO-AS": "pump_lodo", "Pump HO-D": "pump_hoset"}
cur = None
for row in T.get(5, [])[1:]:
    cur = row[0] or cur
    if cur not in P5 or row[1] not in M5:
        skipped.append(f"Table 5: row '{cur} / {row[1]}'"); continue
    pat = M5[row[1]].replace("{k}", P5[cur]); own = fam_probs(pat, range(10)); oth = fam_probs(pat, range(10), "probs_swap")
    if own is None or oth is None:
        skipped.append(f"Table 5: {cur} / {row[1]} (no stored probabilities with the other reference)"); continue
    a, b = num(row[2]), num(row[3])
    chk("Table 5", f"{cur} {row[1]} healthy recall own", own["hrec"], *a[0]); chk("Table 5", f"{cur} {row[1]} healthy recall other", oth["hrec"], *a[1])
    chk("Table 5", f"{cur} {row[1]} fault accuracy own", own["facc"], *b[0]); chk("Table 5", f"{cur} {row[1]} fault accuracy other", oth["facc"], *b[1])
    au = []
    for ts in runs(pat, range(10)).values():
        x = []
        for r_ in ts.values():
            y = np.array(r_["ys"]); h = y == 0; ph = 1 - np.array(r_["probs_swap"])[:, 0]; dom = np.array(r_["domains"])
            x.append(np.mean([roc_auc_score(~h[dom == d], ph[dom == d]) for d in np.unique(dom) if h[dom == d].any() and (~h[dom == d]).any()]))
        au.append(np.mean(x))
    chk("Table 5", f"{cur} {row[1]} AUROC other, mean", float(np.mean(au)), *num(row[4])[0])

# ------------------------------------------------------------------ Table 8
T8 = {"Linear difference": "lindiff", "Concatenation [t, ref], no subtraction": "concat", "z-score against the reference windows": "zscore", "Log ratio only": "ratioonly",
      "No reference at all": "noref", "No whitening (log event rate kept)": "nowhiten", "PMA only": "pmaonly", "Gated-attention pooling": "mil", "DeepSets (mean and max)": "deepsets",
      "Patch-averaged spectrum, 1-D CNN": "global", "Grid CNN, 50% patch dropout": "griddrop", "No mixup": "nomix", "No token subsampling": "keep1", "No (x, y)": "noxy",
      "Fixed frequency axis": "fixhz", "64 order bins": "o64", "+ prototype alignment, loss active": "align", "+ DANN, loss active": "dann", "Patches with ≥ 20 events only": "g2m20"}
base = {k: fam_acc(f"evset/r1v2_{k}", range(3)) for k in RK}; bper = {t: v for k in RK for t, v in base[k]["per"].items()}
head = T[8][0]; col = {h: i for i, h in enumerate(head)}; raw_p, stats8 = {}, {}
for row in T[8][1:]:
    lab = row[0]
    if lab.startswith("*"):
        continue
    st = base if lab == "REF-EvSet, unchanged" else ({k: fam_acc(f"evset/r6v2_{T8[lab]}_{k}", range(3)) for k in RK} if lab in T8 else None)
    if st is None:
        skipped.append(f"Table 8: row '{lab}'"); continue
    for k, cell in zip(RK, row[1:4]):
        chk("Table 8", f"{lab} {k}", st[k]["mean"], *num(cell)[0])
    mean = float(np.mean([st[k]["mean"] for k in RK])); chk("Table 8", f"{lab} mean", mean, *num(row[4])[0])
    stats8[lab] = dict(mean=mean)
    if lab == "REF-EvSet, unchanged":
        continue
    per = {t: v for k in RK for t, v in st[k]["per"].items()}; d = np.array([per[t] - bper[t] for t in sorted(bper)]); p = float(wilcoxon(d).pvalue); raw_p[lab] = p
    chk("Table 8", f"{lab} delta", float(d.mean()), *num(row[col["Δ over tasks"]])[0]); chk("Table 8", f"{lab} p", p, *num(row[col["p"]])[0])
    w = num(row[col["Tasks higher"]]); chk("Table 8", f"{lab} tasks higher", int((d > 0).sum()), w[0][0], 0); chk("Table 8", f"{lab} tasks", len(d), w[1][0], 0)
# Holm adjustment over all rows with a p-value
order = sorted(raw_p, key=raw_p.get); adj, holm = 0.0, {}
for i, lab in enumerate(order):
    adj = max(adj, min(1.0, (len(order) - i) * raw_p[lab])); holm[lab] = adj
if "p, Holm" in col:
    for row in T[8][1:]:
        if row[0] in holm:
            chk("Table 8", f"{row[0]} p, Holm", holm[row[0]], *num(row[col["p, Holm"]])[0])

# ------------------------------------------------------------------ Table 9
C9 = {"None": None, "70% of the events kept": "thin70", "50% of the events kept": "thin50", "Flicker at 100 Hz, depth 60%": "flick60", "Background noise, 0.2 Hz per patch and polarity": "noise0p2",
      "Background noise, 1 Hz": "noise1", "Background noise, 5 Hz": "noise5", "Background noise, 20 Hz": "noise20", "Shift by one patch (16 px)": "shift1x"}
M9 = {"REF-EvSet": "evset/r6v2_g2_{k}", "SNN + ref.": B + "r6v2_g2_snn_ref_{k}", "BiFovea-T + ref.": B + "r6v2_g2_evit_ref_{k}", "EF-CNN + ref.": B + "r6v2_g2_cnn_ref_{k}"}
for row in T[9][1:]:
    if row[0] not in C9:
        skipped.append(f"Table 9: row '{row[0]}'"); continue
    for m, cell in zip(T[9][0][1:], row[1:]):
        v = [fam_probs(M9[m].replace("{k}", k), range(3), cond=C9[row[0]]) for k in RK]; p = num(cell)
        chk("Table 9", f"{row[0]} / {m} accuracy", float(np.mean([x["acc"] for x in v])), *p[0]); chk("Table 9", f"{row[0]} / {m} healthy recall", float(np.mean([x["hrec"] for x in v])), *p[1])

# ------------------------------------------------------------------ numbers quoted in the text
def v2v(tag, views):
    r = runs(tag, range(3)); M = {}
    for a in views:
        for c in views:
            if a != c:
                M[(a, c)] = float(np.mean([met(ts[f"v2v:{a}->{c}"]["probs"], np.array(ts[f"v2v:{a}->{c}"]["ys"]))["acc"] for ts in r.values()]))
    near = np.mean([M[(views[0], views[1])], M[(views[1], views[0])], M[(views[1], views[2])], M[(views[2], views[1])]]); far = np.mean([M[(views[0], views[2])], M[(views[2], views[0])]])
    return dict(mean=float(np.mean(list(M.values()))), worst=float(min(M.values())), near=float(near), far=float(far))


RV, PV = ["angle1", "angle2", "angle3"], ["-30", "0", "30"]
for name, tag, views, exp in (("Rotor REF-EvSet", "evset/r6v2_v2v_rotor", RV, 0.582), ("Rotor SNN + ref.", B + "r6v2_v2v_snn_rotor", RV, 0.681), ("Rotor BiFovea-T + ref.", B + "r6v2_v2v_evit_rotor", RV, 0.740),
                              ("Rotor EF-CNN + ref.", B + "r6v2_v2v_cnn_rotor", RV, 0.579), ("Pump REF-EvSet", "evset/r6v2_v2v_pump", PV, 0.434), ("Pump SNN + ref.", B + "r6v2_v2v_snn_pump", PV, 0.437),
                              ("Pump BiFovea-T + ref.", B + "r6v2_v2v_evit_pump", PV, 0.436), ("Pump EF-CNN + ref.", B + "r6v2_v2v_cnn_pump", PV, 0.518)):
    chk("Section 4.6", f"single source viewpoint, {name}, mean of six pairs", v2v(tag, views)["mean"], exp, 3)
r_ = v2v("evset/r6v2_v2v_rotor", RV); p_ = v2v("evset/r6v2_v2v_pump", PV)
for name, got, exp in (("Rotor worst pair", r_["worst"], 0.367), ("Rotor 30 deg", r_["near"], 0.550), ("Rotor 60 deg", r_["far"], 0.646), ("Pump 30 deg", p_["near"], 0.402), ("Pump 60 deg", p_["far"], 0.497)):
    chk("Section 4.6", f"single source viewpoint, REF-EvSet, {name}", got, exp, 3)
# reference dependence of the ablation variants: healthy recall with the reference of the sibling speed, mean of the three families
def hswap(tag):
    return float(np.mean([fam_probs(f"evset/{tag}_{k}", range(3), "probs_swap")["hrec"] for k in RK]))
for name, tag, exp in (("unchanged", "r1v2", 0.11), ("patch-averaged spectrum", "r6v2_global", 0.72), ("grid CNN", "r6v2_griddrop", 0.79)):
    chk("Section 4.5", f"healthy recall with the sibling-speed reference, {name}", hswap(tag), exp, 2)
# rank correlation between accuracy and healthy recall with the sibling-speed reference over the variants that use a reference
TEXT_JSON = os.path.join(ROOT, "paper", "numbers_r4.json")
if os.path.exists(TEXT_JSON):
    NUM = json.load(open(TEXT_JSON, encoding="utf-8"))
    var = [v for lab, v in T8.items() if v not in ("noref", "g2m20")]
    acc = [stats8["REF-EvSet, unchanged"]["mean"]] + [float(np.mean([fam_acc(f"evset/r6v2_{v}_{k}", range(3))["mean"] for k in RK])) for v in var]
    hs = [hswap("r1v2")] + [hswap(f"r6v2_{v}") for v in var]
    rho = spearmanr(acc, hs)
    if "spearman_all" in NUM:
        chk("Section 4.5", f"Spearman accuracy vs sibling-reference healthy recall, {len(acc)} variants with a reference", float(rho.statistic), NUM["spearman_all"], 2)
    keep = [i for i, v in enumerate(["unchanged"] + var) if v not in ("global", "griddrop")]
    if "spearman_set" in NUM:
        chk("Section 4.5", f"the same without the two non-set aggregators ({len(keep)} variants)", float(spearmanr(np.array(acc)[keep], np.array(hs)[keep]).statistic), NUM["spearman_set"], 2)
    for key, tag in (("pump_hoa_noxy", "evset/r7v2_noxy_pump_lovo"), ("pump_hoa_ctrl", "evset/r7v2_ctrl_pump_lovo"), ("pump_hoa_r1v2_s012", "evset/r1v2_pump_lovo")):
        if key in NUM:
            f = fam_acc(tag, range(3)); chk("Section 4.5", f"(x, y) ablation on Pump HO-A, {key}", f and f["mean"], NUM[key], 3)
# Holm-adjusted p-values quoted in Section 4.5 (adjustment over all rows of Table 8 with a test)
INV8 = {v: k for k, v in T8.items()}
for v, exp, dec in (("noref", 0.037, 3), ("zscore", 0.053, 3), ("global", 0.12, 2), ("griddrop", 0.16, 2), ("nowhiten", 0.21, 2)):
    chk("Section 4.5", f"Holm-adjusted p over {len(holm)} rows, {INV8[v]}", holm.get(INV8[v]), exp, dec)
chk("Section 4.5", "number of rows with a Holm-adjusted p below 0.05", sum(x < 0.05 for x in holm.values()), 1, 0)

# ------------------------------------------------------------------ report
secs = []
for c in checks:
    if c[0] not in secs:
        secs.append(c[0])
say("Verification of the R4 tables against the stored outputs")
for s in secs:
    cs = [c for c in checks if c[0] == s]; say(f"  {s:<12} {sum(c[4] for c in cs):>4d} / {len(cs):<4d} checks pass")
for sec, name, got, printed, ok in checks:
    if not ok:
        say(f"FAIL {sec}: {name}: recomputed {got if got is None else round(float(got), 4)}, printed {printed}")
if skipped:
    say("not covered (no stored per-run output behind the entry, see the header of this script):")
    for s in skipped:
        say("  " + s)
n_ok = sum(c[4] for c in checks); say(f"{n_ok}/{len(checks)} checks pass")
open(os.path.join(O, "verify_r4.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
sys.exit(0 if n_ok == len(checks) else 1)
