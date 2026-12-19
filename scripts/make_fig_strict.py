# -*- coding: utf-8 -*-
"""Regenerate Figs. 3, 4 and 5 of the revised manuscript from the strict-protocol outputs.

Fig. 3 (figures/fig_sota): same-protocol comparison on Rotor (Table 3, strict protocol).
Fig. 4 (figures/fig_cells_lodo): Rotor LODO per-cell accuracy and pooled confusion matrix of REF-EvSet (10 seeds).
Fig. 5 (figures/fig_pump): Pump HO-AS per-cell accuracy (10 seeds).

Needs only paper/tables_r4.md and the shipped files in outputs/ (no caches, no GPU).
usage: python scripts/make_fig_strict.py
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
from evset import plot_style as ps  # noqa: E402

OUT = os.path.join(ROOT, "figures")
TABLES_MD = os.path.join(ROOT, "paper", "tables_r4.md")


def O(*parts):
    return os.path.join(ROOT, "outputs", *parts)


def md_table(md_text, heading):
    rows, inside = [], False
    for line in md_text.splitlines():
        if line.startswith(heading):
            inside = True
            continue
        if inside:
            if line.startswith("|"):
                if not line.startswith("|---"):
                    rows.append([c.strip() for c in line.strip().strip("|").split("|")])
            elif rows:
                break
    return rows


def num(s):
    m = re.match(r"\s*([\d.]+)(?:\s*±\s*([\d.]+))?", s)
    return (float(m.group(1)), float(m.group(2)) if m.group(2) else 0.0)


def save_both(fig, stem):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{stem}.png"))
    fig.savefig(os.path.join(OUT, f"{stem}.pdf"))
    plt.close(fig)


def fig3():
    rows = md_table(open(TABLES_MD, encoding="utf-8").read(), "**Table 3.**")
    T = {}
    for r in rows[1:]:
        T[r[0]] = dict(tgt=r[1], v=[num(c) for c in r[7:10]], mean=float(r[10]))
    fam = {
        "EF-CNN (best)": ["EF-CNN [4]", "EF-CNN + ref.", "EF-CNN + AdaBN-R [10]"],
        "Spec-CNN (best)": ["Spec-CNN [15]", "Spec-CNN + ref."],
        "SNN (best)": ["SNN [12, 13]", "SNN + ref."],
        "EVS-T (best)": ["EVS-T [14]", "EVS-T + ref."],
        "BiFovea-T (best)": ["BiFovea-T [5]", "BiFovea-T + ref."],
    }
    show = [
        ("FM-LR", "FM-LR [6]"),
        ("EF-CNN (best)", None),
        ("Spec-CNN (best)", None),
        ("SNN (best)", None),
        ("EVS-T (best)", None),
        ("BiFovea-T (best)", None),
        ("SSL-CS, with target faults", "SSL-CS [9], with target faults"),
        ("Linear", "Linear"),
        ("REF-EvSet", "REF-EvSet"),
        ("Linear oracle", "Linear oracle"),
    ]
    rws = [(lab, name or max(fam[lab], key=lambda n: T[n]["mean"])) for lab, name in show]
    print("Fig. 3 rows:", [(l, n, T[n]["mean"]) for l, n in rws])
    ps.apply(9)
    plt.rcParams["hatch.linewidth"] = 0.7
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    n = len(rws)
    w = 0.8 / n
    x = np.arange(4)
    styles = (
        [dict(color=g, edgecolor="w") for g in ps.GREYS[:4]]
        + [dict(color=ps.GREYS[4], edgecolor="#9a9a9a")]
        + [dict(color="w", edgecolor=g, hatch="////") for g in ps.GREYS[:3]]
    )
    k = 0
    for i, (lab, name) in enumerate(rws):
        m = [v[0] for v in T[name]["v"]] + [T[name]["mean"]]
        sd = [v[1] for v in T[name]["v"]] + [0]
        if lab == "REF-EvSet":
            st = dict(color=ps.BLUE, edgecolor="w")
        elif lab == "Linear oracle":
            st = dict(color="#7fb0ff", edgecolor="w")
        else:
            st = styles[k % len(styles)]
            k += 1
        bars = ax.bar(x + (i - n / 2 + 0.5) * w, m, w, yerr=sd, label=lab, capsize=1.2, error_kw=dict(lw=0.5), lw=0.5, **st)
        for b, mv, sv in zip(bars, m, sd):
            ax.text(b.get_x() + b.get_width() / 2, mv + sv + 0.01, f"{mv:.2f}", ha="center", va="bottom", fontsize=4.6, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(["LOVO", "CS", "LODO", "mean of the three protocols"])
    ax.set_ylabel("window accuracy")
    ax.set_ylim(0.2, 1.04)
    ps.grid(ax)
    ps.note(ax, "strict protocol", "upper left")
    ax.legend(fontsize=6.3, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout()
    save_both(fig, "fig_sota")


def runs(base, prefix, pat="*.json"):
    per, ys, pr, ns = {}, [], [], 0
    for d in sorted(glob.glob(O(base, prefix + "_s*"))):
        if not re.fullmatch(re.escape(prefix) + r"_s\d+", os.path.basename(d)):
            continue
        ns += 1
        for p in sorted(glob.glob(os.path.join(d, pat))):
            r = json.load(open(p))
            per.setdefault(r["task"].split(":")[1], []).append(r["acc"])
            ys += r["ys"]
            pr += r["preds"]
    return {k: float(np.mean(v)) for k, v in per.items()}, np.array(ys), np.array(pr), ns


def lin(sub, feat, norm, kind):
    R = json.load(open(O(f"r5_linear_{sub}_v2.json")))["results"]
    return {r["task"].split(":")[1]: r["acc"] for r in R if r["feat"] == feat and r["norm"] == norm and r["task"].startswith(kind + ":")}


def fig4():
    CELLS = ["angle1@1000", "angle1@2000", "angle2@1000", "angle2@2000", "angle3@1000", "angle3@2000"]
    LAB = ["Healthy", "Inner", "Outer", "Ball"]
    ev, ys, pr, ns = runs("evset", "r1v2_lodo")
    cnn, _, _, nc = runs("baselines", "r5v2_cnn_raw_lodo")
    l1 = lin("rotor", "snr_refratio", "healthy-ref", "lodo")
    l2 = lin("rotor", "snr_refratio", "oracle-cb", "lodo")
    M = np.array([[d[c] for c in CELLS] for d in (l1, cnn, ev, l2)])
    print("Fig. 4 row means (linear, raw CNN, REF-EvSet, oracle):", M.mean(1).round(3), "seeds", ns, nc)
    cm = confusion_matrix(ys, pr, labels=list(range(4))).astype(float)
    cm /= cm.sum(1, keepdims=True)
    ps.apply(9)
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw=dict(width_ratios=[2.1, 1]))
    ax = axs[0]
    im = ps.heat(ax, M, vmin=0.3, vmax=1.0)
    ax.set_xticks(range(6))
    ax.set_xticklabels([c.replace("angle", "view ").replace("@", "\n") + " rpm" for c in CELLS], fontsize=7)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["linear, healthy-ref", "event-frame CNN, raw", "REF-EvSet", "linear oracle (not deployable)"], fontsize=7.5)
    ax.set_title("(a) LODO: accuracy per held-out (viewpoint, speed) cell", loc="left", fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.03, label="accuracy")
    ax = axs[1]
    ps.confusion(ax, cm, LAB, size=6.5)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("(b) REF-EvSet, pooled confusion", loc="left", fontsize=8)
    ax.tick_params(axis="x", labelrotation=45, labelsize=6.5)
    ax.tick_params(axis="y", labelsize=6.5)
    fig.tight_layout()
    save_both(fig, "fig_cells_lodo")


def fig5():
    cells = [f"{v}@{s}" for v in ["-30", "0", "30"] for s in [1200, 1800, 2400]]
    ev, _, _, ns = runs("evset", "r1v2_pump_lodo")
    l1 = lin("pump", "snr_all", "healthy-ref", "pump_lodo")
    l2 = lin("pump", "snr_all", "oracle-cb", "pump_lodo")
    M = np.array([[d[c] for c in cells] for d in (l1, ev, l2)])
    print("Fig. 5 row means (linear, REF-EvSet, oracle):", M.mean(1).round(3), "seeds", ns)
    ps.apply(9)
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    im = ps.heat(ax, M, vmin=0.5, vmax=1.0)
    ax.set_xticks(range(9))
    ax.set_xticklabels([c.split("@")[0] + "°\n" + str(int(c.split("@")[1]) // 60) + " Hz" for c in cells], fontsize=6.5)
    ax.set_yticks(range(3))
    ax.set_yticklabels(["linear, healthy-ref", "REF-EvSet", "linear oracle (not deployable)"], fontsize=8)
    ax.set_title("Pump HO-AS: accuracy per held-out cell (camera angle / drive frequency)", loc="left", fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.03, label="accuracy")
    fig.tight_layout()
    save_both(fig, "fig_pump")


if __name__ == "__main__":
    fig3()
    fig4()
    fig5()
    print("saved strict Figs. 3-5 to", OUT)
