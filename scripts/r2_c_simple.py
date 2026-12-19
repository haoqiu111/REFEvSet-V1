"""Revision round 2, groups C4 (simpler models on the same input) and C6 (detection scores), CPU.

Input of every model: the whitened patch tokens t and their log ratio r to the healthy reference field of the domain.
C4  pooled  : mean and max over the patches of t and r (order axis pooled to 0.5 orders, 1024 features) -> logistic regression,
              linear SVM, RBF SVM (64 PCA components), gradient-boosted trees (64 PCA components), MLP (256 hidden units)
    harmonic: orders 1-10 x {t, r} x 2 channels x {mean, max, share of patches above 2 (t) / 1 (r)} = 120 features -> logistic regression
C6  healthy-vs-fault scores per target domain (evaluation windows): harmonic energy (mean |r| at orders 1-10), ZS (mean |z| of
    the patch-mean ratio spectrum against the reference windows), 3-NN distance and Mahalanobis distance (Ledoit-Wolf) to the
    reference windows, |log event-rate ratio| (nuisance control), PH of REF-EvSet / baselines (saved runs r1v1_*, 10 seeds).
    AUROC per domain; false-alarm and detection rate with the threshold = 95th percentile of the score on the healthy
    evaluation windows of all OTHER domains (PH: threshold 0.5).

usage: python scripts/r2_c_simple.py rotor|pump     -> outputs/r2_c_simple_<subset>.txt
"""
import glob, json, os, sys, warnings
import numpy as np
os.environ["EVSET_PROTOCOL"] = "v1"
ROOT = os.path.join(os.path.dirname(__file__), ".."); sys.path.insert(0, ROOT)
from evset.data.rotor_dataset import RotorTokens  # noqa: E402
from evset.eval.protocol import task_masks, train_mask, CLASSES  # noqa: E402
from evset.data.registry import PUMP_CLASSES  # noqa: E402
from sklearn.covariance import LedoitWolf  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC, LinearSVC  # noqa: E402
warnings.filterwarnings("ignore")
sub = sys.argv[1]; OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s)


pump = sub == "pump"
ds = RotorTokens(os.path.join(ROOT, "cache", "pump_l2_w1" if pump else "rotor_l2_w1"), 1.0, max_order_bins=256, bins_per_s=5000 if pump else 10000,
                 classes=PUMP_CLASSES if pump else CLASSES)
N, P, O, _ = ds.tokens.shape; hk = [4 * k - 1 for k in range(1, 11)]
pooled = np.zeros((N, 4, O // 2, 2), np.float32); hand = np.zeros((N, 10, 4, 3), np.float32); rmean = np.zeros((N, O, 2), np.float32)
harm = np.zeros(N, np.float32); rate = np.zeros(N, np.float32)
for d in ds.domains:
    idx = np.where(ds.domain == d)[0]; rf = ds.ref_field[d]; ra = ds.ref_attr[d][:, 0]
    for b in range(0, len(idx), 16):
        i = idx[b:b + 16]; t = ds.tokens[i].astype(np.float32); r = t - rf[None]
        f = np.stack([t.mean(1), t.max(1), r.mean(1), r.max(1)], 1)                 # (n, 4, O, 2)
        pooled[i] = f.reshape(len(i), 4, O // 2, 2, 2).mean(3)
        th, rh = t[:, :, hk], r[:, :, hk]                                              # (n, P, 10, 2)
        hand[i, :, :2] = np.stack([th.mean(1), th.max(1), (th > 2).mean(1)], -1); hand[i, :, 2:] = np.stack([rh.mean(1), rh.max(1), (rh > 1).mean(1)], -1)
        rmean[i] = r.mean(1); harm[i] = np.abs(rh).mean((1, 2, 3))
        rate[i] = np.abs(np.log((ds.nev[i].sum(1) + 1) / (np.clip((np.exp(ra) - 1e-4) * ds.L, 0, None).sum() + 1)))
Xp = pooled.reshape(N, -1); Xh = hand.reshape(N, -1); y = ds.y


def metrics(q, yt, dom):
    h = yt == 0; ph = 1 - q[:, 0]
    au = [roc_auc_score(~h[dom == d], ph[dom == d]) for d in np.unique(dom) if h[dom == d].any() and (~h[dom == d]).any()]
    return float((q.argmax(1) == yt).mean()), float((q[h].argmax(1) == 0).mean()), float(np.mean(au))


def proba(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)
    s = m.decision_function(X); e = np.exp(s - s.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)


MODELS = [("pooled + logistic regression", Xp, lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300)), 1),
          ("pooled + linear SVM", Xp, lambda s: make_pipeline(StandardScaler(), LinearSVC(C=0.01)), 1),
          ("pooled + RBF SVM (PCA 64)", Xp, lambda s: make_pipeline(StandardScaler(), PCA(64, random_state=0), SVC(C=10, probability=True, random_state=0)), 1),
          ("pooled + boosted trees (PCA 64)", Xp, lambda s: make_pipeline(StandardScaler(), PCA(64, random_state=0), HistGradientBoostingClassifier(max_iter=200, random_state=s)), 3),
          ("pooled + MLP", Xp, lambda s: make_pipeline(StandardScaler(), MLPClassifier((256,), max_iter=200, random_state=s)), 3),
          ("harmonic features + logistic regression", Xh, lambda s: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500)), 1)]
kinds = ["pump_lovo", "pump_cs", "pump_lodo", "pump_hoset"] if pump else ["lovo", "cs", "lodo"]
say(f"=== C4 ({sub}): window accuracy / healthy recall / in-domain AUROC of 1 - p(healthy); mean over tasks (and seeds) ===")
say(f"{'model':42s} " + " | ".join(f"{k:^19s}" for k in kinds))
for name, X, mk, ns in MODELS:
    cells = []
    for k in kinds:
        rs = []
        for s in range(ns):
            for tn, tm in task_masks(k, ds.view, ds.rpm, ds.domain):
                tr = np.where(train_mask(tm, ds.is_eval))[0]; te = np.where(tm & ds.is_eval)[0]
                m = mk(s).fit(X[tr], y[tr]); q = np.zeros((len(te), len(ds.classes))); q[:, m.classes_] = proba(m, X[te])
                rs.append(metrics(q, y[te], ds.domain[te]))
        cells.append("%.3f / %.3f / %.3f" % tuple(np.mean(rs, 0)))
    say(f"{name:42s} " + " | ".join(cells))

say(f"\n=== C6 ({sub}): healthy-vs-fault scores per target domain; AUROC mean (worst domain), false-alarm / detection rate ===")
SC = {"harmonic energy": harm, "event-rate change (nuisance)": rate}
zs = np.zeros(N); knn = np.zeros(N); mah = np.zeros(N); F = rmean.reshape(N, -1); Fb = rmean.reshape(N, 16, O // 16, 2).mean(2).reshape(N, -1)
for d in ds.domains:
    i = np.where(ds.domain == d)[0]; r = ds.ref_idx[d]
    mu, sd = F[r].mean(0), F[r].std(0) + 1e-3; zs[i] = np.abs((F[i] - mu) / sd).mean(1)
    dist = np.sqrt(((F[i][:, None] - F[r][None]) ** 2).sum(-1)); knn[i] = np.sort(dist, 1)[:, min(2, len(r) - 1)]
    lw = LedoitWolf().fit(Fb[r]); mah[i] = np.sqrt(np.maximum(lw.mahalanobis(Fb[i]), 0))
SC.update({"ZS (patch-mean ratio spectrum)": zs, "3-NN distance to reference windows": knn, "Mahalanobis (Ledoit-Wolf)": mah})
fz = os.path.join(ROOT, "cache", ("pump_l2_w1" if pump else "rotor_l2_w1") + "_linear_feats_v2.npz")
if os.path.exists(fz):   # ZS exactly as in the first submission (scripts/openset_eval.py): cached pooled reference-ratio features
    z = np.load(fz, allow_pickle=True); X0 = z["snr_refratio"].astype(np.float32); m0 = z["meta"]
    if len(X0) == N and (np.array([ds.classes.index(c) for c in m0[:, 1]]) == y).all():
        zs0 = np.zeros(N); r0 = m0[:, 4].astype(int).astype(bool)
        for d in ds.domains:
            i = ds.domain == d; r = i & r0 & (y == 0); zs0[i] = np.abs((X0[i] - X0[r].mean(0)) / (X0[r].std(0) + 1e-3)).mean(1)
        SC["ZS (features of the first submission)"] = zs0
    else:
        say(f"(cached first-submission features do not match the window list: {len(X0)} vs {N})")
say(f"{'score':40s} {'AUROC':>7s} {'worst':>7s} {'false alarm':>12s} {'detection':>10s}")
ev = ds.is_eval
for name, s in SC.items():
    au, fa, de = [], [], []
    for d in ds.domains:
        m = (ds.domain == d) & ev; h = y[m] == 0
        if not h.any() or h.all():
            continue
        thr = np.percentile(s[(ds.domain != d) & ev & (y == 0)], 95)
        au.append(roc_auc_score(~h, s[m])); fa.append((s[m][h] > thr).mean()); de.append((s[m][~h] > thr).mean())
    say(f"{name:40s} {np.mean(au):7.3f} {np.min(au):7.3f} {np.mean(fa):12.3f} {np.mean(de):10.3f}")
k = "pump_lodo" if pump else "lodo"
for name, pre in (("PH, REF-EvSet", f"evset/r1v1_{k}"), ("PH, SNN + ref.", f"baselines/r1v1_snn_ref_{k}"), ("PH, BiFovea-T + ref.", f"baselines/r1v1_evit_ref_{k}"),
                  ("PH, CNN + ref.", f"baselines/r1v1_cnn_ref_{k}")):
    au, fa, de = {}, {}, {}
    for p in glob.glob(os.path.join(ROOT, "outputs", pre + "_s[0-9]", "*.json")):
        a = json.load(open(p)); q = np.array(a["probs"]); yt = np.array(a["ys"]); h = yt == 0; ph = 1 - q[:, 0]; t = a["task"]
        au.setdefault(t, []).append(roc_auc_score(~h, ph)); fa.setdefault(t, []).append((ph[h] > 0.5).mean()); de.setdefault(t, []).append((ph[~h] > 0.5).mean())
    if au:
        m = lambda dd: np.array([np.mean(v) for v in dd.values()])
        say(f"{name + ' (threshold 0.5)':40s} {m(au).mean():7.3f} {m(au).min():7.3f} {m(fa).mean():12.3f} {m(de).mean():10.3f}")
open(os.path.join(ROOT, "outputs", f"r2_c_simple_{sub}.txt"), "w", encoding="utf-8").write("\n".join(OUT) + "\n")
