"""Reference-Only protocol on the Rotor level-2 cache.

Domain = (view, speed). Every file is split in time into a *reference segment* (first REF_S seconds of
valid windows) and an *evaluation segment* (after a guard). In the reference-only protocol the target
domain exposes ONLY the healthy reference windows (unlabelled healthy stream); all its evaluation windows
(all classes) are test data. Source domains contribute every window with labels.
"""
from __future__ import annotations

import glob
import os
import re
from dataclasses import dataclass

import numpy as np

CLASSES = ["Healthy", "Inner", "Outer", "Ball"]
VIEWS = ["angle1", "angle2", "angle3"]
SPEEDS = [1000, 2000]
REF_S = float(os.environ.get("EVSET_REF_S", 3.0))   # reference segment length in seconds
GUARD_S = 0.5    # guard between the end of the reference segment and the first evaluation window
# Protocol version. "v2" (revision, default) implements the manuscript text literally: reference windows lie completely
# inside the first REF_S seconds, evaluation windows start at REF_S + GUARD_S or later, source domains contribute their
# evaluation windows only. "v1" reproduces the implementation of the first submission (reference = windows whose START
# lies in the first REF_S seconds, i.e. 12 windows covering 0-3.75 s for 1-s windows; all source windows are trained on).
PROTOCOL = os.environ.get("EVSET_PROTOCOL", "v2")
# Position of the reference segment inside the recording: "start" (default) or "end" (control experiment: the reference is
# the LAST REF_S seconds and the evaluation windows precede it, to test whether results depend on temporal adjacency).
REF_POS = os.environ.get("EVSET_REF_POS", "start")


@dataclass
class FileMeta:
    name: str
    label: str
    view: str
    rpm: int
    n_win: int
    t_start: np.ndarray
    path: str
    setting: int | None = None
    win_s: float = 0.0

    @property
    def domain(self):
        return f"{self.view}@{self.rpm}" if self.setting is None else f"{self.view}_s{self.setting}@{self.rpm}"

    @property
    def y(self):
        return CLASSES.index(self.label)

    def ref_mask(self):
        t0 = self.t_start[0]
        if PROTOCOL == "v1" or not self.win_s:
            return self.t_start < t0 + REF_S
        if REF_POS == "end":
            return self.t_start >= self.t_start[-1] + self.win_s - REF_S - 1e-6
        return self.t_start + self.win_s <= t0 + REF_S + 1e-6

    def eval_mask(self):
        if REF_POS == "end" and PROTOCOL != "v1" and self.win_s:
            return self.t_start + self.win_s <= self.t_start[-1] + self.win_s - REF_S - GUARD_S + 1e-6
        return self.t_start >= self.t_start[0] + REF_S + GUARD_S - 1e-6


def load_rotor_l2_meta(cache_dir: str) -> list[FileMeta]:
    out = []
    for p in sorted(glob.glob(os.path.join(cache_dir, "*.npz"))):
        z = np.load(p, allow_pickle=True)
        m = z["meta"].item()
        setting = (m.get("extra") or {}).get("setting") if isinstance(m.get("extra"), dict) else None
        out.append(FileMeta(m["name"], m["label"], m["view"], int(round(m["speed"] * 60)), len(z["t_start_s"]),
                            z["t_start_s"], p, setting, float(m.get("win_s") or 0.0)))
    return out


PUMP_VIEWS = ["-30", "0", "30"]
PUMP_SPEEDS = [1200, 1800, 2400]   # 20/30/40 Hz drive x 60


def tasks(kind: str):
    """Yield (task_name, is_target(view, rpm)) pairs."""
    if kind == "pump_lovo":
        for v in PUMP_VIEWS:
            yield f"pump_lovo:{v}", (lambda view, rpm, v=v: view == v)
    elif kind == "pump_cs":
        for s in PUMP_SPEEDS:
            yield f"pump_cs:->{s}", (lambda view, rpm, s=s: rpm == s)
    elif kind == "pump_lodo":
        for v in PUMP_VIEWS:
            for s in PUMP_SPEEDS:
                yield f"pump_lodo:{v}@{s}", (lambda view, rpm, v=v, s=s: view == v and rpm == s)
    elif kind == "lovo":
        for v in VIEWS:
            yield f"lovo:{v}", (lambda view, rpm, v=v: view == v)
    elif kind == "cs":
        for s in SPEEDS:
            yield f"cs:->{s}", (lambda view, rpm, s=s: rpm == s)
    elif kind == "lodo":
        for v in VIEWS:
            for s in SPEEDS:
                yield f"lodo:{v}@{s}", (lambda view, rpm, v=v, s=s: view == v and rpm == s)
    elif kind in ("indomain", "pump_indomain"):
        # in-domain reference: no domain is held out; the split is a random 70/30 partition of the evaluation windows
        # of every recording (see indomain_split); is_target is never true
        yield f"{kind}:random70-30", (lambda view, rpm: False)
    else:
        raise ValueError(kind)


def task_masks(kind: str, view, rpm, domain):
    """Yield (task_name, boolean target mask over windows). Wraps tasks() and adds the protocols that need the full
    domain string: pump_hoset = hold out one operating setting (train on setting 15, test on 18 and vice versa)."""
    view = np.asarray(view); rpm = np.asarray(rpm); domain = np.asarray(domain)
    if kind == "pump_hoset":
        sett = np.array([re.search(r"_s(\d+)@", d).group(1) for d in domain])
        for s in sorted(set(sett)):
            yield f"pump_hoset:->s{s}", sett == s
        return
    for tname, is_t in tasks(kind):
        yield tname, np.array([is_t(v, r) for v, r in zip(view, rpm)])


def train_mask(tmask, is_eval):
    """Training windows of a task: source evaluation windows (v2, as stated in the manuscript) or all source windows (v1)."""
    mode = os.environ.get("EVSET_TRAIN_WINDOWS", "all" if PROTOCOL == "v1" else "eval")
    return ~tmask if mode == "all" else (~tmask & is_eval)


def sibling_domain(d: str, mode: str) -> str:
    """Domain whose healthy recording serves as an other-session reference.
    mode 'setting': Pump, same angle and speed, other operating setting (15 <-> 18).
    mode 'speed'  : Rotor, same viewpoint, other speed (1000 <-> 2000)."""
    if mode == "setting":
        return d.replace("_s15@", "_sXX@").replace("_s18@", "_s15@").replace("_sXX@", "_s18@")
    if mode == "speed":
        return d.replace("@1000", "@XX").replace("@2000", "@1000").replace("@XX", "@2000")
    raise ValueError(mode)


def split(files: list[FileMeta], is_target):
    """Return dict with source files, target files."""
    src = [f for f in files if not is_target(f.view, f.rpm)]
    tgt = [f for f in files if is_target(f.view, f.rpm)]
    return src, tgt


def indomain_split(file_idx, is_eval, seed: int = 0, frac_test: float = 0.3):
    """Random 70/30 split of the evaluation windows of every recording (in-domain protocol of the published methods).
    Returns (train_idx, test_idx)."""
    rng = np.random.default_rng(seed); tr, te = [], []
    if os.environ.get("EVSET_INDOMAIN", "random") == "time":
        # B4 (revision): chronological split. The windows of a recording are stored in time order (hop 0.25 s): the last
        # 30 % of its evaluation windows are the test set; the training windows end at least 1 s before the first test
        # window starts (1 s window + 1 s gap = 8 hops), so no training window overlaps or touches a test window.
        drop = int(os.environ.get("EVSET_INDOMAIN_DROP", "8"))
        for fi in np.unique(file_idx):
            idx = np.sort(np.where((file_idx == fi) & is_eval)[0]); k = int(round(len(idx) * frac_test))
            te.append(idx[len(idx) - k:]); tr.append(idx[:max(len(idx) - k - drop, 0)])
        return np.concatenate(tr), np.concatenate(te)
    for fi in np.unique(file_idx):
        idx = np.where((file_idx == fi) & is_eval)[0]; idx = rng.permutation(idx); k = int(round(len(idx) * frac_test))
        te.append(idx[:k]); tr.append(idx[k:])
    return np.concatenate(tr), np.concatenate(te)


def inner_val_folds(kind: str, view, rpm, domain):
    """Nested selection (revision, group B3). For every outer task, the target domain(s) stay untouched and one SOURCE view
    at a time is held out as validation domain(s): the model is trained on the remaining source domains and scored on the
    evaluation windows of the held-out source view, which uses its own healthy reference exactly as a target would.
    Yields (name, validation mask, mask of windows excluded from training = outer target + validation)."""
    view = np.asarray(view)
    for tname, tmask in task_masks(kind, view, rpm, domain):
        for v in sorted(set(view[~tmask])):
            val = ~tmask & (view == v)
            if val.any() and (~tmask & ~val).any():
                yield f"{tname}|val:{v}", val, tmask | val


def v2v_folds(kind, view, rpm, domain):
    """D1 (revision): single-source-view training. Yields (name, target mask, excluded-from-training mask) for every ordered
    pair of viewpoints: train on ALL windows of view a (every speed / setting), test on the evaluation windows of view b."""
    view = np.asarray(view); vs = PUMP_VIEWS if kind.startswith("pump") else VIEWS
    for a in vs:
        for b in vs:
            if a != b:
                yield f"v2v:{a}->{b}", view == b, view != a
