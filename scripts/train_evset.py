"""Train / evaluate EvSet-Net under the Reference-Only protocols (lovo / cs / lodo) on Rotor (GPU-resident data).

usage: python scripts/train_evset.py --kind lodo --seed 0 [--l2 rotor_l2 --win 0.5] [--no-rcn --no-attr --no-refch]
Outputs: outputs/evset/<tag>/<task>.json with window predictions, accuracy, macro-F1, file-level vote accuracy.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from evset.data.rotor_dataset import RotorTokens  # noqa: E402
from evset.eval import protocol as PR  # noqa: E402
from evset.eval.protocol import task_masks, train_mask, sibling_domain, CLASSES, indomain_split, inner_val_folds, v2v_folds  # noqa: E402
from evset.data.registry import PUMP_CLASSES  # noqa: E402
from evset.models.evset_net import EvSetNet  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
NULL_LOG = -0.5772   # E[log SNR] under the Exp(1) null


class GpuBank:
    """All tokens on the GPU; builds batches (x, a, r) with domain references without CPU work."""

    def __init__(self, ds: RotorTokens, device, split_ref: bool = False, min_events: float = 0, max_rate: float = 0,
                 ref_avg: str = "log", notch_hz: float = 0.0, notch_bw: float = 2.5, ref_mode: str = "logratio",
                 no_whiten: bool = False, self_cal: bool = False, xy_norm: bool = False, ref_roi: float = 0.0, attr_mode: str = "full"):
        """min_events: tokens (patch, window) with fewer events are masked out of the set (0 = first-submission behaviour,
                       every patch is a token, empty patches included).
        max_rate   : if > 0, tokens with more than max_rate events per time bin are masked too (sub-Poisson regime).
        ref_avg    : 'log' = mean of the log-SNR over the reference windows (first submission);
                     'lin' = log of the mean SNR (Eq. 5 of the manuscript); reference windows in which the patch has fewer
                     than max(min_events, 1) events contribute the null expectation SNR = 1.
        notch_hz   : if > 0, order bins within notch_bw Hz of a multiple of notch_hz (lighting flicker) are neutralised."""
        self.ds = ds
        self.nev = torch.from_numpy(ds.nev).to(device)  # (N,P) events per token
        self.L, self.min_events, self.max_rate, self.ref_avg = ds.L, float(min_events), float(max_rate), ref_avg
        self.last_mask = None; self.ref_dom = None; self._ref_rate = None; self.notch = None; self.inj = None
        if notch_hz > 0:
            f = torch.from_numpy(ds.f_r).to(device)[:, None] * torch.from_numpy(np.asarray(ds.orders, np.float32)).to(device)[None]
            self.notch = (f - torch.round(f / notch_hz).clamp(min=1) * notch_hz).abs() < notch_bw   # (N, O)
        self.tok = torch.from_numpy(ds.tokens).to(device)  # (N,P,O,2) fp16
        self.attr = torch.from_numpy(ds.attrs).to(device)  # (N,P,3)
        self.ref_mode, self.attr_mode = ref_mode, attr_mode
        self.register = False; self.xy_test = None; self.occl = None; self._ref_sd = None
        frac = np.round(np.asarray(ds.orders) % 1.0, 3)
        if no_whiten:   # C3: log power without the division by the patch event rate (attrs[..., 0] = log mean count per bin)
            for b in range(0, len(self.tok), 64):
                self.tok[b:b + 64] = (self.tok[b:b + 64].float() + self.attr[b:b + 64, :, 0, None, None]).half()
        if self_cal:    # E2: empirical noise floor = median over the non-harmonic order bins of the patch (Exp(1) median = ln 2)
            nh = torch.from_numpy(np.isin(frac, (0.5, 0.75))).to(device)
            for b in range(0, len(self.tok), 64):
                t = self.tok[b:b + 64].float(); corr = t[:, :, nh].median(2).values - float(np.log(np.log(2.0)))
                corr = torch.where((self.nev[b:b + 64] > 0)[..., None], corr, torch.zeros((), device=device))   # empty patches untouched
                self.tok[b:b + 64] = (t - corr[:, :, None]).half()
        self.sub = torch.from_numpy(ds.sub).to(device) if ds.sub is not None else None  # (N,P,2,8,8) fp16
        self.last_sub = None
        self.xy = torch.from_numpy(ds.xy).to(device)  # (P,2)
        self.o1 = int(np.argmin(np.abs(ds.orders - 1.0)))
        self.dom_id = torch.tensor([ds.domains.index(d) for d in ds.domain], device=device)
        maxr = max(len(v) for v in ds.ref_idx.values())
        self.ref_tab = torch.full((len(ds.domains), maxr), -1, dtype=torch.long, device=device)
        self.ref_n = torch.zeros(len(ds.domains), dtype=torch.long, device=device)
        self.calib_idx = {}
        for di, d in enumerate(ds.domains):
            idx = ds.ref_idx[d]
            if split_ref:
                self.calib_idx[d] = idx[1::2]
                idx = idx[0::2]
            self.ref_tab[di, :len(idx)] = torch.from_numpy(idx).to(device)
            self.ref_n[di] = len(idx)
        self.device = device
        self.grid = tuple(int(v) for v in ds.grid)
        first = {fi: ds.t_start[ds.file_idx == fi].min() for fi in np.unique(ds.file_idx)}
        self.t_rel = ds.t_start - np.array([first[fi] for fi in ds.file_idx])   # window start relative to the first window of its recording
        self._ref_default = (self.ref_tab, self.ref_n)
        self.xy_dom = None; self.roi = None
        if xy_norm or ref_roi > 0:
            xy_dom, roi = [], []
            for di in range(len(ds.domains)):
                sel = self.ref_tab[di, :int(self.ref_n[di])]
                w = (self.attr[sel][..., 0].exp() - 1e-4).clamp(min=0).mean(0)   # (P,) mean reference count per bin
                c = (self.xy * w[:, None]).sum(0) / w.sum().clamp(min=1e-9)
                sd = (((self.xy - c) ** 2 * w[:, None]).sum(0) / w.sum().clamp(min=1e-9)).sqrt().clamp(min=1e-3)
                xy_dom.append((self.xy - c) / (2 * sd)); roi.append(self.nev[sel].mean(0) >= ref_roi)
            if xy_norm:     # D2: coordinates relative to the centroid of the reference event-rate map, in units of its spread
                self.xy_dom = torch.stack(xy_dom)
            if ref_roi > 0:  # D2: only the patches in which the reference has events (machine silhouette) are tokens
                self.roi = torch.stack(roi)

    def set_ref_len(self, R, win_s):
        """C5: reference = healthy windows that lie completely inside the first R seconds (None restores the default).
        Returns False if a domain has no such window."""
        if R is None:
            self.ref_tab, self.ref_n = self._ref_default; return True
        ds = self.ds; idxs = [np.where((ds.domain == d) & (ds.y == 0) & (self.t_rel + win_s <= R + 1e-6))[0] for d in ds.domains]
        tab = torch.full((len(idxs), max(max(len(i) for i in idxs), 1)), -1, dtype=torch.long, device=self.device)
        n = torch.zeros(len(idxs), dtype=torch.long, device=self.device)
        for di, i in enumerate(idxs):
            tab[di, :len(i)] = torch.from_numpy(i).to(self.device); n[di] = len(i)
        self.ref_tab, self.ref_n = tab, n
        return n

    def set_ref_swap(self, mode):
        """mode None: every window uses the healthy reference of its own domain. 'setting' / 'speed': the reference is
        taken from the healthy recording of the sibling domain (another recording session), see protocol.sibling_domain."""
        if mode in (None, "none"):
            self.ref_dom = None; return
        doms = self.ds.domains
        ids = [doms.index(sibling_domain(d, mode)) if sibling_domain(d, mode) in doms else i for i, d in enumerate(doms)]
        self.ref_dom = torch.tensor(ids, device=self.device)

    def reference(self, idx, k=None, gen=None):
        """Reference field/attrs for the domains of windows idx. k=None -> all reference windows."""
        di = self.dom_id[idx]
        if self.ref_dom is not None:
            di = self.ref_dom[di]
        n = self.ref_n[di]  # (B,)
        if k is None:
            k = int(n.min())
            sel = self.ref_tab[di][:, :k]
        elif PR.PROTOCOL == "v1":
            u = torch.rand(len(idx), k, generator=gen, device=self.device)
            pos = (u * n[:, None]).long()  # first submission: sampled with replacement
            sel = torch.gather(self.ref_tab[di], 1, pos)
        else:  # k distinct reference windows (without replacement)
            k = min(k, int(n.min())); R = self.ref_tab.shape[1]
            u = torch.rand(len(idx), R, generator=gen, device=self.device)
            u = u.masked_fill(torch.arange(R, device=self.device)[None] >= n[:, None], 2.0)
            sel = torch.gather(self.ref_tab[di], 1, u.argsort(1)[:, :k])
        t = self.tok[sel].float()  # (B,k,P,O,2)
        if self.ref_avg == "lin":
            e = t.clamp(max=30).exp()
            if self.min_events > 0:  # reference windows in which the patch is below the validity limit contribute SNR = 1
                e = torch.where((self.nev[sel] >= self.min_events)[..., None, None], e, torch.ones((), device=self.device))
            rt = e.mean(1).log()
            self._ref_rate = (self.attr[sel][..., 0].exp() - 1e-4).clamp(min=0).mean(1)  # (B,P) mean count per bin
        else:
            rt = t.mean(1)  # (B,P,O,2)
        if self.ref_mode == "zscore":
            self._ref_sd = t.std(1).clamp(min=0.25) if t.shape[1] > 1 else torch.ones_like(rt)
        ra = self.attr[sel].mean(1)  # (B,P,3)
        self._rs = self.sub[sel].float().mean(1) if self.sub is not None else None  # (B,P,2,8,8)
        return rt, ra

    def batch(self, idx, train, gen=None, ref_k=(4, 12)):
        idx = torch.as_tensor(idx, device=self.device)
        k = int(torch.randint(ref_k[0], ref_k[1] + 1, (1,), generator=gen, device=self.device)) if train else None
        rt, ra = self.reference(idx, k, gen)
        t = self.tok[idx].float()
        a0 = self.attr[idx]
        if self.register and not train:
            # D3: rigid re-registration on the patch grid. The integer shift (|dx|, |dy| <= 3 patches) that maximises the
            # correlation between the log event-rate map of the window and of the reference is undone before the ratio.
            gh, gw = self.grid; B0 = len(idx)
            lw = a0[:, :, 0].view(B0, gh, gw); lr = ra[:, :, 0].view(B0, gh, gw); lr = lr - lr.mean((1, 2), keepdim=True)
            best = torch.full((B0,), -1e9, device=self.device); bdy = torch.zeros(B0, dtype=torch.long, device=self.device); bdx = bdy.clone()
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    s = torch.roll(lw, (dy, dx), (1, 2)); s = s - s.mean((1, 2), keepdim=True)
                    sc = (s * lr).sum((1, 2)) / (s.norm(dim=(1, 2)) * lr.norm(dim=(1, 2)) + 1e-9) - 1e-3 * (abs(dy) + abs(dx))
                    up = sc > best; best = torch.where(up, sc, best); bdy[up] = dy; bdx[up] = dx
            yy, xx = torch.meshgrid(torch.arange(gh, device=self.device), torch.arange(gw, device=self.device), indexing="ij")
            src = (((yy[None] - bdy[:, None, None]) % gh) * gw + (xx[None] - bdx[:, None, None]) % gw).view(B0, -1)
            bi = torch.arange(B0, device=self.device)[:, None]
            t = t[bi, src]; a0 = a0[bi, src]; self.last_shift = torch.stack([bdx, bdy], 1)
        if self.occl is not None and not train:   # F2: occluded order bins take the reference value (ratio 0)
            t = torch.where(self.occl[None, None, :, None], rt, t)
        if self.inj is not None and not train:
            # G3: a measured healthy-to-healthy difference field between two recording sessions is added to the window
            # (log domain), the reference is left as recorded. inj = (token fields (K,P,O,2), attr fields (K,P,2), field
            # index per window (N,), sign per window (N,), scale)
            ft, fa, sel, sgn, sc = self.inj
            w = (sgn[idx] * sc)[:, None, None]
            t = t + ft[sel[idx]] * w[..., None]; a0 = a0 + fa[sel[idx]] * w
        if self.notch is not None:  # same neutral value in the window and in the reference -> ratio 0 in these bins
            nm = self.notch[idx][:, None, :, None]
            null = torch.full((), NULL_LOG, device=self.device)
            t = torch.where(nm, null, t); rt = torch.where(nm, null, rt)
        if self.ref_mode == "logratio":     # manuscript: whitened spectrum + log ratio to the reference
            x = torch.cat([t, t - rt], -1)
        elif self.ref_mode == "lindiff":    # C3: difference of the SNR in the linear domain (asinh-compressed)
            x = torch.cat([t, torch.asinh(t.clamp(max=20).exp() - rt.clamp(max=20).exp())], -1)
        elif self.ref_mode == "concat":     # C3: reference as two extra channels, no operation
            x = torch.cat([t, rt], -1)
        elif self.ref_mode == "zscore":     # C3: z-score against mean and std over the reference windows
            x = torch.cat([t, (t - rt) / self._ref_sd], -1)
        elif self.ref_mode == "ratio_only":  # C3: ratio channels only
            x = t - rt
        else:
            raise ValueError(self.ref_mode)
        B, P = t.shape[:2]
        if self.ref_avg == "lin" and self.min_events > 0:  # regularised log rate ratio: bounded for patches dark in the reference
            r0 = max(self.min_events, 1.0) / self.L
            drate = torch.log(((a0[:, :, 0].exp() - 1e-4).clamp(min=0) + r0) / (self._ref_rate + r0))[..., None]
        else:
            drate = a0[:, :, :1] - ra[:, :, :1]
        if getattr(self, "no_refattr", False):  # ablation: no reference information in the attributes either
            a = torch.cat([self.xy[None].expand(B, -1, -1), a0[:, :, :1], a0[:, :, 1:2],
                           torch.zeros_like(rt[:, :, self.o1, :])], -1)
        else:
            a = torch.cat([self.xy[None].expand(B, -1, -1), drate, a0[:, :, 1:2], rt[:, :, self.o1, :]], -1)
        if self.xy_dom is not None:
            di = self.dom_id[idx]
            a = a.clone(); a[..., :2] = self.xy_dom[di if self.ref_dom is None else self.ref_dom[di]]
        if getattr(self, "no_xy", False):  # ablation: no image coordinates
            a = a.clone(); a[..., :2] = 0
        if self.attr_mode == "xy":         # C2: coordinates are the only attributes
            a = a.clone(); a[..., 2:] = 0
        if self.xy_test is not None and not train:   # C2: test-time changes of the coordinates
            a = a.clone()
            if self.xy_test == "zero":
                a[..., :2] = 0
            elif self.xy_test == "shift":   # all coordinates moved by three patches in x
                a[..., 0] = a[..., 0] + 3.0 / (self.grid[1] - 1)
            else:                           # coordinates permuted among the tokens (fixed permutation)
                g0 = torch.Generator(device=self.device); g0.manual_seed(0)
                a[..., :2] = a[:, torch.randperm(a.shape[1], generator=g0, device=self.device), :2]
        if self.sub is not None:
            st = self.sub[idx].float()
            self.last_sub = torch.cat([st, st - self._rs], 2)  # (B,P,4,8,8)
        self.last_mask = None
        if self.min_events > 0 or self.max_rate > 0:
            m = self.nev[idx] >= self.min_events
            if self.max_rate > 0:
                m = m & (self.nev[idx] <= self.max_rate * self.L)
            m[~m.any(1)] = True  # a window without any valid token keeps all tokens
            self.last_mask = m
        if self.roi is not None:
            di = self.dom_id[idx]; m = self.roi[di if self.ref_dom is None else self.ref_dom[di]]
            if self.last_mask is not None:
                m = m & self.last_mask
            m = m.clone(); m[~m.any(1)] = True
            self.last_mask = m
        return x, a, rt


def augment(x, a, r, args, gen, sub=None, mask=None, full=False, force_perm=False):
    """full=True returns (x, a, r, sub, mask); otherwise the first-submission return signature.
    With a validity mask the random token subset is drawn from the valid tokens first."""
    B, P, O, C = x.shape
    if args.token_keep < 1 or force_perm:
        k = int(P * args.token_keep)
        if getattr(args, "mix_mode", "") == "coord" and args.mixup > 0:   # C1: the same patches for the whole batch
            u = torch.rand(1, P, generator=gen, device=x.device).expand(B, P)
        else:
            u = torch.rand(B, P, generator=gen, device=x.device)
        if mask is not None:
            u = u + (~mask).float() * 2
        perm = u.argsort(1)[:, :k]
        bi = torch.arange(B, device=x.device)[:, None]
        x, a, r = x[bi, perm], a[bi, perm], r[bi, perm]
        if sub is not None:
            sub = sub[bi, perm]
        if mask is not None:
            mask = mask[bi, perm]
    if args.order_jitter > 0:
        sh = int(torch.randint(-args.order_jitter, args.order_jitter + 1, (1,), generator=gen, device=x.device))
        if sh != 0:
            x = torch.roll(x, sh, 2); r = torch.roll(r, sh, 2)
    if args.level_shift > 0:
        s = (torch.rand(B, 1, 1, 1, generator=gen, device=x.device) * 2 - 1) * args.level_shift
        rm = getattr(args, "ref_mode", "logratio")
        x = x.clone(); r = r + s
        if rm == "concat":
            x = x + s
        elif rm != "ratio_only":
            x[..., :2] += s
    if args.contrast_scale > 1 and x.shape[-1] == 4:
        # random log-uniform scaling of the fault contrast (target - reference): the model must not rely on the
        # absolute contrast level, which varies with pose / speed
        la = (torch.rand(B, 1, 1, 1, generator=gen, device=x.device) * 2 - 1) * float(np.log(args.contrast_scale))
        al = torch.exp(la)
        x = x.clone()
        x[..., 2:4] = x[..., 2:4] * al
        x[..., :2] = r + x[..., 2:4]
    if full:
        return x, a, r, sub, mask
    return (x, a, r, sub) if sub is not None else (x, a, r)


def mix_partner(dom, cross: bool):
    """Mixup partner of every sample of the batch. cross=True: a random sample of a DIFFERENT source domain (as stated in
    the manuscript); samples without such a partner keep themselves. cross=False: random permutation (first submission)."""
    B = len(dom)
    if not cross:
        return torch.randperm(B, device=dom.device)
    diff = dom[:, None] != dom[None, :]
    p2 = (torch.rand(B, B, device=dom.device) * diff).argmax(1)
    none = ~diff.any(1); p2[none] = torch.arange(B, device=dom.device)[none]
    return p2


def align_loss(z, y, dom, n_classes):
    """Class-conditional cross-domain prototype alignment: variance of per-domain class means around the class mean."""
    loss, n = z.new_zeros(()), 0
    for c in range(n_classes):
        mc = y == c
        if mc.sum() < 2:
            continue
        doms = dom[mc].unique()
        if len(doms) < 2:
            continue
        mu_c = z[mc].mean(0)
        for d in doms:
            md = mc & (dom == d)
            loss = loss + ((z[md].mean(0) - mu_c) ** 2).sum(); n += 1
    return loss / max(n, 1)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam; return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def forward_eval(model, bank, idx, args):
    """Class probabilities of windows idx with the reference configuration currently set on the bank."""
    probs = []
    with torch.no_grad():
        for b in range(0, len(idx), args.bs):
            x, a, r = bank.batch(idx[b:b + args.bs], False)
            sub = bank.last_sub if args.subpatch else None
            if args.no_refch:
                x = x[..., :2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(x, a, r, sub=sub, mask=bank.last_mask)
            probs.append(logits.float().softmax(1).cpu())
    return torch.cat(probs).numpy()


def run_task(bank: GpuBank, tname, tmask, args, device, excl=None):
    ds = bank.ds
    tr_idx = np.where(train_mask(tmask if excl is None else excl, ds.is_eval))[0]
    te_idx = np.where(tmask & ds.is_eval)[0]
    if args.kind in ("indomain", "pump_indomain"):
        tr_idx, te_idx = indomain_split(ds.file_idx, ds.is_eval, args.seed)
    if args.exclude_class is not None:  # open-set: the excluded class is never seen in training (still in the test set)
        tr_idx = tr_idx[ds.y[tr_idx] != args.exclude_class]
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    gen = torch.Generator(device=device); gen.manual_seed(args.seed)
    in_ch = 4 if not (args.no_refch or args.ref_mode == "ratio_only") else 2
    model = EvSetNet(len(args.classes), in_ch=in_ch, n_attr=6, d=args.d, n_isab=args.n_isab, m=args.m,
                     use_rcn=not args.no_rcn, use_attr=not args.no_attr, dropout=args.dropout, use_sub=args.subpatch,
                     agg=args.agg, grid=tuple(ds.grid)).to(device)
    model.grid_rescale = args.agg == "grid" and args.grid_drop > 0 and args.grid_drop_mode == "inv"
    dom_head = torch.nn.Sequential(torch.nn.Linear(args.d, args.d), torch.nn.GELU(), torch.nn.Linear(args.d, len(ds.domains))).to(device)
    params = list(model.parameters()) + (list(dom_head.parameters()) if args.dann > 0 else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    n_batches = len(tr_idx) // args.bs
    steps = args.epochs * n_batches
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    y_all = torch.from_numpy(ds.y).to(device)
    bank.set_ref_swap(None)
    t0 = time.time()
    for ep in range(args.epochs):
        model.train(); tot, n, correct = 0.0, 0, 0
        perm = np.random.permutation(tr_idx)
        for b in range(n_batches):
            idx = perm[b * args.bs:(b + 1) * args.bs]
            x, a, r = bank.batch(idx, True, gen, (args.ref_kmin, args.ref_kmax))
            sub = bank.last_sub if args.subpatch else None
            y = y_all[idx]
            x, a, r, sub, mask = augment(x, a, r, args, gen, sub, bank.last_mask, full=True,
                                         force_perm=args.mixup > 0 and args.mix_mode == "union")
            if args.no_refch:
                x = x[..., :2]
            if args.agg == "grid" and args.grid_drop > 0:   # audit: the grid ablation gets the same share of dropped patches
                mask = torch.rand(x.shape[0], x.shape[1], generator=gen, device=x.device) >= args.grid_drop
            clean = (x, a, r, sub, mask) if args.dg_clean and (args.align > 0 or args.dann > 0) else None
            if args.mixup > 0:
                lam = float(np.random.beta(args.mixup, args.mixup))
                p2 = mix_partner(bank.dom_id[torch.as_tensor(idx, device=device)], args.mix_pair == "cross")
                mix = None
                if args.mix_mode in ("token", "coord"):  # first submission: token j of one window is blended with token j of the other
                    x = lam * x + (1 - lam) * x[p2]; a = lam * a + (1 - lam) * a[p2]; r = lam * r + (1 - lam) * r[p2]
                    if sub is not None:
                        sub = lam * sub + (1 - lam) * sub[p2]
                    if mask is not None and not (args.agg == "grid" and args.grid_drop > 0 and args.grid_drop_mode == "inv"):
                        # set model: a token is valid only if it is valid in both windows. Grid ablation, second audit (12-15): with this
                        # intersection only 25 % of the patches survived (r4_griddrop_*); mode "inv" keeps the one mask drawn above.
                        mask = mask & mask[p2]; mask[~mask.any(1)] = True
                elif args.mix_mode == "union":  # the mixed set holds a share lam of the tokens of one window and 1-lam of the other
                    k = x.shape[1]; m1 = min(max(int(round(lam * k)), 1), k - 1); lam = m1 / k
                    x = torch.cat([x[:, :m1], x[p2][:, :k - m1]], 1); a = torch.cat([a[:, :m1], a[p2][:, :k - m1]], 1)
                    r = torch.cat([r[:, :m1], r[p2][:, :k - m1]], 1)
                    if sub is not None:
                        sub = torch.cat([sub[:, :m1], sub[p2][:, :k - m1]], 1)
                    if mask is not None:
                        mask = torch.cat([mask[:, :m1], mask[p2][:, :k - m1]], 1); mask[~mask.any(1)] = True
                else:  # 'embed': mixup of the pooled window embedding
                    mix = (p2, lam)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(x, a, r, sub=sub, mask=mask, mix=mix)
                loss = lam * F.cross_entropy(logits.float(), y) + (1 - lam) * F.cross_entropy(logits.float(), y[p2])
                if clean is not None:
                    # audit: in the submitted code the alignment / domain-adversarial terms were only computed without mixing.
                    # --dg_clean adds them on a second forward pass of the same batch before mixing (labels and domains are
                    # only defined for un-mixed windows).
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        _, z = model(clean[0], clean[1], clean[2], sub=clean[3], mask=clean[4])
                    di = bank.dom_id[torch.as_tensor(idx, device=device)]
                    if args.align > 0:
                        loss = loss + args.align * align_loss(z.float(), y, di, len(args.classes))
                    if args.dann > 0:
                        loss = loss + F.cross_entropy(dom_head(GradReverse.apply(z.float(), args.dann)), di)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, z = model(x, a, r, sub=sub, mask=mask)
                loss = F.cross_entropy(logits.float(), y, label_smoothing=args.ls)
                if args.align > 0:
                    loss = loss + args.align * align_loss(z.float(), y, bank.dom_id[torch.as_tensor(idx, device=device)], len(args.classes))
                if args.dann > 0:
                    dlog = dom_head(GradReverse.apply(z.float(), args.dann))
                    loss = loss + F.cross_entropy(dlog, bank.dom_id[torch.as_tensor(idx, device=device)])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(y); n += len(y); correct += (logits.argmax(1) == y).sum().item()
        if (ep + 1) % max(1, args.epochs // 5) == 0 or ep == args.epochs - 1:
            print(f"  [{tname}] ep {ep + 1:3d} loss {tot / n:.3f} train-acc {correct / n:.3f} {time.time() - t0:.0f}s", flush=True)
    model.eval()
    probs = forward_eval(model, bank, te_idx, args); preds = probs.argmax(1); ys = ds.y[te_idx]
    swap = {}
    if args.swap_ref != "none":
        # other-session control: the SAME model, the reference comes from the healthy recording of the sibling domain
        bank.set_ref_swap(args.swap_ref)
        ps = forward_eval(model, bank, te_idx, args); bank.set_ref_swap(None)
        h = ys == 0
        swap = dict(probs_swap=ps.tolist(), acc_swap=float((ps.argmax(1) == ys).mean()),
                    healthy_recall_swap=float((ps[h].argmax(1) == 0).mean()) if h.any() else None,
                    healthy_recall_own=float((preds[h] == 0).mean()) if h.any() else None,
                    ref_domain_swap=[sibling_domain(d, args.swap_ref) for d in ds.domain[te_idx]])
    calib = {}
    if bank.calib_idx:
        for d in sorted(set(ds.domain[te_idx])):
            calib[d] = forward_eval(model, bank, bank.calib_idx[d], args).tolist()
    acc = float((preds == ys).mean()); f1 = float(f1_score(ys, preds, average="macro"))
    fidx = ds.file_idx[te_idx]; votes = []
    for fi in np.unique(fidx):
        m = fidx == fi
        votes.append(int(np.bincount(preds[m], minlength=len(args.classes)).argmax() == ys[m][0]))
    per_class = [float((preds[ys == c] == c).mean()) for c in range(len(args.classes))]
    msg = f"[{tname}] acc {acc:.3f} f1 {f1:.3f} file-vote {np.mean(votes):.3f} per-class {np.round(per_class, 2)}"
    if swap:
        msg += f" | swap-ref acc {swap['acc_swap']:.3f} healthy recall own/swap {swap['healthy_recall_own']:.3f}/{swap['healthy_recall_swap']:.3f}"
    print(msg + f" ({time.time() - t0:.0f}s)", flush=True)
    res = dict(task=tname, acc=acc, f1=f1, file_vote=float(np.mean(votes)), per_class=per_class,
               preds=preds.tolist(), ys=ys.tolist(), idx=te_idx.tolist(), probs=probs.tolist(),
               domains=ds.domain[te_idx].tolist(), files=fidx.tolist(), t_start=ds.t_start[te_idx].tolist(),
               n_train=int(len(tr_idx)), protocol=PR.PROTOCOL, ref_pos=PR.REF_POS, calib_probs=calib, **swap)
    if args.save_model:
        res["state_dict_path"] = os.path.join(args.out_dir, re.sub(r"[^\w.-]", "_", tname) + ".pt")
        torch.save(model.state_dict(), res["state_dict_path"])
    if args.g3:
        res["g3"] = g3_eval(model, bank, te_idx, args)
    if args.probe:
        res["probe"] = probe_eval(model, bank, te_idx, args)
    if args.eval_l2:
        res["_model"] = model; res["_te_idx"] = te_idx   # kept for the evaluation on perturbed caches (popped in main)
    return res


def probe_eval(model, bank, te_idx, args):
    """Test-time probes of the trained model (revision, groups C2 / C5 / F2); probabilities of the test windows under
    xy_*  : coordinates zeroed / shifted by three patches / permuted among the tokens
    occl_*: order bins replaced by their reference value (o<k>: integer order k +-0.25; int: all integer orders;
            nonint: everything else; le10 / gt10: orders up to / above 10.25)
    ref_R*: reference built from the healthy windows inside the first R seconds (the windows that overlap it are kept,
            the summary script filters by t_start)."""
    ds = bank.ds; ys = ds.y[te_idx]; h = ys == 0; out = {}
    def ev(name):
        pp = forward_eval(model, bank, te_idx, args); out[name] = np.round(pp, 4).tolist()
        print(f"   [probe {name}] acc {(pp.argmax(1) == ys).mean():.3f} healthy recall {(pp[h].argmax(1) == 0).mean():.3f}", flush=True)
    for m in ("zero", "shift", "shuffle"):
        bank.xy_test = m; ev("xy_" + m)
    bank.xy_test = None
    o = torch.from_numpy(np.asarray(ds.orders, np.float32)).to(bank.device); near = (o - o.round()).abs() <= 0.251
    occ = {f"o{k}": (o - k).abs() <= 0.251 for k in range(1, 11)}
    occ.update(int=near, nonint=~near, le10=o <= 10.251, gt10=o > 10.251)
    for k, m in occ.items():
        bank.occl = m; ev("occl_" + k)
    bank.occl = None
    for R in (1, 2, 3, 5, 7, 10):
        n = bank.set_ref_len(R, args.win)
        if n is not False and int(n[bank.dom_id[torch.as_tensor(te_idx, device=bank.device)]].min()) >= 1:
            ev(f"ref_R{R}")
    bank.set_ref_len(None, args.win)
    return out


G3_OPTS = [("own", 0, 0, 1.0), ("sp1", 1, 0, 1.0), ("sp2", 2, 0, 1.0), ("ang1", 0, 1, 1.0), ("ang2", 0, 2, 1.0),
           ("sp1h", 1, 0, 0.5), ("sp2h", 2, 0, 0.5)]


def g3_fields(bank):
    """Pump: per (angle, speed) cell, difference of the mean healthy token / attribute field between the two operating
    settings (two recording sessions of the same machine state): field = mean(setting 18) - mean(setting 15)."""
    ds = bank.ds; cells, ft, fa = [], [], []
    for v in sorted(set(ds.view)):
        for r in sorted(set(ds.rpm)):
            m = [np.where((ds.view == v) & (ds.rpm == r) & (ds.y == 0) & (np.char.find(ds.domain, f"_s{k}@") >= 0))[0] for k in (15, 18)]
            mt = [torch.stack([bank.tok[torch.as_tensor(i[b:b + 16], device=bank.device)].float().sum(0) for b in range(0, len(i), 16)]).sum(0) / len(i) for i in m]
            ma = [bank.attr[torch.as_tensor(i, device=bank.device)].mean(0) for i in m]
            cells.append((v, int(r))); ft.append((mt[1] - mt[0]).half()); fa.append(ma[1] - ma[0])
    return cells, torch.stack(ft), torch.stack(fa)


def g3_eval(model, bank, te_idx, args):
    """Probabilities of the test windows after adding a measured healthy-session difference field. Field of the window's
    own cell (own), of the same angle at the next / second-next speed (sp1, sp2: same camera pose, another pair of
    sessions), of the same speed at another angle (ang1, ang2: spatially unmatched, upper bound); both signs; 'h' = half scale."""
    ds = bank.ds
    if not hasattr(bank, "_g3"):
        bank._g3 = g3_fields(bank)
    cells, ft, fa = bank._g3; views = sorted(set(ds.view)); rpms = sorted(set(int(r) for r in ds.rpm))
    vi = np.array([views.index(v) for v in ds.view]); ri = np.array([rpms.index(int(r)) for r in ds.rpm]); out = {}
    ys = ds.y[te_idx]; h = ys == 0
    for name, dr, dv, sc in G3_OPTS:
        sel = torch.as_tensor([cells.index((views[(a + dv) % len(views)], rpms[(b + dr) % len(rpms)])) for a, b in zip(vi, ri)], device=bank.device)
        for sg in (1.0, -1.0):
            bank.inj = (ft, fa, sel, torch.full((len(ds.y),), sg, device=bank.device), sc)
            pp = forward_eval(model, bank, te_idx, args); bank.inj = None
            out[f"{name}{'+' if sg > 0 else '-'}"] = pp.tolist()
            print(f"   [g3 {name}{'+' if sg > 0 else '-'}] acc {(pp.argmax(1) == ys).mean():.3f} healthy recall {(pp[h].argmax(1) == 0).mean():.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="lodo"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--l2", default="rotor_l2"); ap.add_argument("--win", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--n_isab", type=int, default=2); ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--token_keep", type=float, default=0.5); ap.add_argument("--order_jitter", type=int, default=1)
    ap.add_argument("--level_shift", type=float, default=1.0); ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--ls", type=float, default=0.0); ap.add_argument("--max_orders", type=int, default=256)
    ap.add_argument("--ref_kmin", type=int, default=None); ap.add_argument("--ref_kmax", type=int, default=None)
    ap.add_argument("--min_events", type=float, default=None, help="token validity: minimum events per (patch, window); default 0 = every patch is a token")
    ap.add_argument("--max_rate", type=float, default=0.0, help="token validity: maximum events per time bin (0 = no limit)")
    ap.add_argument("--ref_avg", default=None, choices=["log", "lin"], help="reference field: log = mean of the log SNR (default); lin = log of the mean SNR")
    ap.add_argument("--mix_mode", default="token", choices=["token", "union", "embed", "coord"])
    ap.add_argument("--mix_pair", default=None, choices=["cross", "any"], help="mixup partner: other source domain (v2) / any window of the batch (v1)")
    ap.add_argument("--notch_hz", type=float, default=0.0); ap.add_argument("--notch_bw", type=float, default=2.5)
    ap.add_argument("--ref_mode", default="logratio", choices=["logratio", "lindiff", "concat", "zscore", "ratio_only"], help="C3: how the reference enters the token")
    ap.add_argument("--no_whiten", action="store_true", help="C3: tokens are log power without the division by the patch rate")
    ap.add_argument("--self_cal", action="store_true", help="E2: noise floor re-estimated per patch from the non-harmonic order bins")
    ap.add_argument("--attr_mode", default="full", choices=["full", "xy"], help="C2: xy = coordinates are the only attributes")
    ap.add_argument("--xy_norm", action="store_true", help="D2: coordinates relative to centroid / spread of the reference rate map")
    ap.add_argument("--ref_roi", type=float, default=0.0, help="D2: keep only patches with at least this many reference events per window")
    ap.add_argument("--v2v", action="store_true", help="D1: train on one viewpoint, test on another (all ordered pairs)")
    ap.add_argument("--probe", action="store_true", help="C2 / C5 / F2 test-time probes of the trained model")
    ap.add_argument("--register", action="store_true", help="D3: with --eval_l2, also evaluate after patch-grid re-registration to the reference")
    ap.add_argument("--inner_val", action="store_true", help="nested selection: tasks are the leave-one-source-view-out validation folds inside every outer task (the outer target is never used)")
    ap.add_argument("--g3", action="store_true", help="Pump: also evaluate after injecting measured healthy-session difference fields")
    ap.add_argument("--eval_l2", default=None, help="comma-separated L2 caches (same windows) on which the trained models are evaluated in addition")
    ap.add_argument("--swap_ref", default="none", choices=["none", "setting", "speed"], help="also evaluate with the healthy reference of the sibling domain (other recording session)")
    ap.add_argument("--no-xy", dest="no_xy", action="store_true")
    ap.add_argument("--contrast_scale", type=float, default=1.0); ap.add_argument("--align", type=float, default=0.0)
    ap.add_argument("--dann", type=float, default=0.0)
    ap.add_argument("--no-rcn", dest="no_rcn", action="store_true"); ap.add_argument("--no-attr", dest="no_attr", action="store_true")
    ap.add_argument("--no-refch", dest="no_refch", action="store_true"); ap.add_argument("--save_model", action="store_true")
    ap.add_argument("--split_ref", action="store_true"); ap.add_argument("--exclude_class", type=int, default=None)
    ap.add_argument("--no-refattr", dest="no_refattr", action="store_true")
    ap.add_argument("--subpatch", action="store_true"); ap.add_argument("--frames", default="rotor_frames_w1")
    ap.add_argument("--agg", default="set", choices=["set", "grid", "deepsets", "mil", "global"])
    ap.add_argument("--tag", default=None); ap.add_argument("--only", default=None)
    ap.add_argument("--subset", default="rotor")
    ap.add_argument("--grid_drop", type=float, default=0.0, help="audit: share of patches dropped in training for --agg grid")
    ap.add_argument("--grid_drop_mode", default="inv", choices=["inv", "r4"], help="inv: one mask per sample, embeddings divided by the kept share; r4: as run in round 4 (mask intersected with the mixup partner, no scaling)")
    ap.add_argument("--dg_clean", action="store_true", help="audit: --align / --dann active together with mixing (extra un-mixed forward pass)")
    args = ap.parse_args()
    if args.agg == "grid":
        args.token_keep = 1.0
    v1 = PR.PROTOCOL == "v1"
    if args.ref_kmin is None: args.ref_kmin = 4 if v1 else 3
    if args.ref_kmax is None: args.ref_kmax = 12 if v1 else 9
    # Attribution runs of 2026-12-11 (outputs/r1_ablate.log): masking tokens below 20 events costs 12 points and the linear
    # reference average 5 points on Rotor CS + LOVO. The manuscript uses all 1200 tokens, so no mask by default. The mean of
    # the log SNR is kept as default as well: a single-window log SNR and the mean reference log SNR carry the same
    # -0.577 bias, so their difference is centred at zero for a healthy window, which the log of the mean SNR is not.
    if args.min_events is None: args.min_events = 0.0
    if args.ref_avg is None: args.ref_avg = "log"
    if args.mix_pair is None: args.mix_pair = "any" if v1 else "cross"
    device = "cuda"
    tag = args.tag or f"{args.l2}_{args.kind}_s{args.seed}"
    args.out_dir = os.path.join(ROOT, "outputs", "evset", tag); os.makedirs(args.out_dir, exist_ok=True)
    classes = PUMP_CLASSES if args.subset == "pump" else CLASSES
    bps = 5000 if args.subset == "pump" else 10000
    ds = RotorTokens(os.path.join(ROOT, "cache", args.l2), args.win, max_order_bins=args.max_orders, bins_per_s=bps, classes=classes,
                     frames_dir=os.path.join(ROOT, "cache", args.frames) if args.subpatch else None)
    args.classes = classes
    BK = dict(split_ref=args.split_ref, min_events=args.min_events, max_rate=args.max_rate, ref_avg=args.ref_avg, notch_hz=args.notch_hz,
              notch_bw=args.notch_bw, ref_mode=args.ref_mode, no_whiten=args.no_whiten, self_cal=args.self_cal, xy_norm=args.xy_norm,
              ref_roi=args.ref_roi, attr_mode=args.attr_mode)
    bank = GpuBank(ds, device, **BK)
    bank.no_refattr = args.no_refattr; bank.no_xy = args.no_xy
    print(f"protocol {PR.PROTOCOL} (ref {PR.REF_S} s at {PR.REF_POS}), reference windows per domain {sorted(set(int(v) for v in bank.ref_n.tolist()))}, "
          f"min_events {args.min_events}, ref_avg {args.ref_avg}, mixup {args.mixup} ({args.mix_mode}, {args.mix_pair})", flush=True)
    print(f"loaded {len(ds.y)} windows, tokens {ds.tokens.shape} ({ds.tokens.nbytes / 1e9:.1f} GB) on GPU", flush=True)
    results = []
    folds = v2v_folds(args.kind, ds.view, ds.rpm, ds.domain) if args.v2v else inner_val_folds(args.kind, ds.view, ds.rpm, ds.domain) if args.inner_val else ((n, m, None) for n, m in task_masks(args.kind, ds.view, ds.rpm, ds.domain))
    for tname, tmask, excl in folds:
        if args.only and args.only not in tname:
            continue
        res = run_task(bank, tname, tmask, args, device, excl)
        results.append(res)
        with open(os.path.join(args.out_dir, re.sub(r"[^\w.-]", "_", tname) + ".json"), "w") as fh:
            json.dump(dict(args=vars(args), **{k: v for k, v in res.items() if not k.startswith("_")}), fh)
    if args.eval_l2:
        # G2: the SAME trained models, target evaluation windows taken from caches in which the recording conditions change
        # after the reference segment (scripts/build_l2.py --thin_* / --noise_hz / --flicker / --shift_patches)
        y0 = ds.y.copy(); t0s = ds.t_start.copy(); del bank; torch.cuda.empty_cache()
        for name in args.eval_l2.split(","):
            ds2 = RotorTokens(os.path.join(ROOT, "cache", name), args.win, max_order_bins=args.max_orders, bins_per_s=bps, classes=classes)
            assert len(ds2.y) == len(y0) and (ds2.y == y0).all() and np.allclose(ds2.t_start, t0s), f"{name}: windows differ from {args.l2}"
            b2 = GpuBank(ds2, device, **BK)
            b2.no_refattr = args.no_refattr; b2.no_xy = args.no_xy; b2.set_ref_swap(None); accs2 = []
            for res in results:
                pp = forward_eval(res["_model"], b2, res["_te_idx"], args); ys = np.array(res["ys"]); h = ys == 0
                res.setdefault("pert", {})[name] = pp.tolist(); accs2.append(float((pp.argmax(1) == ys).mean()))
                print(f"   [{name}] {res['task']} acc {accs2[-1]:.3f} healthy recall {(pp[h].argmax(1) == 0).mean():.3f}", flush=True)
                if args.register:
                    b2.register = True; pr = forward_eval(res["_model"], b2, res["_te_idx"], args); b2.register = False
                    res.setdefault("pert_reg", {})[name] = np.round(pr, 4).tolist()
                    print(f"   [{name} registered] {res['task']} acc {(pr.argmax(1) == ys).mean():.3f} healthy recall {(pr[h].argmax(1) == 0).mean():.3f}", flush=True)
            print(f"== pert {name}: mean acc {np.mean(accs2):.3f}", flush=True)
            del b2, ds2; torch.cuda.empty_cache()
        for res in results:
            with open(os.path.join(args.out_dir, re.sub(r"[^\w.-]", "_", res["task"]) + ".json"), "w") as fh:
                json.dump(dict(args=vars(args), **{k: v for k, v in res.items() if not k.startswith("_")}), fh)
    accs = [r["acc"] for r in results]
    print(f"== {tag}: mean acc {np.mean(accs):.3f} min {np.min(accs):.3f} f1 {np.mean([r['f1'] for r in results]):.3f} "
          f"file-vote {np.mean([r['file_vote'] for r in results]):.3f}", flush=True)


if __name__ == "__main__":
    main()
