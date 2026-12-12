"""Family AE (round 4): robustness and conditional extensions of joint+ (research_plan/DIRECTIONS_R4.md, family AE).

Groups: shrinkage of the query second moment under query drift (AE01-AE04); an exact channel for the query mean / the
top query PCs plus a CALIBRATED code of the remainder (AE05-AE07; RESULTS_R2 'Resolution' #5: round 2 ran the channel
with cal=none, so its negative verdict mixed "channel" with "uncalibrated sum"); adaptive clip, companding, empirical
distortion, MMSE and zero-bit decoders inside joint+ (AE08-AE12); supervised propensity, tiers with a 2-bit floor and
greedy 4-level allocation (AE13-AE15); query quantisation by importance (AE16); multi-tenant query maps (AE17); clip per
coordinate group (AE18); factor bit-width (AE19); a per-job summary table of the main extensions (AE20).

Conventions.
* joint+ = dirs_w.joint_plus re-implemented as `jplus` with pluggable parts (encoder builder, clip candidates, decoders
  after the clip, factor bit-widths). With default parts it reproduces joint_plus exactly (tests/test_ae.py). Every knob
  is chosen on Q_val (r10_val, first strict maximum); Q_test only reports. Rows using test labels beyond reporting carry
  oracle=1. Drift directions choose on the val queries of the SEEN query clusters only (a shallow `view` of the context).
* Memory: bits_total = bits per item incl. side info (32 bits per stored float, fb bits per quantised factor). Per-
  coordinate tables (clip ranges, companding levels), decoder / gain matrices folded into the query map, calibration
  scalars and query-side data are codebook (amortised, not per item). Tiers are stored as contiguous arrays per level
  (no per-item level id; convention of families D/M/P). iso_identity stores one norm per item (+32 bits), so "loss vs
  iso" rows (keep criteria of AE01-AE04) give iso 32 more bits (conservative for the shrinkage arms).
  Every extension-vs-joint+ comparison goes through dirs_w.contrast_rows (asserts equal bits_total).
* Recall: r10 = recall@10 of the code's own top-10; r10_rerank100 = after exact rerank of the code's top-100.
* a_i = E q'_i^2 ~ 1 on every joint coordinate (the basis whitens the query metric, Q13), so 'importance' of a
  coordinate is mu_i = a_i s_i (the allocation weight): bits are non-increasing in the coordinate index.
* Each direction ends with a row summary='cost' (number of full top-100 scans of the 3000 val+test queries, minutes)."""
import copy, heapq, time
from collections import namedtuple
import numpy as np
from scipy.stats import spearmanr
from .directions import D
from .dirs_b import enc_scale
from .dirs_w import (KAPS, QT, LAMS, rsample, calib_top, jenc_total, yfull, qz, qclip_scale, gain_fit, item_stats,
                     factor_q, contrast_rows, paired_ci, greedy_tab, uq1, kurt_cols, chunks, qweights)
from .dirs_x import (QS, NC, LAMS as SLAMS, shrink, choose, keep_row, drift_masks, qclusters, items_as_queries, mn,
                     part, run, bt, summ, sxu)
from .dirs_m import CTiers, VAL_CANDS0
from .dirs_k import counts
from .dirs_p import err_sq
from qvs.core import Encoder, allocate_bits, second_moment, quantize_codes
from qvs.methods import joint_basis
from qvs.sa import topk, recall_rows, gather_scores, build_any, tier_assign, propensities

F32, F64 = np.float32, np.float64
BS = (1, 2)
KCH = (1.0, 1.5, 2.0, 3.0)                       # clip multipliers of the channel's remainder code (val choice)
CALS_ALL = ("none", "tier_ls", "tier_unbiased", "affine")
KTHR = 1.0                                       # excess kurtosis above which a coordinate counts as heavy-tailed (AE09)
EQ_TOL = 0.003                                   # AE08 keep: no dataset may lose more than this r10 to joint+
_N = {"ev": 0}
Arm = namedtuple("Arm", "m rt rr bits")         # metrics, per-test-query r10, per-test-query rerank100 r10, bits_total


def AE(did, title):
    """@D plus a final cost row (full scans, minutes) for budget estimates on Kaggle."""
    def deco(f):
        def g(C):
            t = time.time(); _N["ev"] = 0; f(C)
            C.row(summary="cost", arm="cost", n_full_evals=int(_N["ev"]), minutes=float((time.time() - t) / 60))
        g.__name__ = f.__name__; g.__doc__ = f.__doc__
        return D(did, title)(g)
    return deco


# ---------------------------------------------------------------- evaluation
def fin(m):
    for k, v in m.items():
        if isinstance(v, float):
            assert np.isfinite(v), (k, v)
            if k.startswith("r"): assert -1e-9 <= v <= 1 + 1e-9, (k, v)


def evI(C, I, bits):
    """Arm from the top-100 list I of C.Qall (val rows first)."""
    _N["ev"] += 1
    m = C.evaluate(I); fin(m); It = I[C.nv:]
    ex = gather_scores(C.Qt, C.X, It[:, :100]); rr = np.take_along_axis(It[:, :100], np.argsort(-ex, 1), 1)
    return Arm(m, recall_rows(It, C.gt, 10) / 10.0, recall_rows(rr, C.gt, 10) / 10.0, float(bits))


def evq(C, Qm, Y, off, bits):
    I, _ = topk(np.ascontiguousarray(Qm, F32), Y, 100, np.asarray(off, F32)); return evI(C, I, bits)


def eve(C, e, Yh, bits):
    return evq(C, e.qmap(C.Qall), Yh, C.Qall @ e.muf, bits)


def better(a, b):
    return a.m["r10_val"] > b.m["r10_val"] + 1e-12


def best_of(items, key=lambda x: x[-1]):
    """First strict maximum of r10_val (ties -> earlier = default)."""
    b = items[0]
    for x in items[1:]:
        if better(key(x), key(b)): b = x
    return b


def ab(A):
    return (A.m, A.rt, A.bits)


def abr(A):
    """Contrast tuple on rerank-100 recall."""
    return (dict(r10=A.m["r10_rerank100"]), A.rr, A.bits)


def abp(A, mask):
    """Contrast tuple restricted to the test queries in mask."""
    return (dict(r10=float(A.rt[mask].mean())), A.rt[mask], A.bits)


def rowA(C, A, **kw):
    C.row(**kw, bits_total=A.bits, **A.m)


def scal(d):
    return {k: (float(v) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v)
            for k, v in d.items() if np.isscalar(v)}


def sp(a, b):
    """Spearman rho or None (constant input)."""
    r = spearmanr(a, b)[0]; return float(r) if np.isfinite(r) else None


def view(C, vmask=None, Sq=None):
    """Shallow copy of the context: val restricted to vmask (choice on the allowed val part), optional query moment.
    Rows go to the same list / file (C.rows is shared)."""
    V = copy.copy(C)
    if vmask is not None:
        vmask = np.asarray(vmask, bool); assert vmask.any(), "empty val part"
        V.Qv = np.ascontiguousarray(C.Qv[vmask]); V.gv = C.gv[vmask]; V.nv = len(V.Qv)
        V.Qall = np.ascontiguousarray(np.concatenate([V.Qv, C.Qt]))
    if Sq is not None: V.Sq = Sq
    return V


def capply(Yh, f):
    out = np.empty_like(Yh)
    for s, t in chunks(len(Yh)): out[s:t] = f(Yh[s:t])
    return out


def Tof(C, B):
    return int(round(B * C.d))


# ---------------------------------------------------------------- joint+ with pluggable parts
def q_kappa(k):
    return lambda C, e, Yf, Ys: qz(Yf, e.bits, np.asarray(e.scale, F64) * k)


def q_qclip(t):
    return lambda C, e, Yf, Ys: qz(Yf, e.bits, qclip_scale(e, Ys, t, C.alphas))


def q_fixq(q):
    """Clip range = empirical q-quantile of |y_i| per coordinate (no Gaussian table)."""
    return lambda C, e, Yf, Ys: qz(Yf, e.bits, np.maximum(np.quantile(np.abs(Ys), q, axis=0), 1e-12))


def clips_std():
    return [(f"kappa={k}", q_kappa(k)) for k in KAPS] + [(f"qclip_t={t}", q_qclip(t)) for t in QT]


def clips_empirical():
    """AE08: per-coordinate empirical clip only (exceedance-matched quantiles on a wider grid + fixed quantiles)."""
    return [(f"qclip_t={t}", q_qclip(t)) for t in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)] + \
           [(f"fixq={q}", q_fixq(q)) for q in (0.99, 0.999, 0.9999)]


def jplus(C, T, cal, mk=None, clips=None, posts=(), fbits=(4,), keep=False, label="joint+", log=True, fold_check=False):
    """joint+ at exactly T bits per item (side info included).
    mk(Tb) -> encoder with exactly Tb bits (default: joint_qaware); clips: [(name, f(C, e, Yf, Ys) -> Yh)] stage-1
    candidates (default = joint_plus: Gaussian table x KAPS, then quantile clip QT); posts: [(name, fitter)] decoders tried
    after the clip, fitter(C, e, Ys, Hs) -> (apply(Yh_chunk), info) or None; then per-dimension gains (LAMS); then the
    memory-equal factor stage: for each fb in fbits a code of T - fb bits + the fb-bit factor (ls / unbiased).
    Each stage is kept only if r10_val strictly improves. Returns dict with Arms joint (kappa=1), joint_kval, nofac,
    final, the per-fb factor arms, the choices, and (keep=True) the final encoder e and decoded items Yh."""
    T = int(T); B = T / C.d; mk = mk or (lambda Tb: jenc_total(C, Tb)); clips = clips_std() if clips is None else list(clips)
    lg = (lambda **kw: C.row(arm=label, B=B, **kw)) if log else (lambda **kw: None)
    e = mk(T); assert int(np.sum(e.bits)) == T, (int(np.sum(e.bits)), T)
    Yf = yfull(e, C.X); R = rsample(C, 200_000, seed=C.seed + 1); Ys = Yf[R]; out = dict(T=T, label=label); res = []
    for nm, qf in clips:
        A = eve(C, e, qf(C, e, Yf, Ys), T); res.append((nm, qf, A)); lg(stage="clip", cand=nm, bits_total=A.bits, **A.m)
    kr = [r for r in res if r[0].startswith("kappa=")]
    if kr and kr[0][0] == "kappa=1.0":
        out["joint"] = kr[0][2]; kb = best_of(kr); out["joint_kval"] = kb[2]; out["kappa_val"] = kb[0]
    clip_nm, clip_f, cur = best_of(res)
    Yh = clip_f(C, e, Yf, Ys); post = None
    ii = np.random.default_rng(C.seed + 2).permutation(len(R))[:min(60_000, len(R))]
    for pn, fitter in posts:
        r = fitter(C, e, Ys[ii], Yh[R[ii]])
        if r is None:
            lg(stage="post", cand=pn, skipped="not applicable (no zero-bit or no coded coordinates)"); continue
        app, info = r; Z = capply(Yh, app); A = eve(C, e, Z, T); extra = {}
        if fold_check and "lin" in info:                     # the decoder folded into the query map, no materialised Z
            Mm, c = info["lin"]; Qm = e.qmap(C.Qall); Af = evq(C, Qm @ Mm.T, Yh, C.Qall @ e.muf + Qm @ c, T)
            extra = dict(r10_folded=Af.m["r10"], fold_abs_diff_r10=abs(Af.m["r10"] - A.m["r10"]))
        lg(stage="post", cand=pn, bits_total=float(T), **scal(info), **extra, **A.m)
        if better(A, cur): post, cur, Yh = (pn, fitter), A, Z
        else: del Z
    gs = gain_fit(C, e, Yh, LAMS, cal); lam = None
    for l in LAMS:
        A = eve(C, e, Yh * gs[l], T); lg(stage="gain", cand=f"ridge={l:g}", bits_total=float(T), **A.m)
        if better(A, cur): lam, cur = l, A
    nofac = cur; fin_e = e
    fin_Yh = (Yh * gs[lam] if lam is not None else Yh) if keep else None
    del Yh, Yf, Ys, gs
    fac, fk = {}, None
    for fb in fbits:
        if T - fb <= 0:
            lg(stage="factor", cand=f"fb={fb}", skipped=f"code bits {T - fb} <= 0"); continue
        e4 = mk(T - fb); Yf4 = yfull(e4, C.X); Ys4 = Yf4[R]; Yh4 = clip_f(C, e4, Yf4, Ys4)
        if post is not None:
            r = post[1](C, e4, Ys4[ii], Yh4[R[ii]])
            if r is not None: Yh4 = capply(Yh4, r[0])
        del Yf4, Ys4
        if lam is not None: Yh4 = Yh4 * gain_fit(C, e4, Yh4, (lam,), cal)[lam]
        ip, n2, y2 = item_stats(e4, C.X, Yh4); fac[fb] = []
        for kind in ("ls", "unbiased"):
            f = factor_q(ip, n2, y2, kind, fb); A = eve(C, e4, Yh4 * f[:, None], T); fac[fb].append((kind, A))
            lg(stage="factor", cand=f"{kind}:fb={fb}", code_bits=float(T - fb), factor_bits=fb, bits_total=float(T), **A.m)
            if better(A, cur):
                fk, cur = (kind, fb), A
                if keep: fin_e, fin_Yh = e4, Yh4 * f[:, None]
        del Yh4
    out.update(final=cur, nofac=nofac, clip=clip_nm, lam=lam, post=None if post is None else post[0], fk=fk, fac=fac,
               code_bits=float(T - (fk[1] if fk else 0)), bits_total=float(T))
    if keep: out["e"], out["Yh"] = fin_e, fin_Yh
    lg(stage="final", clip=clip_nm, ridge=str(lam), post=str(out["post"]), factor=str(fk), code_bits=out["code_bits"],
       bits_total=float(T), **cur.m)
    return out


def std_from(J, fb=4):
    """The standard joint+ (factor stage with fb only) derived from a jplus run whose fbits include fb (same stages 1-2)."""
    A = J["nofac"]
    for _, X in J["fac"].get(fb, []):
        if better(X, A): A = X
    return A


def ref_rows(C, B, J, tag="joint+"):
    if "joint" in J: rowA(C, J["joint"], B=B, arm="joint (kappa=1)")
    if "joint_kval" in J: rowA(C, J["joint_kval"], B=B, arm="joint (kappa on Q_val)", kappa=J["kappa_val"])
    rowA(C, J["final"], B=B, arm=tag, clip=J["clip"], ridge=str(J["lam"]), post=str(J["post"]), factor=str(J["fk"]),
         code_bits=J["code_bits"])


def contrasts(C, B, pairs, rng):
    """pairs: (name, arm a, arm b) of Arms; on r10 and on rerank-100 recall (both memory-equal, asserted)."""
    contrast_rows(C, B, [(nm, ab(a), ab(b)) for nm, a, b in pairs], rng)
    contrast_rows(C, B, [(nm + " [rerank100]", abr(a), abr(b)) for nm, a, b in pairs], rng)


# ---------------------------------------------------------------- decoders after the clip (AE11, AE12, AE20)
def _split(m, seed):
    ii = np.random.default_rng(seed).permutation(m); h = ii[:max(1, m // 6)]; f = ii[max(1, m // 6):]
    assert len(h) > 0 and len(f) > 0, (len(h), len(f))           # Q23
    return f, h


def post_lin(lam):
    """Joint linear MMSE decoder yhat -> yhat M + c (ridge lam * tr(G)/p, 5/6 fit, 1/6 held out); folds into the query map."""
    def fit(C, e, Ys, Hs):
        f, h = _split(len(Ys), C.seed + 3)
        F = np.c_[Hs[f], np.ones(len(f))].astype(F64); G = F.T @ F; tr = np.trace(G) / len(G)
        M = np.linalg.solve(G + lam * tr * np.eye(len(G)), F.T @ Ys[f].astype(F64)); Mm, c = M[:-1].astype(F32), M[-1].astype(F32)
        mse0 = float(((Ys[h] - Hs[h]).astype(F64) ** 2).sum(1).mean())
        mse = float(((Ys[h] - (Hs[h] @ Mm + c)).astype(F64) ** 2).sum(1).mean())
        return (lambda Z: Z @ Mm + c), dict(mse_heldout=mse, mse_heldout_base=mse0, lin=(Mm, c))
    return fit


def post_diag():
    """Per-coordinate affine decoder (diagonal MMSE)."""
    def fit(C, e, Ys, Hs):
        f, h = _split(len(Ys), C.seed + 3); H1, Y1 = Hs[f].astype(F64), Ys[f].astype(F64)
        Hc = H1 - H1.mean(0); g = (Hc * (Y1 - Y1.mean(0))).sum(0) / np.maximum((Hc ** 2).sum(0), 1e-30)
        c = Y1.mean(0) - g * H1.mean(0); g, c = g.astype(F32), c.astype(F32)
        mse = float(((Ys[h] - (Hs[h] * g + c)).astype(F64) ** 2).sum(1).mean())
        return (lambda Z: Z * g + c), dict(mse_heldout=mse, lin=(np.diag(g), c))
    return fit


def post_zero(lam):
    """Predict the 0-bit coordinates from the decoded coded ones (linear ridge; folds into the query map)."""
    def fit(C, e, Ys, Hs):
        zero = np.nonzero(e.bits == 0)[0]; cod = np.nonzero(e.bits > 0)[0]
        if len(zero) == 0 or len(cod) == 0: return None
        f, h = _split(len(Ys), C.seed + 3)
        F = np.c_[Hs[f][:, cod], np.ones(len(f))].astype(F64); G = F.T @ F; tr = np.trace(G) / len(G)
        M = np.linalg.solve(G + lam * tr * np.eye(len(G)), F.T @ Ys[f][:, zero].astype(F64)); Mm, c = M[:-1].astype(F32), M[-1].astype(F32)
        Yz = Ys[h][:, zero].astype(F64)
        r2 = 1 - float(((Yz - (Hs[h][:, cod] @ Mm + c)) ** 2).sum() / max((Yz ** 2).sum(), 1e-30))
        dd = len(e.bits); Mf = np.zeros((dd, dd), F32); Mf[cod, cod] = 1.0; Mf[np.ix_(cod, zero)] = Mm; cf = np.zeros(dd, F32); cf[zero] = c

        def app(Z):
            Z = Z.copy(); Z[:, zero] = Z[:, cod] @ Mm + c; return Z
        return app, dict(n_zero_bit=int(len(zero)), r2_zero_heldout=r2, lin=(Mf, cf))
    return fit


def posts_mmse():
    return [("diag_affine", post_diag())] + [(f"mmse_ridge={l:g}", post_lin(l)) for l in (1e-6, 1e-4, 1e-2)]


# ---------------------------------------------------------------- shrinkage blocks (AE01-AE04)
def shrink_scen(C, S, B, Sq, vp, ind, sh, refs, kinds=("Sx", "I"), oracle=(), **kw):
    """iso, joint from the allowed log Sq, joint from Sq_lam = (1 - lam) Sq + lam * target (target 'Sx' = item second
    moment rescaled to tr(Sq), 'I' = tr(Sq)/d I), lam chosen on the allowed val part vp by 'argmax' and 'safe' (largest lam
    within TOL of the best); oracle arms (oracle=1) for reference. Keep rows per shrink arm (dirs_x.keep_row)."""
    spl = {"val_allowed": vp, **ind, **sh}
    if ("iso", B) not in refs: refs[("iso", B)] = run(C, S, "iso_identity", B)[0]
    res = {"iso": refs[("iso", B)]}; meta = {"iso": dict(method="iso_identity", oracle=0)}
    j0 = run(C, S, "joint_qaware", B, Sq)[0]; res["joint_seen"] = j0; meta["joint_seen"] = dict(method="joint_qaware", lam=0.0, oracle=0)
    for kind in kinds:
        curve = [j0] + [run(C, S, "joint_qaware", B, shrink(C, Sq, lam, kind))[0] for lam in SLAMS[1:]]
        for lam, r in zip(SLAMS, curve):
            C.row(**kw, B=B, arm="grid", target=kind, lam=lam, method="joint_qaware", bits_total=float(bt("joint", B, C.d)),
                  r10_val=mn(part(r, vp)), r10=mn(r["test"]), **summ(r, spl))
        ia, isafe = choose([mn(part(r, vp)) for r in curve], SLAMS)
        for rule, i in (("argmax", ia), ("safe", isafe)):
            a = f"shrink{kind}_{rule}"; res[a] = curve[i]; meta[a] = dict(method="joint_qaware", lam=SLAMS[i], target=kind, rule=rule, oracle=0)
    for name, Sqo in oracle:
        res[name] = run(C, S, "joint_qaware", B, Sqo)[0]; meta[name] = dict(method="joint_qaware", oracle=1)
    for a, r in res.items():
        C.row(**kw, B=B, arm=a, **meta[a], bits_total=float(bt(meta[a]["method"], B, C.d)), r10_val=mn(part(r, vp)),
              r10=mn(r["test"]), **summ(r, spl))
    return res, {a: keep_row(C, res, a, ind, sh, B, **kw) for a in res if a.startswith("shrink")}


def verdict_rows(C, table, **kw):
    for (B, a), lst in table.items():
        ls = [st["max_loss_shifted"] for _, st in lst if st["max_loss_shifted"] is not None]
        rs = [st["min_retention"] for _, st in lst if st["min_retention"] is not None]
        C.row(**kw, arm="verdict", B=B, keep_arm=a, scenarios=[s for s, _ in lst], worst_loss=max(ls) if ls else None,
              worst_retention=min(rs) if rs else None, keep_evaluable=int(all(st["keep_evaluable"] for _, st in lst)),
              keep_pass=int(all(st["keep_pass"] and st["keep_evaluable"] for _, st in lst)))


def drift_parts(C, kind):
    mc, mv, mt, held = drift_masks(C, kind)
    C.row(split=kind, held=[int(h) for h in held], n_log_seen=int(mc.sum()), nq_val_seen=int(mv.sum()),
          nq_test_seen=int(mt.sum()), nq_test_unseen=int((~mt).sum()))
    ok = bool(mc.sum() and mv.sum() and mt.sum() and (~mt).sum())
    if not ok: C.row(split=kind, skipped="empty part of the drift split")
    return ok, mc, mv, mt


@AE("AE01", "shrinkage Sq_lam = (1-lam) Sq + lam Sx (and toward I), lam by the safe rule on seen-cluster val; held-out query clusters (drift), random / far")
def ae01(C):
    S = QS(C); refs = {}; table = {}
    for kind in ("random", "far"):
        ok, mc, mv, mt = drift_parts(C, kind)
        if not ok: continue
        Sq = second_moment(C.Qc[:NC][mc])
        for B in BS:
            _, keep = shrink_scen(C, S, B, Sq, ("val", mv), {"test_seen": ("test", mt)}, {"test_unseen": ("test", ~mt)}, refs,
                                  oracle=(("oracle_joint_full_log", C.Sq),), split=kind)
            for a, st in keep.items(): table.setdefault((B, a), []).append((kind, st))
    verdict_rows(C, table)


@AE("AE02", "AE01 with a small log (1k, 10k seen-cluster queries)")
def ae02(C):
    S = QS(C); refs = {}; table = {}
    for kind in ("random", "far"):
        ok, mc, mv, mt = drift_parts(C, kind)
        if not ok: continue
        Ls = C.Qc[:NC][mc]
        for m in (1000, 10000):
            mm = min(m, len(Ls)); Sq = second_moment(Ls[:mm])
            for B in BS:
                _, keep = shrink_scen(C, S, B, Sq, ("val", mv), {"test_seen": ("test", mt)}, {"test_unseen": ("test", ~mt)}, refs,
                                      oracle=(("oracle_joint_full_log", C.Sq),), split=kind, log_size=int(mm))
                for a, st in keep.items(): table.setdefault((B, a, mm), []).append((kind, st))
    for (B, a, mm), lst in table.items(): verdict_rows(C, {(B, a): lst}, log_size=int(mm))


@AE("AE03", "AE01 with in-modal queries (items as queries) as the shifted part: full log, and seen-cluster log + unseen + items")
def ae03(C):
    S = QS(C); S.add("items", items_as_queries(C, 1000, C.seed + 6)); refs = {}; table = {}
    for B in BS:
        _, keep = shrink_scen(C, S, B, C.Sq, ("val", None), {"test": ("test", None)}, {"items": ("items", None)}, refs,
                              oracle=(("oracle_joint_items_prior", sxu(C)),), scenario="full_log")
        for a, st in keep.items(): table.setdefault((B, a), []).append(("full_log", st))
    ok, mc, mv, mt = drift_parts(C, "random")
    if ok:
        Sq = second_moment(C.Qc[:NC][mc])
        for B in BS:
            _, keep = shrink_scen(C, S, B, Sq, ("val", mv), {"test_seen": ("test", mt)},
                                  {"test_unseen": ("test", ~mt), "items": ("items", None)}, refs,
                                  oracle=(("oracle_joint_items_prior", sxu(C)),), scenario="drift_random+items")
            for a, st in keep.items(): table.setdefault((B, a), []).append(("drift_random+items", st))
    verdict_rows(C, table)


def seen_cal(C, Ls, nq=2000):
    Q = np.ascontiguousarray(Ls[:min(nq, len(Ls))], F32); I, V = topk(Q, C.X, 100); return Q, I, V


@AE("AE04", "shrinkage inside the full joint+ (clip, gain, factor all re-chosen on seen val), equal bytes, under drift (random / far)")
def ae04(C):
    S = QS(C); rng = np.random.default_rng(C.seed); table = {}
    for kind in ("random", "far"):
        ok, mc, mv, mt = drift_parts(C, kind)
        if not ok: continue
        Ls = C.Qc[:NC][mc]; Sq = second_moment(Ls); cal = seen_cal(C, Ls); V = view(C, mv)
        for B in BS:
            T = Tof(C, B)
            curve = [run(C, S, "joint_qaware", B, shrink(C, Sq, lam, "Sx"), ["val"])[0] for lam in SLAMS]
            vals = [mn(r["val"][mv]) for r in curve]; ia, isafe = choose(vals, SLAMS)
            C.row(split=kind, B=B, arm="plain_joint_val_curve", target="Sx", lams=list(SLAMS), val_curve=[round(v, 6) for v in vals],
                  lam_argmax=SLAMS[ia], lam_safe=SLAMS[isafe])
            J = {}
            for lam in sorted({0.0, SLAMS[isafe], SLAMS[ia]}):
                J[lam] = jplus(view(C, mv, shrink(C, Sq, lam, "Sx")), T, cal, label=f"joint+ lam={lam}", log=False)["final"]
                rowA(C, J[lam], split=kind, B=B, arm=f"joint+ (seen log, lam={lam})", lam=lam, r10_test_seen=float(J[lam].rt[mt].mean()),
                     r10_test_unseen=float(J[lam].rt[~mt].mean()))
            ei = C.enc("iso_identity", B); iso = eve(V, ei, ei.encode(C.X), bt("iso", B, C.d))
            rowA(C, iso, split=kind, B=B, arm="iso", r10_test_seen=float(iso.rt[mt].mean()), r10_test_unseen=float(iso.rt[~mt].mean()))
            for rule, lam in (("safe", SLAMS[isafe]), ("argmax", SLAMS[ia])):
                if lam > 0:
                    contrasts(C, B, [(f"[{kind}] joint+shrink({rule}, lam={lam}) - joint+ [all test]", J[lam], J[0.0])], rng)
                    contrast_rows(C, B, [(f"[{kind}] joint+shrink({rule}) - joint+ [seen part]", abp(J[lam], mt), abp(J[0.0], mt)),
                                         (f"[{kind}] joint+shrink({rule}) - joint+ [unseen part]", abp(J[lam], ~mt), abp(J[0.0], ~mt))], rng)
                else:
                    C.row(split=kind, B=B, arm=f"joint+shrink({rule})", note="lam = 0 chosen on seen val: identical to joint+")
                res = {"iso": {"test": iso.rt}, "joint_seen": {"test": J[0.0].rt}, f"jplus_shrink_{rule}": {"test": J[lam].rt}}
                st = keep_row(C, res, f"jplus_shrink_{rule}", {"test_seen": ("test", mt)}, {"test_unseen": ("test", ~mt)}, B, split=kind,
                              scope="joint+ (iso has +32 bits)")
                table.setdefault((B, f"jplus_shrink_{rule}"), []).append((kind, st))
    verdict_rows(C, table)


# ---------------------------------------------------------------- exact channel + calibrated remainder (AE05-AE07)
def qmean_dir(C):
    m = C.Qc[:NC].mean(0).astype(F64); nr = np.linalg.norm(m)
    return (m / max(nr, 1e-30))[:, None], float(nr ** 2 / max(np.mean((C.Qc[:NC].astype(F64) ** 2).sum(1)), 1e-30))


def qpc_dirs(C, k):
    w, U = np.linalg.eigh(C.Sq); return U[:, np.argsort(-w)[:k]]


def chan_code(C, P, Tc):
    """Joint code (Tc bits) of the complement of span(P): basis from Pi Sx Pi and Pi Sq Pi (+ a tiny floor on span(P) so
    the basis is invertible; it gets 0 bits), and y = (x - mu) Pi A^T, so <q', y> = <Pi q, x - mu> exactly. The channel
    stores c = P^T (x - mu) (k floats = 32 k bits per item)."""
    P = np.linalg.qr(np.asarray(P, F64))[0]; Pi = np.eye(C.d) - P @ P.T
    Sxp = Pi @ C.Sx @ Pi; Sqp = Pi @ C.Sq @ Pi; Sqp = Sqp + 1e-3 * np.trace(Sqp) / C.d * (P @ P.T)
    e = build_any("joint_qaware", Sxp, Sqp, C.mu, Tc / C.d, C.alphas, C.deltas, np.random.default_rng(C.seed))
    assert int(np.sum(e.bits)) == Tc, (int(np.sum(e.bits)), Tc)
    e.Tf = np.ascontiguousarray((Pi @ e.T.T).astype(F32))
    c = np.empty((C.n, P.shape[1]), F32)
    for s, t in chunks(C.n): c[s:t] = (C.X[s:t].astype(F64) - C.mu) @ P
    return e, P.astype(F32), c


def chan_ev(C, e, Yc, P, bits, a=1.0, g=None):
    """score = a * <q' (* g), yhat> + <P^T q, c> + <q, mu>; Yc = [yhat | c]."""
    Qm = e.qmap(C.Qall)
    if g is not None: Qm = Qm * g
    return evq(C, np.c_[a * Qm, C.Qall @ P], Yc, C.Qall @ e.muf, bits)


def chan_cal(C, mode, e, Yc, P, Ys, Hs, nq=2000):
    """Global scale a of the code part (no per-item float): tier_ls / tier_unbiased from a random item sample, affine =
    within-query slope of (exact - channel) on the code score over the top-100 candidates of calibration queries."""
    if mode == "none": return 1.0
    if mode in ("tier_ls", "tier_unbiased"):
        ip = float((Ys.astype(F64) * Hs).sum()); n2 = float((Hs.astype(F64) ** 2).sum()); y2 = float((Ys.astype(F64) ** 2).sum())
        a = ip / max(n2, 1e-30) if mode == "tier_ls" else y2 / max(ip, 1e-3 * y2 + 1e-30)
    elif mode == "affine":
        Q = np.ascontiguousarray(C.Qc[:nq]); Qm = e.qmap(Q); qc = (Q @ P).astype(F32); off = Q @ e.muf
        I, _ = topk(np.c_[Qm, qc], Yc, 100, off); dd = Qm.shape[1]
        f = gather_scores(Qm, Yc[:, :dd], I).astype(F64); ch = gather_scores(qc, Yc[:, dd:], I).astype(F64)
        tg = gather_scores(Q, C.X, I).astype(F64) - off[:, None] - ch
        fc = f - f.mean(1, keepdims=True); tc = tg - tg.mean(1, keepdims=True)
        a = float((fc * tc).sum() / max((fc ** 2).sum(), 1e-30))
    else: raise ValueError(mode)
    assert np.isfinite(a), (mode, a)
    return float(np.clip(a, 0.05, 20.0))


def chan_gain_fit(C, e, Yh, c, P, lams, cal, qchunk=100):
    """dirs_w.gain_fit with the exact channel subtracted from the target (per-dimension gains of the remainder code)."""
    Q, I, V = cal; Qm = e.qmap(Q).astype(F32); off = Q @ e.muf; ch = gather_scores((Q @ P).astype(F32), c, I); dd = Yh.shape[1]
    G = np.zeros((dd, dd)); h = np.zeros(dd)
    for s in range(0, len(Q), qchunk):
        Fm = (Qm[s:s + qchunk, None, :] * Yh[I[s:s + qchunk]]).reshape(-1, dd).astype(F64)
        y = (V[s:s + qchunk] - off[s:s + qchunk, None] - ch[s:s + qchunk]).reshape(-1).astype(F64)
        G += Fm.T @ Fm; h += Fm.T @ y
    tr = np.trace(G) / dd
    return {lam: np.linalg.solve(G + lam * tr * np.eye(dd), h).astype(F32) for lam in lams}


def channel_block(C, T, P, cals, cal, label, gains=True):
    """Exact channel span(P) (32 k bits) + joint code of the remainder at T - 32 k bits; (kappa, calibration) chosen on
    Q_val, then per-dimension gains of the remainder (kept if r10_val improves). Returns per-calibration best arms,
    the overall val choice and the final arm (all at exactly T bits), or None if no code bits are left."""
    k = P.shape[1]; Tc = T - 32 * k; B = T / C.d
    if Tc <= 0:
        C.row(arm=label, B=B, skipped=f"code bits {Tc} <= 0 after {k} channel floats", bits_total=float(T)); return None
    e, Pf, c = chan_code(C, P, Tc); R = rsample(C, 100_000, seed=C.seed + 4); Ys = e.transform(C.X[R])
    base = np.asarray(e.scale, F64); allr = []
    for kap in KCH:
        Yh = enc_scale(e, C.X, base * kap); Yc = np.ascontiguousarray(np.c_[Yh, c]); Hs = Yh[R]; del Yh
        for cm in cals:
            a = chan_cal(C, cm, e, Yc, Pf, Ys, Hs); A = chan_ev(C, e, Yc, Pf, T, a)
            rowA(C, A, arm=label, B=B, stage="kappa_cal", kappa=kap, cal=cm, scale_a=a, code_bits=float(Tc), channel_floats=k)
            allr.append(((kap, cm, a), A))
        del Yc
    out = dict(per_cal={}, Tc=Tc)
    for cm in cals:
        p, A = best_of([r for r in allr if r[0][1] == cm]); out["per_cal"][cm] = A
        rowA(C, A, arm=f"{label} cal={cm}", B=B, kappa_val=p[0], scale_a=p[2], code_bits=float(Tc), channel_floats=k)
    p, A = best_of(allr); out["best"] = A; fin_ = A; how = "none"
    if gains:
        Yh = enc_scale(e, C.X, base * p[0]); Yc = np.ascontiguousarray(np.c_[Yh, c]); gs = chan_gain_fit(C, e, Yh, c, Pf, LAMS, cal); del Yh
        for l in LAMS:
            Ag = chan_ev(C, e, Yc, Pf, T, 1.0, gs[l])
            rowA(C, Ag, arm=label, B=B, stage="gain", kappa=p[0], cand=f"ridge={l:g}", code_bits=float(Tc), channel_floats=k)
            if better(Ag, fin_): fin_, how = Ag, f"ridge={l:g}"
        del Yc
    out["final"] = fin_
    rowA(C, fin_, arm=f"{label} (val choice)+gain", B=B, kappa_val=p[0], cal_val=p[1], gain=how, code_bits=float(Tc), channel_floats=k)
    return out


def chan_keep_row(C, B, A, Ref, name):
    md, lo, hi = paired_ci(A.rt, Ref.rt, np.random.default_rng(C.seed + 99))
    C.row(B=B, arm="keep", contrast=name, mean_delta=md, ci_lo=lo, ci_hi=hi, keep_dataset=int(lo > 0))


def channel_dir(C, P_of, cals, label):
    cal = calib_top(C); rng = np.random.default_rng(C.seed)
    for B in BS:
        T = Tof(C, B); J = jplus(C, T, cal, label="joint+"); ref_rows(C, B, J)
        for P, lab in P_of():
            ch = channel_block(C, T, P, cals, cal, f"{label}:{lab}")
            if ch is None: continue
            pairs = [(f"{lab} channel cal={cm} - joint(kappa_val) [same bits spent on code]", ch["per_cal"][cm], J["joint_kval"]) for cm in cals]
            if "none" in cals:
                pairs += [(f"{lab} channel cal={cm} - channel cal=none [calibration effect]", ch["per_cal"][cm], ch["per_cal"]["none"])
                          for cm in cals if cm != "none"]
            pairs += [(f"{lab} channel (val choice)+gain - joint(kappa_val)", ch["final"], J["joint_kval"]),
                      (f"{lab} channel (val choice)+gain - joint+", ch["final"], J["final"])]
            contrasts(C, B, pairs, rng)
            chan_keep_row(C, B, ch["best"], J["joint_kval"], f"{lab} calibrated channel (val choice) - joint(kappa_val)")


@AE("AE05", "exact query-mean channel <mq, x> (1 float) + joint code of the remainder, AFFINE calibration (vs none) chosen on val, equal bits_total with joint+")
def ae05(C):
    def P_of():
        P, share = qmean_dir(C); C.row(arm="diag", query_mean_energy_share=share); return [(P, "q_mean")]
    channel_dir(C, P_of, ("none", "affine"), "channel")


@AE("AE06", "AE05 with tier_ls / tier_unbiased calibration (global scale of the remainder code), equal bits_total")
def ae06(C):
    channel_dir(C, lambda: [(qmean_dir(C)[0], "q_mean")], ("none", "tier_ls", "tier_unbiased"), "channel")


@AE("AE07", "exact channel for the top-k query principal components (k = 1, 2, 4; 32k bits) + calibrated remainder, equal bits_total")
def ae07(C):
    channel_dir(C, lambda: [(qpc_dirs(C, k), f"qpc{k}") for k in (1, 2, 4) if k < C.d], ("none", "tier_ls", "affine"), "channel")


# ---------------------------------------------------------------- clip / companding / distortion / decoders (AE08-AE12)
def variant_dir(C, variants, Bs=BS, keep_tol=None):
    """For each B: the standard joint+ and each variant (name, jplus kwargs) at the same T; contrasts variant - joint+."""
    cal = calib_top(C); rng = np.random.default_rng(C.seed)
    for B in Bs:
        T = Tof(C, B); J = jplus(C, T, cal, label="joint+"); ref_rows(C, B, J)
        for name, kw in variants:
            V = jplus(C, T, cal, label=name, **kw); ref_rows(C, B, V, tag=name)
            contrasts(C, B, [(f"{name} - joint+", V["final"], J["final"]), (f"{name} (no factor) - joint+ (no factor)", V["nofac"], J["nofac"])], rng)
            if keep_tol is not None:
                md, lo, hi = paired_ci(V["final"].rt, J["final"].rt, np.random.default_rng(C.seed + 99))
                C.row(B=B, arm="keep", variant=name, mean_delta=md, ci_lo=lo, ci_hi=hi, no_loss=int(md >= -keep_tol),
                      rerank100_variant=V["final"].m["r10_rerank100"], rerank100_jplus=J["final"].m["r10_rerank100"],
                      floor_gain_rerank100=V["final"].m["r10_rerank100"] - J["final"].m["r10_rerank100"])


@AE("AE08", "empirical per-coordinate quantile clip replacing the Gaussian table inside joint+ (and Gaussian-only), equal bytes")
def ae08(C):
    variant_dir(C, (("joint+ empirical-quantile clip", dict(clips=clips_empirical())),
                    ("joint+ gaussian-table clip only", dict(clips=[(f"kappa={k}", q_kappa(k)) for k in KAPS]))), keep_tol=EQ_TOL)


def mulaw_q(y, b, c, mu_):
    """mu-law companding of one column on [-c, c], uniform midrise in the companded domain, expanded back."""
    b = int(min(max(b, 0), 8))
    if b == 0: return np.zeros_like(y)
    L = 1 << b; c = max(float(c), 1e-12); lm = np.log1p(mu_)
    u = np.sign(y) * np.log1p(mu_ * np.minimum(np.abs(y), c) / c) / lm
    k = np.clip(np.floor((u + 1) / 2 * L), 0, L - 1); uh = (k + 0.5) / L * 2 - 1
    return (np.sign(uh) * c * np.expm1(np.abs(uh) * lm) / mu_).astype(y.dtype)


def heavy_cols(e, Ys):
    if getattr(e, "_ae_heavy", None) is None:
        k = kurt_cols(Ys[:50_000]); e._ae_heavy = np.nonzero((e.bits > 0) & (k > KTHR))[0]
    return e._ae_heavy


def q_compand(mu_, qq, krest):
    """Heavy-tailed coordinates (excess kurtosis > KTHR): mu-law on [-c, c], c = qq-quantile of |y_i|; others Gaussian
    table x krest. Levels are a per-coordinate table (codebook); same bits."""
    def f(C, e, Yf, Ys):
        Yh = qz(Yf, e.bits, np.asarray(e.scale, F64) * krest)
        for i in heavy_cols(e, Ys):
            Yh[:, i] = mulaw_q(Yf[:, i], e.bits[i], np.quantile(np.abs(Ys[:, i]), qq), mu_)
        return Yh
    return f


@AE("AE09", "mu-law companding of the heavy-tailed joint coordinates (mu, range on val) as extra clip candidates in joint+, equal bytes")
def ae09(C):
    cal = calib_top(C); rng = np.random.default_rng(C.seed)
    for B in BS:
        T = Tof(C, B); e = jenc_total(C, T); R = rsample(C, 50_000, seed=C.seed + 5)
        hv = heavy_cols(e, e.transform(C.X[R])); C.row(B=B, arm="diag", n_heavy=int(len(hv)), n_active=int((e.bits > 0).sum()),
                                                      heavy_bits=",".join(str(int(e.bits[i])) for i in hv[:32]))
        J = jplus(C, T, cal, label="joint+"); ref_rows(C, B, J)
        if len(hv) == 0:
            C.row(B=B, arm="joint+ companding", skipped="no heavy-tailed coordinate: companding = joint+", bits_total=float(T)); continue
        cands = [(f"compand_mu={m}_q={q}_krest={kr}", q_compand(m, q, kr)) for m in (8, 64) for q in (0.999, 0.9999) for kr in (1.0, 2.0)]
        V = jplus(C, T, cal, clips=clips_std() + cands, label="joint+ companding"); ref_rows(C, B, V, tag="joint+ companding")
        contrasts(C, B, [("joint+ companding - joint+", V["final"], J["final"])], rng)


def emp_tables(C, m=50_000):
    """Empirical distortion D_i(b) (a_i * MSE) of the joint coordinates (unrotated basis) on an item sample: De at the
    Gaussian clip, Do at the best clip multiplier per (i, b) (W08)."""
    W, _ = joint_basis(C.Sx, C.Sq); Wi = np.linalg.inv(W); s_ = np.maximum(np.diag(W @ C.Sx @ W.T), 1e-30)
    a_ = np.diag(Wi.T @ C.Sq @ Wi); R = rsample(C, m, seed=C.seed + 6)
    Z = ((C.X[R] - C.mu.astype(F32)) @ W.T.astype(F32)).astype(F32); sg = np.sqrt(s_)
    KS = (0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0); De = np.zeros((C.d, 9)); Do = np.zeros((C.d, 9))
    for i in range(C.d):
        z = Z[:, i]; De[i, 0] = Do[i, 0] = a_[i] * float(np.mean(z.astype(F64) ** 2))
        for b in range(1, 9):
            ms = [float(np.mean((uq1(z, b, C.alphas[b] * sg[i] * k) - z).astype(F64) ** 2)) for k in KS]
            De[i, b] = a_[i] * ms[1]; Do[i, b] = a_[i] * min(ms)
    return W, De, Do


def mk_tab(C, W, Dt):
    Sxt = W @ C.Sx @ W.T

    def mk(Tb):
        bits = greedy_tab(Dt, Tb); assert int(bits.sum()) == Tb, (int(bits.sum()), Tb)
        return Encoder(W, bits, C.mu, Sxt, C.alphas, block_rotate=True, rng=np.random.default_rng(C.seed))
    return mk


@AE("AE10", "bit allocation from the empirical distortion D_i(b) (greedy, Gaussian clip / best clip) instead of the Gaussian model, inside joint+, equal bytes")
def ae10(C):
    W, De, Do = emp_tables(C)
    for B in BS:
        T = Tof(C, B); bg = jenc_total(C, T).bits
        for nm, Dt in (("De", De), ("Do", Do)):
            b2 = greedy_tab(Dt, T)
            C.row(B=B, arm="diag", table=nm, bits_changed=int(np.abs(np.sort(b2)[::-1] - np.sort(bg)[::-1]).sum()),
                  max_bits=int(b2.max()), n_zero_bit=int((b2 == 0).sum()), n_zero_bit_gauss=int((bg == 0).sum()))
    variant_dir(C, (("joint+ empirical-D bits (gauss clip)", dict(mk=mk_tab(C, W, De))),
                    ("joint+ empirical-D bits (best clip)", dict(mk=mk_tab(C, W, Do)))))


@AE("AE11", "linear MMSE decoder (diagonal / full ridge) after the clip, folded into the query map (no memory), inside joint+, equal bytes")
def ae11(C):
    variant_dir(C, (("joint+ MMSE decoder", dict(posts=posts_mmse(), fold_check=True)),))


@AE("AE12", "predict the 0-bit coordinates from the coded ones (linear ridge, folded into the query map) inside joint+, equal bytes")
def ae12(C):
    variant_dir(C, (("joint+ zero-bit prediction", dict(posts=[(f"zero_pred_ridge={l:g}", post_zero(l)) for l in (1e-4, 1e-2, 1.0)],
                                                      fold_check=True)),))


# ---------------------------------------------------------------- supervised propensity, tiers, greedy levels (AE13-AE15)
WBL = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)            # blend weights: log1p(count) + w * model prediction


def item_feats(C, Qlog, r=32, chunk=32768):
    """Item features (standardised): projections on the top-r eigenvectors of the log's Sq and their squares, <mq, x>,
    |x|, x' Sq x, log analytic propensity. Built from the given log only."""
    Q = np.ascontiguousarray(Qlog, F32); mq = Q.mean(0).astype(F64); Sq = second_moment(Q)
    w, U = np.linalg.eigh(Sq); U = U[:, np.argsort(-w)[:min(r, C.d)]]; rk = U.shape[1]
    pi = propensities(C.X, Q[:20000])[0]; F = np.empty((C.n, 2 * rk + 4))
    for s in range(0, C.n, chunk):
        Xc = C.X[s:s + chunk].astype(F64); z = (Xc - C.mu) @ U
        F[s:s + chunk, :rk] = z; F[s:s + chunk, rk:2 * rk] = z * z; F[s:s + chunk, 2 * rk] = Xc @ mq
        F[s:s + chunk, 2 * rk + 1] = np.linalg.norm(Xc, axis=1); F[s:s + chunk, 2 * rk + 2] = ((Xc @ Sq) * Xc).sum(1)
    F[:, -1] = np.log(np.maximum(pi, 1e-12)); raw = dict(mean_proj=F[:, 2 * rk].copy(), norm=F[:, 2 * rk + 1].copy(), analytic=pi)
    F = (F - F.mean(0)) / np.maximum(F.std(0), 1e-12); assert np.isfinite(F).all()
    return F, raw


def fit_prop(F, cnt, seed, lams=(1e-6, 1e-4, 1e-2, 1.0)):
    """Ridge of log1p(count) on the features; lambda by Spearman on 20 % held-out items; refit on all items."""
    t = np.log1p(cnt); ii = np.random.default_rng(seed).permutation(len(t)); h = ii[:max(1, len(t) // 5)]; f = ii[len(h):]
    tm = t[f].mean(); G = F[f].T @ F[f]; g = F[f].T @ (t[f] - tm); tr = np.trace(G) / len(G); best = None
    for lam in lams:
        w = np.linalg.solve(G + lam * tr * np.eye(len(G)), g); r = sp(F[h] @ w, t[h])
        if r is not None and (best is None or r > best[1] + 1e-12): best = (lam, r)
    lam = best[0] if best else lams[-1]; G = F.T @ F; tr = np.trace(G) / len(G)
    w = np.linalg.solve(G + lam * tr * np.eye(len(G)), F.T @ (t - t.mean()))
    return F @ w + t.mean(), lam, (best[1] if best else None)


def prop_cache(C):
    """Counts of the log halves (A = Qc[:45k] split in A1 / A2, B = Qc[45k:90k]); blend weight chosen A1 -> A2 (no B);
    model on the 90k counts with features of the 90k log (for tiers). Cached on the context."""
    c = C.__dict__.setdefault("_ae_cache", {})
    if "prop" in c: return c["prop"]
    L = C.Qc[:NC]; h = len(L) // 2; q = h // 2
    cA1, cA2, cB = counts(C, L[:q]), counts(C, L[q:h]), counts(C, L[h:2 * h])
    F1, _ = item_feats(C, L[:q]); p1, lam1, _ = fit_prop(F1, cA1, C.seed + 13); del F1
    wr = [sp(np.log1p(cA1) + w * p1, cA2) for w in WBL]; wbest = WBL[int(np.argmax([-1 if r is None else r for r in wr]))]
    c90 = cA1 + cA2 + cB; F9, _ = item_feats(C, L[:2 * h]); p90, lam90, hr90 = fit_prop(F9, c90, C.seed + 14); del F9
    jit = 1e-9 * np.random.default_rng(C.seed + 15).random(C.n)
    c["prop"] = dict(cA1=cA1, cA2=cA2, cB=cB, w=wbest, w_curve=wr, c90=c90, p90=p90, lam90=lam90, hr90=hr90,
                     scores=dict(emp90k=np.log1p(c90) + jit, model90k=p90 + jit, blend90k=np.log1p(c90) + wbest * p90 + jit))
    return c["prop"]


@AE("AE13", "supervised propensity: ridge of log-count on item features (query-PC projections, <mq,x>, |x|, x'Sq x, analytic), fit on half the log, Spearman on the other half / test")
def ae13(C):
    P = prop_cache(C); L = C.Qc[:NC]; h = len(L) // 2; cA = P["cA1"] + P["cA2"]; cB = P["cB"]
    o = np.bincount(C.gt[:, :100].ravel(), minlength=C.n).astype(F64)          # test oracle (diagnostic only)
    FA, raw = item_feats(C, L[:h]); pA, lam, hr = fit_prop(FA, cA, C.seed + 16); del FA
    C.row(arm="model_fit", ridge=lam, rho_heldout_items_fit_half=hr, blend_w_chosen_A1_to_A2=P["w"],
          blend_curve_A1_to_A2=[None if r is None else round(r, 6) for r in P["w_curve"]], n_features=int(2 * min(32, C.d) + 4))
    preds = dict(empirical_half=np.log1p(cA), model=pA, blend=np.log1p(cA) + P["w"] * pA, analytic=raw["analytic"],
                 mean_proj=raw["mean_proj"], norm=raw["norm"])
    res = {}
    for nm, s in preds.items():
        res[nm] = (sp(s, cB), sp(s, o))
        C.row(arm=nm, spearman_other_half=res[nm][0], spearman_test_oracle=res[nm][1], oracle=1, log_half_size=int(h))
    for nm in ("model", "blend"):
        r = res[nm][1]
        C.row(arm="keep", predictor=nm, spearman_test_oracle=r, spearman_other_half=res[nm][0], oracle=1, keep_pass=int(r is not None and r > 0.4),
              gain_over_empirical_other_half=None if res[nm][0] is None or res["empirical_half"][0] is None else res[nm][0] - res["empirical_half"][0])


def tier_eval(C, Tt, bits):
    A = evI(C, Tt.topk(bits, "val0"), float(C.d * np.mean(bits)))
    return A, Tt.choose_cal(bits, VAL_CANDS0)


@AE("AE14", "tiers from the AE13 propensity with a 2-bit floor (2/3, 2/4 at 2.5 and 3 bits) vs joint+ at equal bytes, after rerank 100")
def ae14(C):
    P = prop_cache(C); cal = calib_top(C); rng = np.random.default_rng(C.seed)
    scores = dict(P["scores"]); scores["random"] = np.random.default_rng(C.seed + 17).random(C.n)
    C.row(arm="diag", model_ridge=P["lam90"], model_rho_heldout=P["hr90"], blend_w=P["w"])
    for B, plans in ((2.5, ((2, 3, 0.5), (2, 4, 0.25))), (3.0, ((2, 4, 0.5),))):
        T = Tof(C, B); J = jplus(C, T, cal, label="joint+"); ref_rows(C, B, J); res = []
        for kap in (1.0, 1.5):
            Tt = CTiers(C, "joint_qaware", (2, 3, 4), kappa={2: kap, 3: kap, 4: kap})
            for sn, sc in scores.items():
                for pl in plans:
                    bits = tier_assign(sc, C.n, pl); A, cc = tier_eval(C, Tt, bits)
                    rowA(C, A, B=B, arm="tiers", score=sn, plan=str(pl), kappa=kap, cal=cc); res.append(((sn, pl, kap, cc), A))
            del Tt
        best = best_of([r for r in res if r[0][0] != "random"]); p, A = best
        rowA(C, A, B=B, arm="tiers (val choice)", score=p[0], plan=str(p[1]), kappa=p[2], cal=p[3])
        rnd = [r for r in res if r[0][0] == "random" and r[0][1:3] == p[1:3]][0][1]
        if abs(A.bits - J["final"].bits) > 1e-9:
            C.row(B=B, arm="tiers (val choice)", skipped=f"unequal memory {A.bits} vs {J['final'].bits} (n * frac not integer)"); continue
        contrasts(C, B, [("tiers(AE13 propensity, val choice) - joint+", A, J["final"]),
                         ("tiers(val choice) - tiers(random score, same plan / kappa)", A, rnd)], rng)


def greedy4(p, errs, budget, use_err):
    """P03 greedy: start at 1 bit, give one level (d bits) at a time to the item of largest value p_j * (err_b - err_b+1)
    (use_err) or p_j, up to 4 levels; exactly `budget` levels in total."""
    n = len(p); bits = np.ones(n, np.int8); v = lambda j, b: -(p[j] * ((errs[b][j] - errs[b + 1][j]) if use_err else 1.0))
    h = [(v(j, 1), j) for j in range(n)]; heapq.heapify(h); used = 0
    while used < budget and h:
        _, j = heapq.heappop(h); bits[j] += 1; used += 1
        if bits[j] < 4: heapq.heappush(h, (v(j, int(bits[j])), j))
    return bits


@AE("AE15", "greedy 4-level allocation 1/2/3/4 bits per item (P03: propensity x error reduction), variant / kappa / calibration chosen on val, vs joint+ at equal bytes")
def ae15(C):
    P = prop_cache(C); cal = calib_top(C); rng = np.random.default_rng(C.seed)
    props = dict(emp90k=P["c90"] + 1.0 + 1e-9 * np.arange(C.n)[::-1] / C.n, model90k=np.exp(np.clip(P["scores"]["blend90k"], -30, 30)))
    for B in (1.5, 2.0):
        T = Tof(C, B); J = jplus(C, T, cal, label="joint+"); ref_rows(C, B, J); res = []; budget = int(round((B - 1) * C.n))
        for kap in (1.0, 1.5):
            Tt = CTiers(C, "joint_qaware", (1, 2, 3, 4), kappa={b: kap for b in (1, 2, 3, 4)}); errs = {b: err_sq(Tt, b) for b in (1, 2, 3, 4)}
            for pn, p in props.items():
                for ue in (True, False):
                    bits = greedy4(p, errs, budget, ue); A, cc = tier_eval(C, Tt, bits); nm = f"greedy4:{pn}:{'prop_x_err' if ue else 'prop'}"
                    rowA(C, A, B=B, arm=nm, kappa=kap, cal=cc, share=[int(x) for x in np.bincount(bits, minlength=5)[1:]]); res.append(((nm, kap, cc), A))
            f2 = (B - 1) / 2
            for pl in ((1, 3, f2), (1, 2, B - 1)):
                if pl[2] >= 1: continue
                bits = tier_assign(props["emp90k"], C.n, pl); A, cc = tier_eval(C, Tt, bits)
                rowA(C, A, B=B, arm="two_tier_reference", plan=str(pl), kappa=kap, cal=cc)
            del Tt, errs
        p, A = best_of(res); rowA(C, A, B=B, arm="greedy4 (val choice)", variant=p[0], kappa=p[1], cal=p[2])
        if abs(A.bits - J["final"].bits) > 1e-9:
            C.row(B=B, arm="greedy4 (val choice)", skipped=f"unequal memory {A.bits} vs {J['final'].bits}"); continue
        contrasts(C, B, [("greedy4 (val choice) - joint+", A, J["final"])], rng)


# ---------------------------------------------------------------- query quantisation, tenants, groups, factor bits (AE16-AE19)
def qquant(Qm, m, sd, bits, alphas, kq):
    """Per-coordinate uniform quantisation of the mapped queries around the calibration mean (0-bit coords -> mean)."""
    sc = np.asarray(alphas)[np.minimum(bits, 8)] * sd * kq
    return (quantize_codes((Qm - m).astype(F32), bits, np.maximum(sc, 1e-12))[1] + m).astype(F32)


@AE("AE16", "query quantisation with bits by coordinate importance (a_i E yhat_i^2; a_i ~ 1 in the joint basis) vs uniform per coordinate vs per-query max-abs, joint+ items")
def ae16(C):
    cal = calib_top(C); rng = np.random.default_rng(C.seed)
    for B in BS:
        T = Tof(C, B); J = jplus(C, T, cal, keep=True, label="joint+"); ref_rows(C, B, J); e, Yh = J["e"], J["Yh"]
        Qm = e.qmap(C.Qall); off = C.Qall @ e.muf; Qc = e.qmap(C.Qc[:20000]).astype(F64)
        m, sd = Qc.mean(0).astype(F32), np.sqrt(np.maximum(Qc.var(0), 1e-30)); aq = (Qc ** 2).mean(0)
        y2 = (Yh[rsample(C, 100_000, seed=C.seed + 7)].astype(F64) ** 2).mean(0); w = aq * y2
        C.row(B=B, arm="diag", a_min=float(aq.min()), a_max=float(aq.max()), a_median=float(np.median(aq)), n_coords_zero_item_energy=int((y2 <= 0).sum()))
        Af = evq(C, Qm, Yh, off, T); rowA(C, Af, B=B, arm="float query", query_bits=32 * C.d)
        for bq in (2, 4, 8):
            arms = {}
            sc = np.abs(Qm).max(1, keepdims=True) / (2 ** (bq - 1) - 0.5)
            A = evq(C, (np.round(Qm / np.maximum(sc, 1e-30)) * sc).astype(F32), Yh, off, T); arms["perquery_maxabs"] = A
            rowA(C, A, B=B, arm="perquery_maxabs", qbits_per_dim=bq, query_bits=bq * C.d + 32)
            for nm, qb in (("percoord_uniform", np.full(C.d, bq)), ("importance_alloc", allocate_bits(w, bq * C.d, C.deltas, 8))):
                res = []
                for kq in (1.0, 1.5, 2.0):
                    A = evq(C, qquant(Qm, m, sd, qb, C.alphas, kq), Yh, off, T); res.append((kq, A))
                    rowA(C, A, B=B, arm=nm, qbits_per_dim=bq, kq=kq, query_bits=int(qb.sum()), n_zero_bit_query=int((qb == 0).sum()))
                kq, A = best_of(res); arms[nm] = A; rowA(C, A, B=B, arm=f"{nm} (kq on val)", qbits_per_dim=bq, kq=kq, query_bits=int(qb.sum()))
            contrasts(C, B, [(f"q{bq}: importance_alloc - percoord_uniform [equal query bits]", arms["importance_alloc"], arms["percoord_uniform"]),
                             (f"q{bq}: importance_alloc - float query [query bits differ]", arms["importance_alloc"], Af),
                             (f"q{bq}: perquery_maxabs - float query [query bits differ]", arms["perquery_maxabs"], Af)], rng)
        del J, Yh


def tenants(C, K=4):
    Cn, lc, lv, lt = qclusters(C, 16); perm = np.random.default_rng(C.seed + 17).permutation(16)
    tmap = np.empty(16, int); tmap[perm] = np.arange(16) // (16 // K)
    return tmap[lc], tmap[lv], tmap[lt]


def assemble(C, parts):
    """parts: [(rows of Qall, I_rows)] -> full I."""
    I = np.empty((len(C.Qall), 100), np.int64); seen = np.zeros(len(C.Qall), bool)
    for rows, Ir in parts: I[rows] = Ir; seen[rows] = True
    assert seen.all(); return I


def tenant_maps(C, e, Yh, Qm, off, trows, tval, cands):
    """cands[t] = [(name, Qm_t, off_t) over all Qall rows]: one top-k pass per candidate index, per tenant choice on its
    own val rows; returns the assembled I and the chosen names."""
    K = len(trows); nc = len(cands[0]); Is = []
    for j in range(nc):
        Qj = Qm.copy(); oj = off.copy()
        for t in range(K): Qj[trows[t]] = cands[t][j][1][trows[t]]; oj[trows[t]] = cands[t][j][2][trows[t]]
        Is.append(topk(np.ascontiguousarray(Qj, F32), Yh, 100, oj)[0])
    parts, chosen = [], []
    for t in range(K):
        vr = tval[t]
        sc = [float(recall_rows(Is[j][vr], C.gv[vr], 10).mean()) if len(vr) else 0.0 for j in range(nc)]
        j = 0
        for jj in range(1, nc):
            if sc[jj] > sc[j] + 1e-12: j = jj
        parts.append((trows[t], Is[j][trows[t]])); chosen.append(cands[t][j][0])
    return assemble(C, parts), chosen


@AE("AE17", "multi-tenant: one item code, per-tenant query maps (gains / MMSE on tenant-selected items, folded) vs pooled joint+ vs separate codes per tenant")
def ae17(C):
    K = 4; tc, tv, tt = tenants(C, K); rng = np.random.default_rng(C.seed); cal = calib_top(C); L = C.Qc[:NC]
    tval = [np.nonzero(tv == t)[0] for t in range(K)]; trows = [np.r_[tval[t], C.nv + np.nonzero(tt == t)[0]] for t in range(K)]
    C.row(arm="diag", tenants=K, log_sizes=[int((tc == t).sum()) for t in range(K)], nq_val=[int(len(v)) for v in tval],
          nq_test=[int((tt == t).sum()) for t in range(K)])
    if min(int((tc == t).sum()) for t in range(K)) < 100:
        C.row(arm="multi-tenant", skipped="a tenant has < 100 logged queries"); return
    tcal =[seen_cal(C, L[tc == t]) for t in range(K)]
    for B in BS:
        T = Tof(C, B); J = jplus(C, T, cal, keep=True, label="joint+ pooled"); ref_rows(C, B, J, tag="joint+ pooled")
        e, Yh = J["e"], J["Yh"]; Qm = e.qmap(C.Qall); off = C.Qall @ e.muf; arms = {"pooled": J["final"]}
        cg = []
        for t in range(K):
            gs = gain_fit(C, e, Yh, LAMS, tcal[t]); cg.append([("none", Qm, off)] + [(f"ridge={l:g}", Qm * gs[l], off) for l in LAMS])
        I, ch = tenant_maps(C, e, Yh, Qm, off, trows, tval, cg); arms["tenant_gain"] = evI(C, I, T)
        rowA(C, arms["tenant_gain"], B=B, arm="pooled code + per-tenant gain (folded)", chosen=ch)
        cm = []
        for t in range(K):
            items = np.unique(tcal[t][1].ravel()); items = items[np.random.default_rng(C.seed + t).permutation(len(items))[:50_000]]
            Y = e.transform(C.X[items]).astype(F64); H = np.c_[Yh[items], np.ones(len(items))].astype(F64); G = H.T @ H; tr = np.trace(G) / len(G)
            lst = [("none", Qm, off)]
            for l in (1e-4, 1e-2, 1.0):
                M = np.linalg.solve(G + l * tr * np.eye(len(G)), H.T @ Y); Mm, c = M[:-1].astype(F32), M[-1].astype(F32)
                lst.append((f"ridge={l:g}", Qm @ Mm.T, off + Qm @ c))
            cm.append(lst)
        I, ch = tenant_maps(C, e, Yh, Qm, off, trows, tval, cm); arms["tenant_mmse"] = evI(C, I, T)
        rowA(C, arms["tenant_mmse"], B=B, arm="pooled code + per-tenant MMSE on selected items (folded)", chosen=ch)
        del Yh, J["Yh"]
        for nm, Tk in (("separate codes (equal memory)", T // K), ("separate codes (K x memory, reference)", T)):
            if Tk <= 0: C.row(B=B, arm=nm, skipped="0 bits per tenant"); continue
            parts = []
            for t in range(K):
                et = build_any("joint_qaware", C.Sx, second_moment(L[tc == t]), C.mu, Tk / C.d, C.alphas, C.deltas, np.random.default_rng(C.seed))
                Yt = et.encode(C.X); Qr = C.Qall[trows[t]]; parts.append((trows[t], topk(et.qmap(Qr), Yt, 100, Qr @ et.muf)[0])); del Yt
            arms[nm] = evI(C, assemble(C, parts), K * Tk); rowA(C, arms[nm], B=B, arm=nm, code_bits_per_tenant=Tk, unequal_memory=int(K * Tk != T))
        for nm, A in arms.items():
            for t in range(K):
                mt = tt == t; C.row(B=B, arm=nm, tenant=t, r10_tenant=float(A.rt[mt].mean()) if mt.any() else None, bits_total=A.bits)
        pairs = [("pooled+tenant gain - joint+ pooled", arms["tenant_gain"], arms["pooled"]),
                 ("pooled+tenant MMSE - joint+ pooled", arms["tenant_mmse"], arms["pooled"])]
        se = arms["separate codes (equal memory)"] if "separate codes (equal memory)" in arms else None
        if se is not None and abs(se.bits - J["joint"].bits) < 1e-9: pairs.append(("separate codes (equal memory) - joint pooled (kappa=1)", se, J["joint"]))
        elif se is not None: C.row(B=B, arm="separate codes (equal memory)", note=f"T={T} not divisible by K={K}: no contrast")
        contrasts(C, B, pairs, rng)


def coord_groups(e, G):
    """G groups of the active coordinates by index (= by mu_i = a_i s_i: rows sorted by mu, bits non-increasing)."""
    act = np.nonzero(e.bits > 0)[0]; g = np.full(len(e.bits), -1); g[act] = (np.arange(len(act)) * G) // max(len(act), 1); return g


def q_group(kv, G):
    kv = np.asarray(kv, F64)

    def f(C, e, Yf, Ys):
        g = coord_groups(e, G); return qz(Yf, e.bits, np.asarray(e.scale, F64) * np.where(g >= 0, kv[np.maximum(g, 0)], 1.0))
    return f


@AE("AE18", "clip multiplier per coordinate group (G = 2, 4 groups by mu_i = a_i s_i; coordinate descent on val) as clip candidates in joint+, equal bytes")
def ae18(C):
    cal = calib_top(C); rng = np.random.default_rng(C.seed)
    for B in BS:
        T = Tof(C, B); e = jenc_total(C, T); Yf = yfull(e, C.X); Ys = Yf[rsample(C, 200_000, seed=C.seed + 1)]; a = qweights(e, C.Sq)
        C.row(B=B, arm="diag", a_min=float(a[e.bits > 0].min()), a_max=float(a[e.bits > 0].max()), note="a_i ~ 1 in the joint basis: groups by mu")
        g0 = best_of([(k, eve(C, e, q_kappa(k)(C, e, Yf, Ys), T)) for k in KAPS]); k0 = g0[0]; cands = []
        for G in (2, 4):
            kv, cur = [k0] * G, g0[1]
            for _ in range(2):
                changed = False
                for g in range(G):
                    for k in KAPS:
                        if k == kv[g]: continue
                        kt = list(kv); kt[g] = k; A = eve(C, e, q_group(kt, G)(C, e, Yf, Ys), T)
                        if better(A, cur): kv, cur, changed = kt, A, True
                if not changed: break
            rowA(C, cur, B=B, arm=f"group_kappa G={G} (descent on val, no gain/factor)", kappas=[float(x) for x in kv], kappa_global_val=k0)
            cands.append((f"group{G}:" + ",".join(f"{x:g}" for x in kv), q_group(kv, G)))
        del Yf, Ys, e
        J = jplus(C, T, cal, label="joint+"); ref_rows(C, B, J)
        V = jplus(C, T, cal, clips=clips_std() + cands, label="joint+ group clip"); ref_rows(C, B, V, tag="joint+ group clip")
        contrasts(C, B, [("joint+ group clip - joint+", V["final"], J["final"])], rng)


@AE("AE19", "joint+ factor bit-width 2 vs 4 vs 8 (code T - fb bits), equal bytes; val choice over {2, 4, 8} vs standard 4-bit joint+")
def ae19(C):
    cal = calib_top(C); rng = np.random.default_rng(C.seed)
    for B in BS:
        T = Tof(C, B); J = jplus(C, T, cal, fbits=(2, 4, 8), label="joint+ fb in {2,4,8}"); std = std_from(J, 4)
        ref_rows(C, B, J, tag="joint+ (factor bits on val)"); rowA(C, std, B=B, arm="joint+ (4-bit factor, standard)")
        pairs = [("joint+ (fb on val) - joint+ (fb=4)", J["final"], std)]
        for fb, lst in J["fac"].items():
            kind, A = best_of(lst); rowA(C, A, B=B, arm=f"factor fb={fb} (kind on val)", kind=kind, code_bits=float(T - fb))
            pairs.append((f"factor fb={fb} - no factor (T-bit code)", A, J["nofac"]))
        contrasts(C, B, pairs, rng)


# ---------------------------------------------------------------- summary (AE20)
@AE("AE20", "summary: joint+ vs its main extensions at equal bytes (empirical clip, MMSE decoder, factor bits, in-dist shrinkage, calibrated channel, all-in); which to keep")
def ae20(C):
    cal = calib_top(C); rng = np.random.default_rng(C.seed); S = QS(C)
    for B in BS:
        T = Tof(C, B); Jf = jplus(C, T, cal, fbits=(2, 4, 8), label="joint+ fb{2,4,8}", log=False); std = std_from(Jf, 4)
        rowA(C, std, B=B, arm="joint+")
        arms = {"factor bits on val": Jf["final"]}
        arms["empirical clip"] = jplus(C, T, cal, clips=clips_std() + clips_empirical(), label="clip+", log=False)["final"]
        arms["MMSE decoder"] = jplus(C, T, cal, posts=posts_mmse(), label="mmse", log=False)["final"]
        curve = [run(C, S, "joint_qaware", B, shrink(C, C.Sq, lam, "Sx"), ["val"])[0] for lam in SLAMS]
        _, isafe = choose([mn(r["val"]) for r in curve], SLAMS); lam = SLAMS[isafe]
        arms[f"shrink lam={lam} (safe, in-dist)"] = std if lam == 0 else jplus(view(C, None, shrink(C, C.Sq, lam, "Sx")), T, cal, log=False)["final"]
        ch = channel_block(C, T, qmean_dir(C)[0], CALS_ALL, cal, "channel:q_mean")
        if ch is not None: arms["calibrated q-mean channel"] = ch["final"]
        arms["all-in"] = jplus(C, T, cal, clips=clips_std() + clips_empirical(), posts=posts_mmse(), fbits=(2, 4, 8), label="all-in", log=False)["final"]
        keepl, harm = [], []
        for nm, A in arms.items():
            rowA(C, A, B=B, arm=nm)
            md, lo, hi = paired_ci(A.rt, std.rt, np.random.default_rng(C.seed + 99))
            if lo > 0: keepl.append(nm)
            if hi < 0: harm.append(nm)
        contrasts(C, B, [(f"{nm} - joint+", A, std) for nm, A in arms.items()], rng)
        C.row(B=B, arm="recommendation", significant_gain=keepl, significant_loss=harm, bits_total=float(T))
