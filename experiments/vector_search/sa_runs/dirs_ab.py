"""Family AB (round 4): when does knowing the query distribution win? Query-item shift as the explanatory variable.

Thesis under test (research_plan/DIRECTIONS_R4.md, AB): at equal bytes, the scalar code in the query-aware joint basis
(joint+) beats the data-aware vector quantiser AVQ-PQ (ScaNN) when the query distribution departs from the item
distribution; the margin grows with a quantity measurable BEFORE encoding (shift between Sq and Sx) and vanishes when
queries ~ items (the Deep-1M loss). AB measures the shift (AB01, AB04, AB17), moves it under control on real data
(AB02, AB03, AB18, AB19), changes the other candidate causes (d: AB07, AB08; norms: AB09; basis vs quantiser: AB05, AB06,
AB10, AB12), builds synthetic phase maps (AB14-AB16), and tests prediction / selection (AB11, AB13, AB20).

Conventions.
* Shift metrics (shift_metrics) use only C.Sq (uncentred second moment of the calibration log), the query mean m_q of
  the log, C.Sx (centred item covariance) and C.mu; scale is normalised away (both second moments rescaled to trace d).
* Controlled shifts modify ONLY the query sets (cal, val, test) with the same transform; exact ground truth of the
  modified val / test queries is recomputed (qctx, qvs.sa.topk). Items-modifying variants (AB07-AB09) build a new context
  (dirs_g.subctx: moments and ground truth recomputed). Synthetic problems (AB14-AB16, AB20) generate their own data
  inside the direction (only C.n is used, as a size cap) with seeds derived from C.seed.
* joint+ = dirs_w.joint_plus at exactly T = 8 * floor(B d / 8) bits per item (side info included); AVQ-PQ = baselines.AVQPQ
  with nbytes = T / 8 sub-spaces of 256 centroids (dims zero-padded), trained on a random item sample, threshold T_avq
  chosen on the context's Q_val. AVQ codes do not depend on queries, so one AvqBank serves every query distribution over
  the same items. Every joint+ vs AVQ comparison goes through dirs_w.contrast_rows (asserts equal bits_total).
* Memory: bits_total = bits per item including side info (32 bits per stored float); codebooks / rotations / bases are
  global (not per item) and reported separately where relevant. Q_val chooses every knob; Q_test only reports.
* Budget: AVQ cost model (Kaggle, measured in round 3): encode 1.8e-5 s per item per sub-space, fit ~1.5e-4 s per
  training item per sub-space (6 iterations). Each direction splits AB_AVQ_BUDGET_H hours over its banks; a bank that
  does not fit uses a cheaper rung (training sample 20k -> 10k, T grid {.1,.2,.3} -> {.1,.2}, 5k, then T = .1 only) and writes a summary='budget' row."""
import os, time
import numpy as np
from scipy.stats import spearmanr
from .directions import D
from .data import log
from .dirs_g import subctx
from .dirs_w import (joint_plus, plus_variant, contrast_rows, paired_ci, calib_top, rsample, chunks, yfull, qz, padc,
                     LinMap, KAPS, qweights)
from .dirs_v import Basis, PQ, AnisoSQ, lift, ytrans
from .dirs_x import steer, items_as_queries, subspace, spectrum_stats, qclusters, drift_masks
from .baselines import AVQPQ, OPQ, eta_of
from qvs.core import Encoder, allocate_bits, random_orthogonal, second_moment, quantize_codes
from qvs.methods import joint_basis, psd_sqrt, build
from qvs.sa import topk, recall_rows

F32, F64 = np.float32, np.float64
BS = (1.0, 2.0)                                   # bit rates of the joint+ vs AVQ duels (AVQ cost: B <= 2)
TS_FULL = (0.1, 0.2, 0.3)                         # ScaNN threshold grid (chosen on Q_val)
NTR = 20_000                                      # AVQ / OPQ / PQ training sample
LADDER = ((TS_FULL, NTR), (TS_FULL, 10_000), ((0.1, 0.2), 10_000), ((0.1, 0.2), 5_000),
          ((0.1,), 5_000))   # every rung keeps T = 0.1; last rung (review r4): encode cost ~ n * nsub * |T grid| does not
                             # shrink with the training sample, so only a 1-T rung halves it (AB05 dbp/msm: 6 banks); avq_T_tuned=0 marks it
AVQ_ENC_S, AVQ_FIT_S = 1.8e-5, 1.5e-4
AVQ_BUDGET_H = float(os.environ.get("AB_AVQ_BUDGET_H", "3.0"))
STEER_T = (0.5, 1.0, 2.0)                         # AB02 / AB04 / AB13 shift strengths
SYN_N, SYN_QC, SYN_QV, SYN_QT = 100_000, 20_000, 1_000, 2_000
KEYS = ("tr_sym", "kl_gauss", "subspace_gap", "mq_energy", "logratio_sd", "offdiag_frac", "mat_dist", "lg_joint_vs_pca_B2",
        "lg_joint_vs_rand_B2")


# ================================================================== small utilities
def f32(A):
    return np.ascontiguousarray(A, F32)


def nbytes_of(B, d):
    return max(1, int(np.floor(B * d / 8 + 1e-9)))


def fin(**kw):
    """Assert every numeric value is finite (no silent NaN in reported metrics); returns kw."""
    for k, v in kw.items():
        if isinstance(v, (float, int, np.floating, np.integer)) and not isinstance(v, bool):
            assert np.isfinite(v), (k, v)
    return kw


def rho(x, y):
    """Spearman correlation, None when undefined (fewer than 3 points or a constant side)."""
    x, y = np.asarray(x, F64), np.asarray(y, F64)
    if len(x) < 3 or np.ptp(x) <= 0 or np.ptp(y) <= 0: return None
    r = spearmanr(x, y)[0]; return float(r) if np.isfinite(r) else None


def first_max(res, key):
    """res: list of tuples whose [1] is a metrics dict; first strict maximum (ties -> earlier = default)."""
    best = res[0]
    for r in res[1:]:
        if r[1][key] > best[1][key] + 1e-12: best = r
    return best


def ev2(S, e, Yh):
    """Exact top-100 of the decoded codes -> (metrics, per-test-query r10, per-val-query r10)."""
    Qm, Y, off = S.scores_fn(e, Yh); I, _ = topk(Qm, Y, 100, off)
    return S.evaluate(I), recall_rows(I[S.nv:], S.gt, 10) / 10.0, recall_rows(I[:S.nv], S.gv, 10) / 10.0


def qctx(C, Qc, Qv, Qt):
    """Context over the SAME items with new query sets: Sq re-estimated from Qc, exact ground truth of Qv / Qt recomputed.
    Rows / arrays / tag are shared with C (rows land in the direction's file); caches of C are not inherited."""
    from .directions import Ctx
    S = Ctx.__new__(Ctx); S.__dict__.update(C.__dict__); S.__dict__.pop("_x_cache", None)
    S.Qc, S.Qv, S.Qt = f32(Qc), f32(Qv), f32(Qt)
    assert len(S.Qc) >= 100 and len(S.Qv) >= 50 and len(S.Qt) >= 50, (len(S.Qc), len(S.Qv), len(S.Qt))
    S.Sq = second_moment(S.Qc)
    S.gt = topk(S.Qt, S.X, 100)[0]; S.gv = topk(S.Qv, S.X, 100)[0]
    S.Qall = np.ascontiguousarray(np.concatenate([S.Qv, S.Qt])); S.nv = len(S.Qv); S.nana = min(C.nana, len(S.Qt)); S._ex = None
    return S


def xctx(C, X, Qc, Qv, Qt):
    """Context over new items (and queries): dirs_g.subctx (moments + exact ground truth recomputed)."""
    S = subctx(C, f32(X), f32(Qc), f32(Qv), f32(Qt)); S.__dict__.pop("_x_cache", None); return S


# ================================================================== shift metrics (pre-encoding)
def _eig_desc(S):
    w, V = np.linalg.eigh((S + S.T) / 2); o = np.argsort(w)[::-1]; return w[o], V[:, o]


def _floored(w, rel=1e-6):
    return np.maximum(w, rel * max(float(w.max()), 1e-300))


def _pred(w, B, d, deltas):
    w = np.maximum(np.asarray(w, F64), 0.0); b = allocate_bits(w, int(round(B * d)), deltas, 8)
    return float(np.sum(w * np.asarray(deltas)[b]))


def shift_metrics(Sx, mu, Sq, mq, deltas):
    """Query-item shift measured before encoding. Sx: centred item covariance, mu: item mean, Sq: uncentred query second
    moment, mq: query mean. Second moments are rescaled to trace d (shape only). Returns:
      tr_ratio      tr(Aq Ax^-1)/d  (Aq, Ax: trace-normalised uncentred second moments of queries / items; 1 = equal)
      tr_sym        (tr(Aq Ax^-1) + tr(Ax Aq^-1)) / (2d) - 1  (>= 0, 0 iff Aq = Ax)
      kl_gauss      KL(N_q || N_x)/d of scale-normalised Gaussians (means + centred covariances)
      subspace_gap  1 - mean cos^2 of the principal angles between the top-r eigenspaces (r: 90% item energy)
      mq_energy     |m_q|^2 / tr(Sq);  mx_energy |mu|^2 / tr(Sx + mu mu^T);  cos_means cos(m_q, mu)
      logratio_sd   sd over i of log(a_i / lambda_i), a_i = u_i^T Aq u_i, (lambda_i, u_i) eigenpairs of Ax ('spectral CV')
      offdiag_frac  share of ||Aq||_F^2 off the diagonal in the item eigenbasis
      mat_dist      1 - <Aq, Ax>_F / (||Aq|| ||Ax||)
      joint spectrum mu_j = eig(Sq^1/2 Sx Sq^1/2): am_gm_joint, eff_rank_frac_joint
      lg_joint_vs_pca_B{1,2} / lg_joint_vs_rand_B{1,2}: log ratio of the predicted (Gaussian, water-filled) score MSE of the
                    PCA-qaware / random-rotation code over the joint code (predicted benefit of knowing queries)."""
    d = len(mu); mu = np.asarray(mu, F64); mq = np.asarray(mq, F64)
    Sxu = Sx + np.outer(mu, mu); Ax = Sxu * d / max(np.trace(Sxu), 1e-300); Aq = Sq * d / max(np.trace(Sq), 1e-300)
    wx, Vx = _eig_desc(Ax); wq, Vq = _eig_desc(Aq); wxf, wqf = _floored(wx), _floored(wq)
    t1 = float(((Vx.T @ Aq @ Vx).diagonal() / wxf).sum()) / d
    t2 = float(((Vq.T @ Ax @ Vq).diagonal() / wqf).sum()) / d
    sq2, sx2 = max(np.trace(Sq) / d, 1e-300), max(np.trace(Sxu) / d, 1e-300)
    Cq = (Sq - np.outer(mq, mq)) / sq2; Cx = Sx / sx2; dm = mu / np.sqrt(sx2) - mq / np.sqrt(sq2)
    wcx, Vcx = _eig_desc(Cx); wcq, _ = _eig_desc(Cq); wcxf, wcqf = _floored(wcx), _floored(wcq)
    Cxi = (Vcx / wcxf) @ Vcx.T
    kl = 0.5 * (float(np.trace(Cxi @ Cq)) + float(dm @ Cxi @ dm) - d + float(np.log(wcxf).sum() - np.log(wcqf).sum())) / d
    cum = np.cumsum(np.maximum(wx, 0)) / max(np.maximum(wx, 0).sum(), 1e-300)
    r = int(min(max(1, np.searchsorted(cum, 0.9) + 1), max(1, d - 1)))
    cos2, ang = subspace(Vx[:, :r], Vq[:, :r])
    a = (Vx.T @ Aq @ Vx).diagonal(); lr = np.log(_floored(np.maximum(a, 0)) / wxf)
    offd = 1.0 - float((a ** 2).sum()) / max(float((Aq ** 2).sum()), 1e-300)
    mcos = float((Aq * Ax).sum()) / max(np.linalg.norm(Aq) * np.linalg.norm(Ax), 1e-300)
    H = psd_sqrt(Sq); mj = np.maximum(np.linalg.eigvalsh((H @ Sx @ H + (H @ Sx @ H).T) / 2), 0)[::-1]
    sp = spectrum_stats(np.maximum(mj, 1e-12 * max(mj.max(), 1e-300)))
    ws, Us = _eig_desc(Sx); ap = (Us.T @ Sq @ Us).diagonal()
    out = dict(tr_ratio=t1, tr_sym=0.5 * (t1 + t2) - 1.0, kl_gauss=kl, subspace_r=r, subspace_gap=1.0 - cos2, subspace_maxangle=ang,
               mq_energy=float(mq @ mq) / max(float(np.trace(Sq)), 1e-300), mx_energy=float(mu @ mu) / max(float(np.trace(Sxu)), 1e-300),
               cos_means=float(mq @ mu) / max(float(np.linalg.norm(mq) * np.linalg.norm(mu)), 1e-300),
               logratio_sd=float(np.std(lr)), offdiag_frac=offd, mat_dist=float(1.0 - mcos),
               am_gm_joint=sp["am_gm"], eff_rank_frac_joint=sp["eff_rank_frac"])
    for B in BS:
        pj = _pred(mj, B, d, deltas); pp = _pred(np.maximum(ap, 0) * np.maximum(ws, 0), B, d, deltas)
        pr = float(deltas[int(B)]) * float(np.trace(Sq)) * float(np.trace(Sx)) / d
        fl = 1e-12 * max(pr, 1e-300)
        out[f"lg_joint_vs_pca_B{int(B)}"] = float(np.log(max(pp, fl) / max(pj, fl)))
        out[f"lg_joint_vs_rand_B{int(B)}"] = float(np.log(max(pr, fl) / max(pj, fl)))
    return fin(**out)


def ctx_metrics(S):
    return shift_metrics(S.Sx, S.mu, S.Sq, S.Qc.mean(0).astype(F64), S.deltas)


def mpre(m):
    return {f"m_{k}": v for k, v in m.items()}


# ================================================================== AVQ-PQ bank (query independent) and duels
class Budget:
    """Splits the direction's AVQ budget over its banks; picks the first LADDER rung that fits the per-bank share."""

    def __init__(self, C, nbanks, hours=None):
        self.C, self.left, self.s = C, int(nbanks), 3600.0 * (AVQ_BUDGET_H if hours is None else hours)

    def plan(self, n, nsub, what):
        cap = max(self.s, 0.0) / max(self.left, 1)
        for Ts, nt in LADDER:
            nt = int(min(nt, n)); est = len(Ts) * nsub * (AVQ_ENC_S * n + AVQ_FIT_S * nt)
            if est <= cap: break
        reduced = not (Ts == LADDER[0][0] and nt == min(LADDER[0][1], n))
        self.C.row(summary="budget", what=what, nsub=int(nsub), nitems=int(n), avq_T_grid=str(Ts), ntrain=nt, est_avq_s=round(est, 1),
                   cap_s=round(cap, 1), reduced=int(reduced), over_cap=int(est > cap))
        self.s -= est; self.left -= 1
        return Ts, nt


class AvqBank:
    """AVQ-PQ codes (256 centroids per sub-space, nbytes sub-spaces, ScaNN eta = eta_of(T, d)) of the items of C in basis
    bs (default raw uncentred, zero-padded), one code per threshold T. Codes are stored as uint8 (n, nsub)."""

    def __init__(self, C, nbytes, budget, bs=None, label="avq_pq"):
        nb = int(nbytes); dp = -(-C.d // nb) * nb; self.X, self.nsub, self.dp, self.label = C.X, nb, dp, label
        self.bs = bs if bs is not None else Basis(np.eye(dp), None, C.d, 0, "raw")
        assert self.bs.dp == dp, (self.bs.dp, dp)
        Ts, nt = budget.plan(C.n, nb, label); self.ntrain = nt
        Y = ytrans(self.bs, C.X); R = rsample(C, nt, seed=C.seed * 100 + 3)
        self.q, self.codes, self.secs = {}, {}, {}
        for T in Ts:
            t = time.time(); a = AVQPQ(nb, 8, eta=eta_of(T, C.d), iters=6, seed=C.seed).fit(Y[R])
            A = np.empty((C.n, nb), np.uint8)
            for s, e in chunks(C.n, 200_000): A[s:e] = a.encode(Y[s:e])
            self.q[T], self.codes[T], self.secs[T] = a, A, time.time() - t
            log(f"AB avq bank {label} nsub={nb} T={T} {self.secs[T]:.0f}s")
        del Y
        self.bits = 8.0 * nb

    def eval(self, S, B, rows=True, **kw):
        """Evaluate every T on context S (same items), choose T on S's Q_val. Returns (metrics, r10 per test query,
        bits_total, r10 per val query)."""
        assert S.X is self.X, "AvqBank: context has different items"
        Yh = np.empty((S.n, self.dp), F32); res = []
        for T, a in self.q.items():
            for s, e in chunks(S.n): Yh[s:e] = a.decode(self.codes[T][s:e].astype(np.int64))
            m, rt, rv = ev2(S, self.bs, Yh); res.append((T, m, rt, rv))
            if rows: S.row(B=B, arm=f"{self.label}_T", avq_T=T, bits_total=self.bits, pq_nsub=self.nsub, ntrain=self.ntrain,
                           secs=round(self.secs[T], 1), **kw, **m)
        del Yh
        b = first_max(res, "r10_val")
        if rows: S.row(B=B, arm=self.label, avq_T_val=b[0], avq_T_tuned=int(len(res) > 1), bits_total=self.bits, pq_nsub=self.nsub,
                       pq_dim_padded=self.dp, codebook_floats=256 * self.dp, ntrain=self.ntrain, **kw, **b[1])
        return (b[1], b[2], self.bits, b[3])


def contrast(S, B, nm, a, b, seed):
    """dirs_w.contrast_rows (asserts equal bits_total, writes the CI row) + the same numbers returned."""
    contrast_rows(S, B, [(nm, a[:3], b[:3])], np.random.default_rng(seed))
    md, lo, hi = paired_ci(a[1], b[1], np.random.default_rng(seed))
    return dict(delta=md, ci_lo=lo, ci_hi=hi, delta_val=float(a[0]["r10_val"] - b[0]["r10_val"]), r10_a=a[0]["r10"], r10_b=b[0]["r10"],
                r10_val_a=a[0]["r10_val"], r10_val_b=b[0]["r10_val"], bits_total=float(a[2]))


def run_jplus(S, B, cal, keep=False, **kw):
    """joint+ at T = 8 floor(B d / 8) bits; rows for joint+ and joint (kappa on Q_val). Returns (final, joint_kval, J)."""
    T = 8 * nbytes_of(B, S.d); J = joint_plus(S, T, cal, log=False)
    if not keep:
        for k in ("Yf", "Ys", "e"): J.pop(k, None)
    S.row(B=B, arm="joint (kappa on Q_val)", kappa=J["kappa_val"], bits_total=float(T), **kw, **J["joint_kval"][0])
    S.row(B=B, arm="joint+", clip=f"{J['clip'][0]}={J['clip'][1]}", ridge=str(J["lam"]), factor=str(J["fk"]), code_bits=J["code_bits"],
          bits_total=J["bits_total"], **kw, **J["final"][0])
    return J["final"], J["joint_kval"], J


def duel(S, B, bank, cal, seed, label="", **kw):
    """joint+ vs AVQ-PQ at equal bytes on context S. Returns the contrast dict (delta = r10 joint+ - r10 avq on Q_test)."""
    assert bank.bits == 8 * nbytes_of(B, S.d), (bank.bits, B, S.d)
    t = time.time(); fin_, kv, _ = run_jplus(S, B, cal, **kw); A = bank.eval(S, B, **kw)
    out = contrast(S, B, f"joint+ - {bank.label}{label}", fin_, A, seed)
    out["delta_kval"] = contrast(S, B, f"joint(kappa_val) - {bank.label}{label}", kv, A, seed + 1)["delta"]
    out["secs"] = round(time.time() - t, 1)
    return out


def banks(C, budget, Bs=BS, bs_fn=None, label="avq_pq"):
    return {B: AvqBank(C, nbytes_of(B, C.d), budget, None if bs_fn is None else bs_fn(B), label) for B in Bs}


def point_row(S, B, res, m, **kw):
    S.row(summary="point", B=B, bits_total=res["bits_total"], r10=res["r10_a"], r10_val=res["r10_val_a"], arm="joint+ vs avq_pq",
          **{k: v for k, v in res.items() if k not in ("bits_total",)}, **kw, **mpre(m))


def trend_rows(C, pts, xkey, by=("B",), **kw):
    """Spearman of delta against xkey and against every shift metric, per group of `by` keys."""
    groups = {}
    for p in pts: groups.setdefault(tuple(p[k] for k in by), []).append(p)
    for g, ps in groups.items():
        dl = [p["delta"] for p in ps]
        r = dict(summary="trend", x=xkey, npoints=len(ps), rho_x=rho([p[xkey] for p in ps], dl),
                 delta_min=float(min(dl)), delta_max=float(max(dl)), sign_changes=int(np.sum(np.diff(np.sign(dl)) != 0)))
        for k in KEYS: r[f"rho_{k}"] = rho([p["m"][k] for p in ps], dl)
        r["evaluable"] = int(r["rho_x"] is not None)
        C.row(**dict(zip(by, g)), **r, **kw)


# ================================================================== query transforms
def sx_low(C, r=None):
    """Orthonormal basis (d x r) of the smallest-variance item directions (bottom eigenvectors of Sx), r = max(2, d // 8)."""
    r = r or max(2, C.d // 8); w, U = np.linalg.eigh((C.Sx + C.Sx.T) / 2); return U[:, :r]


def shift_fn(C, kind, t):
    """Query transform: 'spread' q + t |q| g (g random unit vector in the low-variance item span, per query); 'mean'
    q + t E|q| v (v the smallest-variance item direction, the same for every query)."""
    if kind == "none" or t == 0: return lambda Q, s: f32(Q)
    if kind == "spread":
        U = sx_low(C); return lambda Q, s: steer(Q, U, t, C.seed * 1000 + 17 * s + 1)
    if kind == "mean":
        v = sx_low(C, 1)[:, 0]; v = v * (1.0 if v.sum() >= 0 else -1.0); sc = float(np.linalg.norm(C.Qc[:20000], axis=1).mean())
        return lambda Q, s: f32(np.asarray(Q, F32) + F32(t * sc) * v.astype(F32))
    raise ValueError(kind)


def apply(C, f, ncal=None):
    Qc = C.Qc if ncal is None else C.Qc[:ncal]
    return qctx(C, f(Qc, 1), f(C.Qv, 2), f(C.Qt, 3))


def nn_item(C, Q, chunk=20_000):
    """Exact top-1 item (inner product) of each query."""
    out = np.empty(len(Q), np.int64)
    for s in range(0, len(Q), chunk): out[s:s + chunk] = topk(f32(Q[s:s + chunk]), C.X, 1)[0][:, 0]
    return out


def mix_to_items(C, Q, idx, lam):
    """(1 - lam) q + lam x_nn |q| / |x_nn|: lam = 1 turns each query into its nearest item (rescaled to |q|)."""
    Q = np.asarray(Q, F32); Xn = C.X[idx]
    s = np.linalg.norm(Q, axis=1, keepdims=True) / np.maximum(np.linalg.norm(Xn, axis=1, keepdims=True), 1e-30)
    return f32((1 - lam) * Q + lam * Xn * s)


# ================================================================== scalar codes in a given basis (kappa on Q_val)
class PadEnc:
    """qvs Encoder on zero-padded vectors (dp >= d), duck-typed for scores_fn / qz (muf has the original d)."""

    def __init__(self, enc, d):
        self.e, self.d, self.bits, self.scale = enc, d, enc.bits, enc.scale; self.muf = enc.muf[:d]

    def _pad(self, Z):
        return padc(Z, len(self.bits))

    def transform(self, Z): return self.e.transform(self._pad(Z))

    def qmap(self, Q): return self.e.qmap(self._pad(Q))


def sq_in_basis(C, A, T, rng):
    """Water-filled scalar code (Gaussian clip table, random rotation inside equal-bit blocks, as joint_qaware) in the
    orthonormal / invertible basis A (dp x dp rows = axes, acting on zero-padded centred items); a_i s_i weights."""
    dp = A.shape[0]; Sxp = np.zeros((dp, dp)); Sxp[:C.d, :C.d] = C.Sx; Sqp = np.zeros((dp, dp)); Sqp[:C.d, :C.d] = C.Sq
    Ai = np.linalg.inv(A); s = (A @ Sxp @ A.T).diagonal(); a = (Ai.T @ Sqp @ Ai).diagonal()
    bits = allocate_bits(np.maximum(a * s, 0), int(T), C.deltas, 8)
    e = Encoder(A, bits, np.r_[C.mu, np.zeros(dp - C.d)], A @ Sxp @ A.T, C.alphas, block_rotate=True, rng=rng)
    return PadEnc(e, C.d)


def kval(C, e, Yf=None):
    """kappa over KAPS on Q_val for a scalar encoder e. Returns ((metrics, rt, bits_total, rv), kappa)."""
    Yf = yfull(e, C.X) if Yf is None else Yf; base = np.asarray(e.scale, F64); res = []
    for kap in KAPS:
        m, rt, rv = ev2(C, e, qz(Yf, e.bits, base * kap)); res.append((kap, m, rt, rv))
    b = first_max(res, "r10_val"); return (b[1], b[2], float(np.sum(e.bits)), b[3]), b[0]


def aniso_arm(C, B, e, Yf, kap, label="joint_aniso_levels (V11)"):
    """Round-3 V11 arm: per-coordinate score-aware (ScaNN-loss) levels on the joint code e (bits unchanged, initial levels =
    uniform levels at the Q_val kappa), trained on a random item sample, T over TS_FULL chosen on Q_val. Levels are a
    global codebook (not per item): bits_total = sum(e.bits)."""
    R = rsample(C, NTR, seed=C.seed * 100 + 11); res = []; T_ = float(np.sum(e.bits))
    for T in TS_FULL:
        t = time.time(); q = AnisoSQ(e.bits, np.asarray(e.scale, F64) * kap, float(eta_of(T, C.d))).fit(Yf[R])
        Yh = np.empty_like(Yf)
        for s, t1 in chunks(C.n, 262144): Yh[s:t1] = q.decode(q.encode(Yf[s:t1]))
        m, rt, rv = ev2(C, e, Yh); del Yh; res.append((T, m, rt, rv))
        C.row(B=B, arm=label + "_T", avq_T=T, kappa_init=kap, bits_total=T_, level_floats=q.nlevels(), secs=round(time.time() - t, 1), **m)
    b = first_max(res, "r10_val"); C.row(B=B, arm=label, avq_T_val=b[0], kappa_init=kap, bits_total=T_, **b[1])
    return (b[1], b[2], T_, b[3])


# ================================================================== synthetic problems (own data)
def _cov_sqrt(S):
    w, V = np.linalg.eigh((S + S.T) / 2); return (V * np.sqrt(np.maximum(w, 0))).T     # z @ L has covariance S


class Synth:
    """Items fixed per (kind, d, nu); queries at shift level t. kind 'gauss' / 't': items ~ m_x + Sigma_x^1/2 z (z Gaussian
    or variance-normalised multivariate Student-t with nu dof), queries ~ m(t) + Sigma(t)^1/2 z with
    Sigma(t) = (1-t) Sigma_x + t Sigma_o, m(t) = (1-t) m_x + t m_o (t = 0: queries ~ items). Sigma_x: spectrum i^-1, Sigma_o:
    i^-1.5 in an independent random basis (both trace d). kind 'mix': 16 Gaussian clusters; queries drawn from the first
    max(1, round(f K)) clusters, f = 1, 1/2, 1/4, 1/8, 1/16 (level t = 0..1 indexes f)."""
    LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)
    FRACS = (1.0, 0.5, 0.25, 0.125, 1 / 16)

    def __init__(self, C, kind, d, nu=0, n=None):
        self.kind, self.d, self.nu, self.seed = kind, int(d), int(nu), int(C.seed)
        self.n = int(min(C.n, SYN_N) if n is None else n)
        rng = np.random.default_rng([self.seed, 1400, self.d, self.nu, len(kind)])
        Ux, Uo = random_orthogonal(d, rng), random_orthogonal(d, rng)
        lx = np.arange(1, d + 1.0) ** -1.0; lx *= d / lx.sum(); lo = np.arange(1, d + 1.0) ** -1.5; lo *= d / lo.sum()
        self.Sx = (Ux.T * lx) @ Ux; self.So = (Uo.T * lo) @ Uo
        self.mx = 0.3 * rng.standard_normal(d); self.mo = 0.5 * rng.standard_normal(d)
        self.Lx = _cov_sqrt(self.Sx)
        if kind == "mix":
            self.K = 16; self.cent = 1.5 * rng.standard_normal((self.K, d)) @ self.Lx
            a = rng.integers(0, self.K, self.n)
            self.X = f32(self.cent[a] + 0.5 * self._z(rng, self.n) @ self.Lx + self.mx)
        else:
            self.X = f32(self._z(rng, self.n) @ self.Lx + self.mx)

    def _z(self, rng, m):
        z = rng.standard_normal((m, self.d))
        if self.kind == "t":
            g = np.sqrt((self.nu - 2) / rng.chisquare(self.nu, (m, 1))); z = z * g
        return z

    def queries(self, li, m, split):
        rng = np.random.default_rng([self.seed, 1401, self.d, self.nu, li, split])
        if self.kind == "mix":
            k = max(1, int(round(self.FRACS[li] * self.K))); a = rng.integers(0, k, m)
            return f32(self.cent[a] + 0.5 * self._z(rng, m) @ self.Lx + self.mx)
        t = self.LEVELS[li]; L = _cov_sqrt((1 - t) * self.Sx + t * self.So)
        return f32(self._z(rng, m) @ L + (1 - t) * self.mx + t * self.mo)

    def level(self, li):
        return self.FRACS[li] if self.kind == "mix" else self.LEVELS[li]

    def ctx(self, C, li, base=None):
        Q = [self.queries(li, m, s) for s, m in ((1, SYN_QC), (2, SYN_QV), (3, SYN_QT))]
        return xctx(C, self.X, *Q) if base is None else qctx(base, *Q)


def phase_map(C, specs, Bs=BS, nlev=5, label="AB14"):
    """specs: list of (kind, d, nu). For each: fixed items, nlev query shift levels, joint+ vs AVQ at every B."""
    bud = Budget(C, len(specs) * len(Bs)); pts = []
    for kind, d, nu in specs:
        sy = Synth(C, kind, d, nu); S0 = sy.ctx(C, 0); bk = banks(S0, bud, Bs, label="avq_pq")
        for li in range(nlev):
            S = S0 if li == 0 else sy.ctx(C, li, S0); m = ctx_metrics(S); cal = calib_top(S)
            for B in Bs:
                kw = dict(problem=f"synth_{kind}", d_syn=d, nu=nu, level=sy.level(li), level_idx=li)
                r = duel(S, B, bk[B], cal, C.seed * 100 + li, label=f" | {kind} d={d} nu={nu} lvl={li}", **kw)
                point_row(S, B, r, m, **kw); pts.append(dict(B=B, problem=f"{kind}_d{d}_nu{nu}", li=li, m=m, **r))
            if S is not S0: del S
        del bk, S0, sy
    trend_rows(C, pts, "li", by=("problem", "B"), dirn=label)
    return pts


# ================================================================== directions
@D("AB01", "shift metrics (tr(Sq Sx^-1)/d, Gaussian KL, principal-subspace gap, m_q energy, spectral CV, predicted joint gain) with noise floors")
def ab01(C):
    C.row(view="cal_log_vs_items", **ctx_metrics(C))
    St = second_moment(C.Qt)
    C.row(view="test_queries_vs_items", uses_test_queries=1, note="moments of Q_test: reporting only, never used to choose",
          **shift_metrics(C.Sx, C.mu, St, C.Qt.mean(0).astype(F64), C.deltas))
    h = len(C.Qc) // 2; A, Bq = C.Qc[:h], C.Qc[h:]
    C.row(view="floor_log_half_vs_log_half", **shift_metrics(second_moment(A, A.mean(0).astype(F64)), A.mean(0).astype(F64),
                                                             second_moment(Bq), Bq.mean(0).astype(F64), C.deltas))
    Xa = items_as_queries(C, min(90_000, C.n), C.seed * 10 + 1)
    C.row(view="floor_items_as_queries_vs_items", **shift_metrics(C.Sx, C.mu, second_moment(Xa), Xa.mean(0).astype(F64), C.deltas))
    for m in (1000, 10000):
        if m < len(C.Qc):
            Qs = C.Qc[np.random.default_rng(C.seed + m).permutation(len(C.Qc))[:m]]
            C.row(view=f"cal_log_{m}_vs_items", log_size=m, **shift_metrics(C.Sx, C.mu, second_moment(Qs), Qs.mean(0).astype(F64), C.deltas))
    nr = np.linalg.norm(C.X[rsample(C, 100_000, seed=C.seed + 5)], axis=1); nq = np.linalg.norm(C.Qc, axis=1)
    C.row(view="norms", item_norm_cv=float(nr.std() / max(nr.mean(), 1e-30)), query_norm_cv=float(nq.std() / max(nq.mean(), 1e-30)))


@D("AB02", "controlled shift on real data: q' = q + t*v (low-variance item directions; spread / mean), t in {0,0.5,1,2}: joint+ - AVQ vs t")
def ab02(C):
    bud = Budget(C, len(BS)); bk = banks(C, bud); pts = []
    levels = [("none", 0.0, BS)] + [("spread", t, BS) for t in STEER_T] + [("mean", t, (2.0,)) for t in STEER_T]
    for kind, t, Bs in levels:
        S = C if kind == "none" else apply(C, shift_fn(C, kind, t)); m = ctx_metrics(S); cal = calib_top(S)
        for B in Bs:
            kw = dict(shift=kind, t=t); r = duel(S, B, bk[B], cal, C.seed * 100 + len(pts), label=f" | {kind} t={t}", **kw)
            point_row(S, B, r, m, **kw); pts.append(dict(B=B, kind=kind, t=t, m=m, **r))
        if S is not C: del S
    for kind in ("spread", "mean"):
        trend_rows(C, [p for p in pts if p["kind"] in ("none", kind)], "t", shift=kind)


@D("AB03", "reverse shift: mix each query with its nearest item, lambda in {0,.25,.5,.75,1}; does joint+ - AVQ shrink to 0?")
def ab03(C):
    nc = min(20_000, len(C.Qc)); C.row(summary="budget", what="AB03 log = Q_cal[:%d] for every lambda (nearest-item search cost)" % nc, ncal=nc)
    bud = Budget(C, len(BS)); bk = banks(C, bud); pts = []
    ic, iv, it = nn_item(C, C.Qc[:nc]), nn_item(C, C.Qv), nn_item(C, C.Qt)
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        S = qctx(C, mix_to_items(C, C.Qc[:nc], ic, lam), mix_to_items(C, C.Qv, iv, lam), mix_to_items(C, C.Qt, it, lam))
        m = ctx_metrics(S); cal = calib_top(S)
        for B in BS:
            r = duel(S, B, bk[B], cal, C.seed * 100 + len(pts), label=f" | mix lam={lam}", lam=lam)
            point_row(S, B, r, m, lam=lam); pts.append(dict(B=B, lam=lam, m=m, **r))
        del S
    trend_rows(C, pts, "lam")


@D("AB04", "spectrum of Sq in the Sx basis: spectral-skew indices vs measured joint-basis benefit over PCA (equal bits, kappa on Q_val)")
def ab04(C):
    pts = []
    levels = [("none", 0.0)] + [("spread", t) for t in STEER_T] + [("mean", t) for t in (1.0, 2.0)]
    for kind, t in levels:
        S = C if kind == "none" else apply(C, shift_fn(C, kind, t)); m = ctx_metrics(S)
        for B in BS:
            res = {}
            for meth in ("joint_qaware", "pca_qaware"):
                e = S.enc(meth, B); res[meth], kap = kval(S, e)
                S.row(B=B, arm=meth, kappa_val=kap, shift=kind, t=t, bits_total=res[meth][2], **res[meth][0])
            r = contrast(S, B, f"joint - pca_qaware (kappa_val) | {kind} t={t}", res["joint_qaware"], res["pca_qaware"], C.seed * 100 + len(pts))
            S.row(summary="point", B=B, shift=kind, t=t, arm="joint - pca_qaware", r10=r["r10_a"], r10_val=r["r10_val_a"],
                  **{k: v for k, v in r.items()}, **mpre(m))
            pts.append(dict(B=B, t=len(pts), m=m, **r))
        if S is not C: del S
    for B in BS:
        ps = [p for p in pts if p["B"] == B]; dl = [p["delta"] for p in ps]
        C.row(summary="trend", B=B, y="joint - pca benefit", npoints=len(ps),
              **{f"rho_{k}": rho([p["m"][k] for p in ps], dl) for k in KEYS + (f"lg_joint_vs_pca_B{int(B)}",)})


@D("AB05", "AVQ-PQ in joint coordinates (joint basis then AVQ) vs raw / centred AVQ and joint+, equal bytes: do they add up?")
def ab05(C):
    bud = Budget(C, 3 * len(BS)); cal = calib_top(C); W, _ = joint_basis(C.Sx, C.Sq)
    for B in BS:
        nb = nbytes_of(B, C.d); dp = -(-C.d // nb) * nb
        arms = {"avq_raw": AvqBank(C, nb, bud, None, "avq_raw"),
                "avq_centred": AvqBank(C, nb, bud, Basis(np.eye(dp), C.mu, C.d, C.d, "raw"), "avq_centred"),
                "avq_joint": AvqBank(C, nb, bud, Basis(lift(W, dp), C.mu, C.d, dp * dp + C.d, "joint"), "avq_joint")}
        R = {k: a.eval(C, B) for k, a in arms.items()}; del arms
        fin_, kv, _ = run_jplus(C, B, cal); s0 = C.seed * 100 + int(B * 10)
        e = C.enc("joint_qaware", 8 * nb / C.d); Yf = yfull(e, C.X); _, kap = kval(C, e, Yf); an = aniso_arm(C, B, e, Yf, kap); del Yf
        contrast(C, B, "joint_aniso_levels - avq_raw", an, R["avq_raw"], s0 + 4)
        contrast(C, B, "joint_aniso_levels - avq_joint", an, R["avq_joint"], s0 + 5)
        contrast(C, B, "avq_centred - avq_raw (centring)", R["avq_centred"], R["avq_raw"], s0)
        contrast(C, B, "avq_joint - avq_centred (joint basis)", R["avq_joint"], R["avq_centred"], s0 + 1)
        contrast(C, B, "joint+ - avq_joint", fin_, R["avq_joint"], s0 + 2)
        contrast(C, B, "joint+ - avq_raw", fin_, R["avq_raw"], s0 + 3)


@D("AB06", "scalar code in OPQ coordinates (OPQ rotation + query water-filling) vs OPQ-PQ, PCA-SQ and joint-SQ: basis vs quantiser")
def ab06(C):
    for B in BS:
        nb = nbytes_of(B, C.d); T = 8 * nb; dp = -(-C.d // nb) * nb; mu = C.mu.astype(F32)
        R = rsample(C, NTR, seed=C.seed * 100 + 5); t = time.time()
        o = OPQ(nb, 8, outer=10, inner=4, seed=C.seed).fit(padc(C.X[R] - mu, dp)); secs = time.time() - t
        Yh = np.empty((C.n, dp), F32)
        for s, e in chunks(C.n): Yh[s:e] = o.decode(o.encode_rot(padc(C.X[s:e] - mu, dp) @ o.R))
        m, rt, rv = ev2(C, LinMap(o.R[:C.d], mu), Yh); del Yh
        res = {"opq_pq": (m, rt, float(T), rv)}
        C.row(B=B, arm="opq_pq", bits_total=float(T), pq_nsub=nb, pq_dim_padded=dp, ntrain=len(R), secs=round(secs, 1), **m)
        rng = np.random.default_rng(C.seed)
        for nm, e in (("sq@opq", sq_in_basis(C, o.R.T.astype(F64), T, rng)), ("sq@pca (pca_qaware)", C.enc("pca_qaware", T / C.d)),
                      ("sq@joint (joint_qaware)", C.enc("joint_qaware", T / C.d))):
            assert int(np.sum(e.bits)) == T, (nm, int(np.sum(e.bits)), T)
            res[nm], kap = kval(C, e); C.row(B=B, arm=nm, kappa_val=kap, bits_total=res[nm][2], **res[nm][0])
        s0 = C.seed * 100 + int(B * 10)
        contrast(C, B, "sq@opq - opq_pq (quantiser, same rotation)", res["sq@opq"], res["opq_pq"], s0)
        contrast(C, B, "sq@joint - sq@opq (basis, same quantiser)", res["sq@joint (joint_qaware)"], res["sq@opq"], s0 + 1)
        contrast(C, B, "sq@opq - sq@pca (rotation vs PCA)", res["sq@opq"], res["sq@pca (pca_qaware)"], s0 + 2)
        contrast(C, B, "sq@joint - opq_pq", res["sq@joint (joint_qaware)"], res["opq_pq"], s0 + 3)


def two_problems(C, S2, tag2, label, kw2):
    """joint+ vs AVQ on the original context C and on the modified context S2 (both B); rows + per-B summary."""
    bud = Budget(C, 2 * len(BS)); out = {}
    for nm, S, kw in (("original", C, dict(variant="original")), (tag2, S2, kw2)):
        bk = banks(S, bud); cal = calib_top(S); m = ctx_metrics(S)
        for B in BS:
            r = duel(S, B, bk[B], cal, C.seed * 100 + len(out), label=f" | {nm}", **kw); point_row(S, B, r, m, **kw); out[(nm, B)] = r
        del bk
    for B in BS:
        a, b = out[("original", B)], out[(tag2, B)]
        C.row(summary=label, B=B, delta_original=a["delta"], delta_modified=b["delta"], change=b["delta"] - a["delta"],
              sign_original=int(np.sign(a["ci_lo"]) if a["ci_lo"] > 0 else (-1 if a["ci_hi"] < 0 else 0)),
              sign_modified=int(1 if b["ci_lo"] > 0 else (-1 if b["ci_hi"] < 0 else 0)), d_original=C.d, d_modified=S2.d,
              note="different query/item sets: deltas are not paired; compare the two CIs")


AB07_CELLS = 2.4e8          # n * (2d) cap of the concatenated problem (RAM of joint+ work arrays, AVQ cost)


@D("AB07", "small d: concatenate two vectors (d -> 2d, items and queries paired at random); does the PQ advantage shrink?")
def ab07(C):
    m = int(min(C.n, AB07_CELLS // (2 * C.d)))
    B0 = C
    if m < C.n:
        idx = np.sort(np.random.default_rng(C.seed + 70).choice(C.n, m, replace=False))
        C.row(summary="budget", what="AB07 item subsample (original and concatenated use the same items)", nitems_used=m, nitems_full=C.n)
        B0 = xctx(C, C.X[idx], C.Qc, C.Qv, C.Qt)
    rng = np.random.default_rng(C.seed + 71); p = rng.permutation(B0.n)
    cat = lambda Q: f32(np.hstack([Q, Q[rng.permutation(len(Q))]]))
    S2 = xctx(B0, np.hstack([B0.X, B0.X[p]]), cat(B0.Qc), cat(B0.Qv), cat(B0.Qt))
    C.row(summary="skipped", arm="random projection to higher d", skipped="a random lift makes Sx rank-deficient (joint basis "
          "undefined without adding noise, which changes the problem); the concatenation variant is used instead")
    two_problems(B0, S2, "concat_2d", "AB07 d vs 2d", dict(variant="concat_2d"))


@D("AB08", "PCA-cut t2i / msm / hpq (and dbp) to d = 96 (deep: 48) and compare joint+ vs AVQ: small d or small shift?")
def ab08(C):
    r = 96 if C.d > 96 else max(2, C.d // 2); w, U = np.linalg.eigh((C.Sx + C.Sx.T) / 2); P = f32(U[:, ::-1][:, :r])
    pr = lambda Z: f32(np.asarray(Z, F32) @ P)
    S2 = xctx(C, np.concatenate([pr(C.X[s:e]) for s, e in chunks(C.n)]), pr(C.Qc), pr(C.Qv), pr(C.Qt))
    C.row(summary="pca_cut", d_cut=r, energy_kept=float(w[::-1][:r].sum() / max(w.sum(), 1e-300)))
    two_problems(C, S2, f"pca_{r}", "AB08 d vs PCA-cut", dict(variant=f"pca_{r}"))


@D("AB09", "item norms: norm spread per dataset; joint+ vs AVQ on raw items vs L2-normalised items (MIPS -> cosine)")
def ab09(C):
    nr = np.linalg.norm(C.X, axis=1)
    C.row(summary="norms", norm_cv=float(nr.std() / max(nr.mean(), 1e-30)), norm_p99_p50=float(np.quantile(nr, .99) / max(np.median(nr), 1e-30)),
          norm_p1_p50=float(np.quantile(nr, .01) / max(np.median(nr), 1e-30)))
    Xn = np.empty_like(C.X)
    for s, e in chunks(C.n): Xn[s:e] = C.X[s:e] / np.maximum(nr[s:e, None], 1e-30)
    S2 = xctx(C, Xn, C.Qc, C.Qv, C.Qt); del Xn
    two_problems(C, S2, "normalised", "AB09 raw vs normalised items", dict(variant="normalised"))


@D("AB10", "PQ (256 centroids per sub-space) in the joint basis vs scalar joint / joint+ at the same bytes")
def ab10(C):
    cal = calib_top(C); W, _ = joint_basis(C.Sx, C.Sq)
    for B in BS:
        nb = nbytes_of(B, C.d); T = 8 * nb; dp = -(-C.d // nb) * nb; R = rsample(C, NTR, seed=C.seed * 100 + 6); res = {}
        rot = random_orthogonal(dp, np.random.default_rng(C.seed + 10))
        for nm, A in (("pq_centred", np.eye(dp)), ("pq_joint", lift(W, dp)), ("pq_joint_rot", rot @ lift(W, dp))):
            bs = Basis(A, C.mu, C.d, 0, nm); Y = ytrans(bs, C.X); t = time.time()
            q = PQ(nb, 8, seed=C.seed).fit(Y[R]); Yh = np.empty_like(Y)
            for s, e in chunks(C.n): Yh[s:e] = q.decode(q.encode(Y[s:e]))
            del Y; m, rt, rv = ev2(C, bs, Yh); del Yh; res[nm] = (m, rt, float(T), rv)
            C.row(B=B, arm=nm, bits_total=float(T), pq_nsub=nb, pq_dim_padded=dp, ntrain=len(R), secs=round(time.time() - t, 1), **m)
        pj = first_max([("pq_joint", res["pq_joint"][0]), ("pq_joint_rot", res["pq_joint_rot"][0])], "r10_val")[0]
        C.row(B=B, arm="pq@joint (val choice)", choice=pj, bits_total=float(T), **res[pj][0])
        fin_, kv, _ = run_jplus(C, B, cal); s0 = C.seed * 100 + int(B * 10)
        contrast(C, B, "pq_joint - pq_centred (basis for PQ)", res["pq_joint"], res["pq_centred"], s0)
        contrast(C, B, "pq_joint_rot - pq_joint (balancing rotation)", res["pq_joint_rot"], res["pq_joint"], s0 + 1)
        contrast(C, B, "joint(kappa_val) - pq@joint", kv, res[pj], s0 + 2)
        contrast(C, B, "joint+ - pq@joint", fin_, res[pj], s0 + 3)
        e = C.enc("joint_qaware", T / C.d); Yf = yfull(e, C.X); _, kap = kval(C, e, Yf); an = aniso_arm(C, B, e, Yf, kap); del Yf
        contrast(C, B, "joint_aniso_levels - pq@joint (score-aware scalar vs PQ, same basis)", an, res[pj], s0 + 4)


@D("AB11", "hybrid selector: choose joint+ or AVQ per dataset on Q_val; regret, wrong picks and val-bootstrap stability")
def ab11(C):
    Bs = (1.0, 1.5, 2.0); bud = Budget(C, len(Bs)); cal = calib_top(C); rng = np.random.default_rng(C.seed + 11)
    for B in Bs:
        bank = AvqBank(C, nbytes_of(B, C.d), bud); A = bank.eval(C, B); del bank
        fin_, kv, J = run_jplus(C, B, cal, keep=True)
        Yh = plus_variant(C, J["e"], J["Yf"], J["Ys"], J["clip"], J["lam"], J["fk"], cal); m, rt, rv = ev2(C, J["e"], Yh); del Yh, J
        assert abs(m["r10"] - fin_[0]["r10"]) < 1e-9 and abs(m["r10_val"] - fin_[0]["r10_val"]) < 1e-9, (m["r10"], fin_[0]["r10"])
        P = (m, rt, fin_[2], rv); arms = {"joint+": P, "avq_pq": A}
        pick = "joint+" if P[0]["r10_val"] > A[0]["r10_val"] + 1e-12 else "avq_pq"
        tests = {k: v[0]["r10"] for k, v in arms.items()}; best = max(tests.values())
        assert P[2] == A[2], (P[2], A[2])
        nb = 1000; iv = rng.integers(0, C.nv, (nb, C.nv)); vj, va = rv[iv].mean(1), A[3][iv].mean(1)
        bpick_j = vj > va + 1e-12; breg = np.where(bpick_j, best - tests["joint+"], best - tests["avq_pq"])
        C.row(summary="selector", B=B, arm=f"selector -> {pick}", bits_total=P[2], r10=tests[pick], r10_val=arms[pick][0]["r10_val"],
              r10_joint_plus=tests["joint+"], r10_avq=tests["avq_pq"], regret=float(best - tests[pick]), wrong_pick=int(tests[pick] < best - 1e-12),
              worse_than_both=int(tests[pick] < min(tests.values()) - 1e-12), val_gap=float(P[0]["r10_val"] - A[0]["r10_val"]),
              boot_frac_pick_joint_plus=float(bpick_j.mean()), boot_mean_regret=float(breg.mean()), boot_p95_regret=float(np.quantile(breg, .95)))
        contrast(C, B, "selector - avq_pq", arms[pick], A, C.seed * 100 + int(B * 10))
        contrast(C, B, "selector - joint+", arms[pick], P, C.seed * 100 + int(B * 10) + 1)


@D("AB12", "hybrid by coordinate block: the leading joint coordinates (largest mu_i = a_i s_i) by PQ, the rest by scalar water-filling")
def ab12(C):
    for B in BS:
        T = 8 * nbytes_of(B, C.d); e = C.enc("joint_qaware", T / C.d); assert int(np.sum(e.bits)) == T
        Yf = yfull(e, C.X); jk, kap = kval(C, e, Yf); C.row(B=B, arm="joint (kappa on Q_val)", kappa_val=kap, bits_total=jk[2], **jk[0])
        an = aniso_arm(C, B, e, Yf, kap); contrast(C, B, "joint_aniso_levels - joint(kappa_val)", an, jk, C.seed * 100 + int(B * 10) + 5)
        s = np.maximum((e.T @ C.Sx @ e.T.T).diagonal(), 1e-30); a = np.maximum(qweights(e, C.Sq), 0); w = a * s
        R = rsample(C, NTR, seed=C.seed * 100 + 12); res = []
        for hf in (0.125, 0.25, 0.5, 1.0):
            h = max(1, int(round(hf * C.d))); nsub = int(min(h, max(1, round(float(np.sum(e.bits[:h])) / 8))))
            tb = T - 8 * nsub
            if tb < 0 or tb > 8 * (C.d - h) or (h == C.d and tb != 0):
                nsub = int(min(h, T // 8)) if h == C.d else nsub; tb = T - 8 * nsub
            if tb < 0 or tb > 8 * (C.d - h):
                C.row(B=B, arm=f"hybrid head={hf}", skipped=f"no feasible split (head {h} coords, {nsub} bytes)"); continue
            hp = -(-h // nsub) * nsub; q = PQ(nsub, 8, seed=C.seed).fit(padc(Yf[R, :h], hp))
            Yh = np.zeros_like(Yf)
            for s0, s1 in chunks(C.n): Yh[s0:s1, :h] = q.decode(q.encode(padc(Yf[s0:s1, :h], hp)))[:, :h]
            if h < C.d:
                bt = allocate_bits(w[h:], tb, C.deltas, 8); sct = np.asarray(C.alphas)[bt] * np.sqrt(s[h:]); best = None
                Yt0 = Yh[:, h:].copy()
                for kp in KAPS:
                    Yh[:, h:] = qz(np.ascontiguousarray(Yf[:, h:]), bt, sct * kp); mm, rt, rv = ev2(C, e, Yh)
                    if best is None or mm["r10_val"] > best[1]["r10_val"] + 1e-12: best = (kp, mm, rt, rv)
                del Yt0
            else:
                bt = np.zeros(0, int); mm, rt, rv = ev2(C, e, Yh); best = (None, mm, rt, rv)
            bits = 8 * nsub + int(np.sum(bt)); assert bits == T, (bits, T)
            r = (best[1], best[2], float(bits), best[3]); res.append((hf, r[0], r))
            C.row(B=B, arm=f"hybrid head={hf}", head_coords=h, head_bytes=nsub, tail_bits=int(np.sum(bt)), kappa_tail=best[0],
                  bits_total=float(bits), **best[1])
            del Yh
        if res:
            b = first_max([(x[0], x[1]) for x in res], "r10_val"); br = [x for x in res if x[0] == b[0]][0][2]
            C.row(B=B, arm="hybrid (head on Q_val)", head_frac=b[0], bits_total=br[2], **br[0])
            contrast(C, B, "hybrid(val) - joint(kappa_val)", br, jk, C.seed * 100 + int(B * 10))
            contrast(C, B, "hybrid(val) - joint_aniso_levels", br, an, C.seed * 100 + int(B * 10) + 6)
        del Yf


def ab_points(C, B, bank, levels, nc, label):
    """Shift points on the same items (shared bank): returns [{'name', 'm', delta...}]."""
    pts = []; ic = iv = it = None
    for nm, kind, t in levels:
        if kind == "none": S = qctx(C, C.Qc[:nc], C.Qv, C.Qt)
        elif kind == "mix":
            if ic is None: ic, iv, it = nn_item(C, C.Qc[:nc]), nn_item(C, C.Qv), nn_item(C, C.Qt)
            S = qctx(C, mix_to_items(C, C.Qc[:nc], ic, t), mix_to_items(C, C.Qv, iv, t), mix_to_items(C, C.Qt, it, t))
        else: S = apply(C, shift_fn(C, kind, t), nc)
        m = ctx_metrics(S); r = duel(S, B, bank, calib_top(S), C.seed * 100 + len(pts), label=f" | {nm}", point=nm)
        point_row(S, B, r, m, point=nm, dirn=label); pts.append(dict(name=nm, m=m, **r)); del S
    return pts


def thr_rule(xs, ys):
    """Best 1-D sign rule y > 0 iff s * (x - theta) > 0 on training points: (theta, s, train accuracy)."""
    xs, ys = np.asarray(xs, F64), np.sign(np.asarray(ys, F64)); u = np.sort(np.unique(xs))
    cand = np.r_[u[0] - 1, (u[1:] + u[:-1]) / 2, u[-1] + 1] if len(u) > 1 else np.r_[u[0] - 1, u[0] + 1]
    best = (0.0, 1, -1.0)
    for th in cand:
        for s in (1, -1):
            acc = float(np.mean(np.where(s * (xs - th) > 0, 1, -1) == ys))
            if acc > best[2] + 1e-12: best = (float(th), s, acc)
    return best


@D("AB13", "predict the sign of joint+ - AVQ from AB01 shift metrics: leave-one-point-out within the job, leave-one-dataset-out with AB_PRIOR")
def ab13(C):
    nc = min(20_000, len(C.Qc)); B = 2.0
    C.row(summary="budget", what=f"AB13 B=2 only; log = Q_cal[:{nc}] at every point (nearest-item search cost)", ncal=nc)
    bank = AvqBank(C, nbytes_of(B, C.d), Budget(C, 1))
    levels = [("real", "none", 0.0)] + [(f"spread_t{t}", "spread", t) for t in STEER_T] + [(f"mix_items_{l}", "mix", l) for l in (0.5, 1.0)]
    pts = ab_points(C, B, bank, levels, nc, "AB13")
    for k in KEYS:
        ok = []
        for j in range(len(pts)):
            tr = [p for i, p in enumerate(pts) if i != j]; th, s, acc = thr_rule([p["m"][k] for p in tr], [p["delta"] for p in tr])
            ok.append(int(np.sign(s * (pts[j]["m"][k] - th)) == np.sign(pts[j]["delta"])))
        C.row(summary="lopo", B=B, metric=k, npoints=len(pts), loo_sign_acc=float(np.mean(ok)), real_point_ok=ok[0],
              all_same_sign=int(len({int(np.sign(p["delta"])) for p in pts}) == 1),   # 1: accuracy is trivial
              rho=rho([p["m"][k] for p in pts], [p["delta"] for p in pts]))
    C.row(summary="val_sign_rule", B=B, npoints=len(pts), acc=float(np.mean([np.sign(p["delta_val"]) == np.sign(p["delta"]) for p in pts])))
    prior = []
    pat = os.environ.get("AB_PRIOR", "")
    if pat:
        import glob, json
        for f in sorted(glob.glob(pat)):
            try: rows = json.load(open(f))
            except Exception: continue
            prior += [r for r in rows if r.get("summary") == "point" and r.get("point") == "real" and r.get("B") == B and r.get("data") != C.data]
    by = {}
    for r in prior: by[r["data"]] = r                                   # one point per other dataset (last file wins)
    if len(by) >= 2:
        for k in KEYS:
            xs = [r.get(f"m_{k}") for r in by.values()]
            if any(x is None for x in xs): continue
            th, s, acc = thr_rule(xs, [r["delta"] for r in by.values()])
            C.row(summary="lodo", B=B, metric=k, ndatasets_fit=len(by), train_acc=acc, theta=th, direction=s,
                  predicted_sign=int(np.sign(s * (pts[0]["m"][k] - th))), actual_sign=int(np.sign(pts[0]["delta"])), evaluable=1)
    else:
        C.row(summary="lodo", B=B, evaluable=0, ndatasets_fit=len(by), note="set AB_PRIOR to a glob of AB20 / AB13 row files of other datasets")


@D("AB14", "synthetic Gaussian phase map: d in {64,128,384} x 5 query-shift levels (items fixed), joint+ vs AVQ at equal bytes")
def ab14(C):
    phase_map(C, [("gauss", d, 0) for d in (64, 128, 384)], label="AB14")


@D("AB15", "synthetic heavy tails: as AB14 with multivariate Student-t items and queries, nu in {3,5}")
def ab15(C):
    phase_map(C, [("t", d, nu) for nu in (3, 5) for d in (64, 128, 384)], label="AB15")


@D("AB16", "synthetic clusters: mixture of 16 Gaussians, queries from a shrinking subset of clusters (1 .. 1/16), joint+ vs AVQ")
def ab16(C):
    phase_map(C, [("mix", d, 0) for d in (64, 128)], label="AB16")


@D("AB17", "is Deep really 'query ~ item'? learn queries vs items-as-queries: shift metrics and joint+ - AVQ for both logs")
def ab17(C):
    nc = len(C.Qc); Xc = items_as_queries(C, nc, C.seed * 10 + 1); Xv = items_as_queries(C, len(C.Qv), C.seed * 10 + 2)
    Xt = items_as_queries(C, len(C.Qt), C.seed * 10 + 3); m0 = C.Qc.mean(0).astype(F64)
    C.row(view="test_vs_learn", uses_test_queries=1, **shift_metrics(second_moment(C.Qc, m0), m0, second_moment(C.Qt), C.Qt.mean(0).astype(F64), C.deltas))
    bk = banks(C, Budget(C, len(BS))); pts = []
    for nm, S in (("real", C), ("items_as_queries", None), ("iaq_log_real_eval", None)):
        if nm == "items_as_queries": S = qctx(C, Xc, Xv, Xt)
        elif nm == "iaq_log_real_eval": S = qctx(C, Xc, C.Qv, C.Qt)
        m = ctx_metrics(S); cal = calib_top(S)
        for B in BS:
            r = duel(S, B, bk[B], cal, C.seed * 100 + len(pts), label=f" | {nm}", log_kind=nm)
            point_row(S, B, r, m, log_kind=nm); pts.append(dict(B=B, name=nm, **r))
        if S is not C: del S
    for B in BS:
        d = {p["name"]: p["delta"] for p in pts if p["B"] == B}
        C.row(summary="AB17", B=B, delta_real=d["real"], delta_iaq=d["items_as_queries"], delta_iaq_log_real_eval=d["iaq_log_real_eval"])


@D("AB18", "drift: log from some query clusters (random / farthest 4 of 16 held out) or the first half of the log; joint+ - AVQ on in- vs out-of-log test queries")
def ab18(C):
    bk = banks(C, Budget(C, len(BS))); h = len(C.Qc) // 2; k = 0
    for kind in ("random", "far"):
        sc, sv, st, held = drift_masks(C, kind)
        Qt = np.concatenate([C.Qt[st], C.Qt[~st]]); parts = {"in_log": np.r_[np.ones(st.sum(), bool), np.zeros((~st).sum(), bool)]}
        parts["out_of_log"] = ~parts["in_log"]
        S = qctx(C, C.Qc[sc], C.Qv[sv], Qt); cal = calib_top(S)
        k = drift_duels(C, S, bk, cal, parts, f"cluster_{kind}", k, held=str(list(map(int, held))))
        del S
    rng = np.random.default_rng(C.seed + 18); i2 = h + rng.permutation(h)[:min(2000, h)]
    Qt = np.concatenate([C.Qc[i2], C.Qt]); parts = {"later_log": np.r_[np.ones(len(i2), bool), np.zeros(len(C.Qt), bool)]}
    parts["test"] = ~parts["later_log"]
    S = qctx(C, C.Qc[:h], C.Qv, Qt); cal = calib_top(S)
    drift_duels(C, S, bk, cal, parts, "order_first_half", k)


def drift_duels(C, S, bk, cal, parts, variant, k, **kw):
    for B in BS:
        fin_, kv, _ = run_jplus(S, B, cal, variant=variant, **kw); A = bk[B].eval(S, B, variant=variant, **kw)
        for pn, msk in parts.items():
            assert msk.sum() >= 20, (variant, pn, int(msk.sum()))
            sub = lambda a: (dict(a[0], r10=float(a[1][msk].mean())), a[1][msk], a[2])
            r = contrast(S, B, f"joint+ - avq_pq | {variant} {pn}", sub(fin_), sub(A), C.seed * 100 + k); k += 1
            S.row(summary="drift", B=B, variant=variant, part=pn, nq=int(msk.sum()), arm="joint+ vs avq_pq", r10=r["r10_a"],
                  r10_val=r["r10_val_a"], **{kk: v for kk, v in r.items()}, **kw)
    return k


@D("AB19", "role of the query mean m_q: scale it (gamma in {0,.5,1,2}) and measure joint+ - AVQ; split m_q off as an exact channel")
def ab19(C):
    mq = C.Qc.mean(0).astype(F32); bk = banks(C, Budget(C, len(BS))); pts = []
    for g in (0.0, 0.5, 1.0, 2.0):
        f = (lambda Q, s, g=g: f32(np.asarray(Q, F32) + F32(g - 1.0) * mq)); S = C if g == 1.0 else apply(C, f)
        m = ctx_metrics(S); cal = calib_top(S)
        for B in BS:
            r = duel(S, B, bk[B], cal, C.seed * 100 + len(pts), label=f" | gamma={g}", gamma=g)
            point_row(S, B, r, m, gamma=g); pts.append(dict(B=B, gamma=g, m=m, **r))
        if S is not C: del S
    trend_rows(C, pts, "gamma")
    u = mq.astype(F64) / max(float(np.linalg.norm(mq)), 1e-30); P = np.eye(C.d) - np.outer(u, u)
    Sqr = P @ C.Sq @ P + 1e-3 * np.trace(C.Sq) / C.d * np.outer(u, u); Sqc = C.Sq - np.outer(mq, mq).astype(F64)
    sv = np.asarray(C.X @ u.astype(F32), F32)
    C.row(summary="mean_share", mq_energy=float(mq @ mq / np.trace(C.Sq)),
          score_var_share_mean=float(np.var(sv[rsample(C, 100_000, seed=C.seed + 19)]) * float(mq @ mq) /
                                     max(float(np.trace(C.Sq @ C.Sx)), 1e-300)))
    for B in BS:
        T = 8 * nbytes_of(B, C.d); s0 = C.seed * 100 + int(B * 10)
        ej = C.enc("joint_qaware", T / C.d); rj, kj = kval(C, ej); C.row(B=B, arm="joint (Sq, kappa_val)", kappa_val=kj, bits_total=rj[2], **rj[0])
        ec = build_joint(C, Sqc, T); rc, kc = kval(C, ec); C.row(B=B, arm="joint (centred Sq, kappa_val)", kappa_val=kc, bits_total=rc[2], **rc[0])
        contrast(C, B, "joint(centred Sq) - joint(Sq)", rc, rj, s0)
        if T - 32 < 8:
            C.row(B=B, arm="exact mean channel + joint", skipped=f"T - 32 = {T - 32} bits < 8"); continue
        er = build_joint(C, Sqr, T - 32); Yf = yfull(er, C.X); base = np.asarray(er.scale, F64); res = []
        ex = ExactMean(er, u, P)
        for kap in KAPS:
            Yh = np.concatenate([qz(Yf, er.bits, base * kap), sv[:, None]], 1); mm, rt, rv = ev2(C, ex, Yh); res.append((kap, mm, rt, rv))
        b = first_max(res, "r10_val"); rx = (b[1], b[2], float(np.sum(er.bits)) + 32.0, b[3])
        C.row(B=B, arm="exact <u,x> float + joint(residual, T-32 bits)", kappa_val=b[0], code_bits=float(np.sum(er.bits)), side_bits_item=32,
              bits_total=rx[2], **b[1])
        contrast(C, B, "exact mean channel + joint - joint(Sq) (kappa_val both)", rx, rj, s0 + 1)
        del Yf


def build_joint(C, Sq, T):
    e = build("joint_qaware", C.Sx, Sq, C.mu, T / C.d, C.alphas, C.deltas, np.random.default_rng(C.seed))
    assert int(np.sum(e.bits)) == int(T), (int(np.sum(e.bits)), T); return e


class ExactMean:
    """Score = <q P, mu> + qmap(q P) . yhat + (q . u) (u . x): the mean-direction part exact (one float per item)."""

    def __init__(self, e, u, P):
        self.e, self.u, self.P = e, u.astype(F32), P.astype(F32); self.muf = (P @ e.mu).astype(F32)

    def qmap(self, Q):
        Q = np.asarray(Q, F32); return np.concatenate([self.e.qmap(Q @ self.P), (Q @ self.u)[:, None]], 1)


@D("AB20", "summary: joint+ - AVQ against the shift metrics on this dataset (real, spread shift, items-as-queries) + a synthetic Gaussian strip")
def ab20(C):
    bud = Budget(C, len(BS) + 1); bk = banks(C, bud); pts = []
    Xc, Xv, Xt = (items_as_queries(C, m, C.seed * 10 + i) for i, m in ((1, len(C.Qc)), (2, len(C.Qv)), (3, len(C.Qt))))
    for nm, mk in (("real", lambda: C), ("spread_t1", lambda: apply(C, shift_fn(C, "spread", 1.0))), ("items_as_queries", lambda: qctx(C, Xc, Xv, Xt))):
        S = mk(); m = ctx_metrics(S); cal = calib_top(S)
        for B in BS:
            r = duel(S, B, bk[B], cal, C.seed * 100 + len(pts), label=f" | {nm}", point=nm)
            point_row(S, B, r, m, point=nm); pts.append(dict(B=B, name=nm, problem="real", tr_sym=m["tr_sym"], m=m, **r))
        if S is not C: del S
    del bk
    sy = Synth(C, "gauss", 64, 0, n=min(C.n, 50_000)); S0 = sy.ctx(C, 0); b2 = AvqBank(S0, nbytes_of(2.0, 64), bud)
    for li in (0, 2, 4):
        S = S0 if li == 0 else sy.ctx(C, li, S0); m = ctx_metrics(S)
        r = duel(S, 2.0, b2, calib_top(S), C.seed * 100 + 50 + li, label=f" | synth gauss d=64 lvl={li}", point=f"synth_l{li}", problem="synth_gauss")
        point_row(S, 2.0, r, m, point=f"synth_l{li}", problem="synth_gauss", level=sy.level(li))
        pts.append(dict(B=2.0, name=f"synth_l{li}", problem="synth", tr_sym=m["tr_sym"], m=m, **r))
    for p in pts:
        C.row(summary="table", B=p["B"], point=p["name"], arm="joint+ vs avq_pq", bits_total=p["bits_total"], r10=p["r10_a"], r10_val=p["r10_val_a"],
              r10_avq=p["r10_b"], delta=p["delta"], ci_lo=p["ci_lo"], ci_hi=p["ci_hi"], **{f"m_{k}": p["m"][k] for k in KEYS})
    trend_rows(C, [p for p in pts if p["problem"] == "real"], "tr_sym", problem="real")
    trend_rows(C, [p for p in pts if p["problem"] == "synth"], "tr_sym", problem="synth")
