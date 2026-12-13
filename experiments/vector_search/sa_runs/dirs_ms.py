"""Family MS (round 5): MSRQ, margin-risk reweighted joint quantisation (PIPELINE_R5 §2.1; method in qvs/msrq.py).

MS01 = W0-02 MSRQ-PILOT (pilot: t2i with --nitems 100000, B in MS_BS = 2, 3, seeds 0-2; gate G1-MS = gate_ms).
MS02 = W1-01 MSRQ-MULTI (main table: B in MS_BS = 2, 3, 4, plus the strongest round-4 baselines at equal bits_total
       when the budget allows, and the calibration-sample sensitivity Q_cal in {1k, 10k, 90k}).

Protocol (HANDOFF_RESEARCH §3.2). Q_cal = learn[:90k] gives Sq and the pair queries; Q_val = learn[90k:91k] chooses
every knob (r10_val, ties -> earlier candidate in the enumeration order below); Q_test = test[:2000] only reports.
Label-free calibration: the pair queries are MS_NPAIRQ (5k) random Q_cal queries (permutation, rule A3) with their exact
top-L (L = MS_L = 50) on X; boundary pairs = (exact top-K, K = 10) x (ranks K+1..L), the MS_CAP (50) smallest margins per
query. Q_test is never used for any choice.

Arms at each B (all scalar codes share the encoder, clip table and the SAME clip grid kappa in MS_KAPPAS chosen on
Q_val, rule A1):
  rand, pca_qaware (bits_total = B d); iso_geomean_ridge (RaBitQ-like isotropic code on G = Sx^-1 # Sq with the
  eigen-floored inverse, B d + 32 bits: one float per item), compared only with joint_qaware rebuilt at B d + 32 bits
  ('joint_qaware@iso_bits'); joint_qaware (reference, B d bits);
  msrq_mean / msrq_cvar: Q_val choice over the pair-variance model vmodel in MS_VMODELS (default model, boundary:
  Gaussian per-coordinate model vs error covariance measured on the exact top-L items of MS_NBQ (200) calibration
  queries, centred per query; qvs/msrq.py), T in 1..MS_TMAX, lam in MS_LAMS (lam = 0 only if the weighted effective
  sample size >= 2 d), (cvar) alpha in MS_ALPHAS, kappa; msrq: the Q_val choice over both modes (the method; gate);
  msrq_bits_only (a) / msrq_basis_only (b): isolation arms at msrq's chosen S_mix (rule A4), kappa on Q_val.
  Every chain is safeguarded (qvs.msrq.MSRQ.chain): a step is accepted only if its Q_cal criterion (mean risk / CVaR)
  strictly decreases, with step sizes eta = 1, 1/2, 1/4, else the chain stops; cand rows record crit_prev, crit, eta,
  tries and the stop reason (per-iteration risk).
  Enumeration (= tie order): vmodel in MS_VMODELS order, mode mean before cvar, alpha ascending, lam descending
  (closest to Sq first), T ascending, kappa ascending. Every MSRQ arm has exactly the bits_total of joint_qaware (asserted in qvs.msrq and contrast()).
MS02 adds, at T_pq = 8 floor(B d / 8) bits (equal to B d on all real datasets; otherwise joint_qaware is rebuilt at
T_pq and MSRQ contrasts against PQ baselines are not made): OPQ and AVQ-PQ (dirs_aa.opq_arm / avq_arms, ScaNN threshold
chosen on Q_val) and joint+ (dirs_aa.JP, B d bits, memory-equal 4-bit factor), each only when the cost plan fits
MS_BUDGET_H (rows view='plan' / 'skipped' say what was dropped), plus calibration sensitivity at B in MS_CALSENS_B:
Sq and pair queries from the first ncal of the same Q_cal permutation (pair queries capped at 10k), the chosen
(mode, alpha, lam, T) and kappas of the main run kept fixed (one factor: ncal).

Metrics per reported arm (view='arm'): Ctx.evaluate (r10_val, r10, r100, r1, r10_rerank100), worst-decile / worst-1%
query recall r10_w10 / r10_w1 (mean of the lowest 10% / 1% per-query recall@10, i.e. lower CVaR), binv = per-query
inversion rate on the test boundary pairs (exact top-50 of each test query, same pair rule), pinv = inversion rate on
100 random rank pairs inside the exact top-100, score bias / MSE on the exact top-100, the exact score-MSE identity
(tr(Sq_test A^-1 M_e A^-T), M_e over 20k random items) with its diagonal approximation and the Gaussian per-coordinate
model, time and peak RSS. Contrasts (view='contrast', and view='calsens' for the sensitivity): paired bootstrap over
test queries (2000 resamples) of mean r10, r10_w10 (CVaR difference recomputed on every resample), binv, pinv, with
mean_delta, ci_lo, ci_hi, rel_change = value_a / value_b - 1 (None when value_b <= 1e-12), verdict (sign of the
CI), better ('a' / 'b' / 'tie' with the metric's direction), bits_total_a / bits_total_b (asserted equal).

Rows are written BEFORE any assert (a failed check leaves an evaluable=False row, never a silently shorter file), and
gate_ms requires the complete expected row set (experience_faults/experiences_code.md).

Job splitting (only the knobs of directions.SPLIT_ENV, which suffix the result tag so split files never overwrite
each other; gate_ms merges the rows of all files of one (direction, data, n, seed)):
  MS_BS    bit budgets of this job (MS01 default 2,3; MS02 default 2,3,4);
  MS_ARMS  parts of this job, any of core, baselines, calsens (default all; MS01 only uses core). Without 'core' the
           job still builds joint_qaware and repeats the MSRQ Q_val selection (deterministic: same seed, same rows of
           Q_cal / Q_val), reports only joint_qaware and msrq, and writes no msrq - joint_qaware contrast (that row
           comes only from the core job, so merged files never double-count a seed);
  MS_NCAL  calibration sizes of the calsens part (default 1000,10000,90000).
Other env knobs: MS_KAPPAS, MS_LAMS, MS_ALPHAS, MS_TMAX, MS_VMODELS, MS_NBQ, MS_NPAIRQ, MS_L, MS_CAP, MS_BUDGET_H (MS02 baselines plan,
default 2.6 h), MS_HARD_H (runtime guard, default 3.2 h), MS_BASELINES (opq,avq_pq,joint+), MS_AVQ_TS (AVQ threshold grid, default
dirs_aa.AVQ_TS), MS_CALSENS_B (2),
MS_MAC_S / MS_TOPK_S / MS_QZ_S (cost-model unit costs)."""
import os, time, resource
import numpy as np
from .directions import D
from .data import log
from .dirs_w import yfull, chunks, calib_top
from qvs.core import quantize_codes, second_moment
from qvs.msrq import MSRQ, build_joint
from qvs.sa import topk, recall_rows, gather_scores
from qvs.objectives.margin_risk import boundary_pairs, coord_var_model, cvar
from qvs.objectives.score_mse import error_moments, decompose

F32, F64 = np.float32, np.float64


def _envl(name, default, typ=float):
    v = os.environ.get(name, "")
    return tuple(typ(x) for x in v.split(",") if x.strip()) if v.strip() else tuple(default)


KAPPAS = tuple(sorted(_envl("MS_KAPPAS", (1.0, 1.25, 1.5, 2.0))))
LAMS = tuple(sorted(_envl("MS_LAMS", (0.5, 0.0)), reverse=True))
VMODELS = _envl("MS_VMODELS", ("model", "boundary"), str)
NBQ = int(os.environ.get("MS_NBQ", "200"))              # calibration queries whose exact top-L give vmodel='boundary'
ETAS = (1.0, 0.5, 0.25)                                  # safeguard step sizes (qvs.msrq.MSRQ.ETAS)
ALPHAS = tuple(sorted(_envl("MS_ALPHAS", (0.1, 0.3))))
TMAX = int(os.environ.get("MS_TMAX", "3"))
NPAIRQ = int(os.environ.get("MS_NPAIRQ", "5000")); NPAIRQ_MAX = 10_000
KB = int(os.environ.get("MS_K", "10")); LB = int(os.environ.get("MS_L", "50")); CAP = int(os.environ.get("MS_CAP", "50"))
NITEM_MOM, NRP, NBOOT = 20_000, 100, 2000
CALS = tuple(sorted(_envl("MS_NCAL", (1000, 10_000, 90_000), int)))
PARTS = _envl("MS_ARMS", ("core", "baselines", "calsens"), str)
assert PARTS and set(PARTS) <= {"core", "baselines", "calsens"}, ("MS_ARMS must list core / baselines / calsens", PARTS)
CALSENS_B = _envl("MS_CALSENS_B", (2.0,))
BASELINES = tuple(x.strip() for x in os.environ.get("MS_BASELINES", "opq,avq_pq,joint+").split(",") if x.strip())
BUDGET_H = float(os.environ.get("MS_BUDGET_H", "2.6")); HARD_H = float(os.environ.get("MS_HARD_H", "3.2"))
MAC_S = float(os.environ.get("MS_MAC_S", "3e-11"))      # s per multiply-add of a dense GEMM (local 1 thread: 2.3e-11)
TOPK_S = float(os.environ.get("MS_TOPK_S", "6e-11"))    # s per multiply-add of a chunked top-k scan (round-3 Kaggle EVAL_C)
QZ_S = float(os.environ.get("MS_QZ_S", "2.5e-8"))       # s per coordinate of quantize_codes (local 1 thread: 2.0e-8)
METRICS = ("r10", "r10_w10", "binv", "pinv")
AVQ_TS_MS = _envl("MS_AVQ_TS", ())                       # override of dirs_aa.AVQ_TS (ScaNN threshold grid, chosen on Q_val)


# ============================================================== cost model (op counting; used for the plan rows)
def cost_core(n, d, B, n_iso=True):
    """Seconds for one B of the MSRQ table (MS01 part): sweeps (transform + kappa grid of quantise + Q_val top-10),
    full reports (3000-query top-100 + pairs + moments), basis builds (~12 d^3)."""
    nch = len(VMODELS) * (1 + len(ALPHAS)) * len(LAMS) * TMAX
    nsw = 1 + 2 + (2 if n_iso else 0) + nch + 2
    sweep = n * d * d * MAC_S + len(KAPPAS) * (n * d * QZ_S + 1000 * n * d * TOPK_S)
    rep = 3000 * n * d * TOPK_S + NITEM_MOM * d * d * MAC_S * 2
    nrep = 3 + (2 if n_iso else 0) + 3 + 2
    # safeguard: up to len(ETAS) candidate builds per step, each = basis (~12 d^3) + pair-query map (+ boundary encode)
    tries = nch * 1.5 * (12 * d ** 3 + (NPAIRQ + NBQ * LB) * d * d) * MAC_S + nch * 1.5 * NBQ * LB * d * QZ_S
    return nsw * sweep + nrep * rep + nsw * 12 * d ** 3 * MAC_S + tries


def cost_pairs(n, d, nq=NPAIRQ):
    return nq * n * d * TOPK_S


def cost_calsens(n, d):
    rep = 3000 * n * d * TOPK_S + NITEM_MOM * d * d * MAC_S * 2
    return sum(min(c, NPAIRQ_MAX) * n * d * TOPK_S + 2 * (n * d * d * MAC_S + n * d * QZ_S + rep) + TMAX * 12 * d ** 3 * MAC_S
               for c in CALS)


def cost_baselines(C, B, fams, avq_nT):
    from .dirs_aa import c_opq, c_avq, c_jp, layout, nbytes_of, OPQ_NTRAIN, AVQ_NTRAIN
    nb = nbytes_of(C, B); out = {}
    if "opq" in fams:
        nsub, dp, ds = layout(C.d, nb); out["opq"] = c_opq(C.n, nsub, ds, OPQ_NTRAIN, 10, dp)
    if "avq_pq" in fams and avq_nT > 0:
        nsub, dp, _ = layout(C.d, nb); out["avq_pq"] = avq_nT * c_avq(C.n, nsub, 256, AVQ_NTRAIN, dp)
    if "joint+" in fams:
        out["joint+"] = c_jp(C.n, C.d)
    return out


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0


# ============================================================== shared preparation (label-free pairs, test pairs)
class Prep:
    def __init__(self, C):
        t = time.time(); assert C.n >= 100 and len(C.Qc) > 0 and len(C.Qt) > 0, (C.n, len(C.Qc), len(C.Qt))
        self.perm = np.random.default_rng(C.seed + 77).permutation(len(C.Qc))
        npq = min(NPAIRQ, len(C.Qc))
        self.Qp = np.ascontiguousarray(C.Qc[self.perm[:npq]]); Ip, Vp = topk(self.Qp, C.X, LB)
        self.pairs = boundary_pairs(Vp, KB, CAP)
        nbq = min(NBQ, npq); assert nbq > 0 and Ip.shape[1] == LB, (nbq, Ip.shape)
        self.Xb = C.X[Ip[:nbq]]                       # (nbq, L, d) exact top-L of the first nbq pair queries (vmodel boundary)
        self.Xs = C.X[np.sort(np.random.default_rng(C.seed + 6).permutation(C.n)[:min(NITEM_MOM, C.n)])] if "empirical" in VMODELS else None
        Iex = np.asarray(C.gt[:, :100]); Vex = gather_scores(C.Qt, C.X, Iex).astype(F64)
        o = np.argsort(-Vex, 1, kind="stable"); self.Iex = np.take_along_axis(Iex, o, 1); self.Vex = np.take_along_axis(Vex, o, 1)
        self.tp = boundary_pairs(self.Vex[:, :LB], KB, CAP)
        r = np.random.default_rng(C.seed + 99); a = r.integers(0, 100, (len(C.Qt), NRP)); b = r.integers(0, 100, (len(C.Qt), NRP))
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        self.rp = (lo, hi, (lo != hi) & (np.take_along_axis(self.Vex, lo, 1) > np.take_along_axis(self.Vex, hi, 1)))
        self.R = np.sort(np.random.default_rng(C.seed + 5).permutation(C.n)[:min(NITEM_MOM, C.n)])
        self.Sq_t = second_moment(C.Qt)
        self.t_pairs = time.time() - t
        log("MS prep", f"{self.t_pairs:.1f}s", "pair queries", npq, "pairs/query", self.pairs["m"].shape[1])


# ============================================================== arm evaluation
def qall(enc, Yf, kappa):
    """Decoded codes of all items from their transformed coordinates Yf at clip multiplier kappa (Encoder.encode
    semantics, isotropic codes scaled per vector)."""
    sc = np.asarray(enc.scale, F64) * float(kappa); out = np.empty_like(Yf)
    for s, t in chunks(len(Yf)):
        Y = Yf[s:t]
        if enc.isotropic:
            nr = np.linalg.norm(Y, axis=1, keepdims=True).astype(F32); nr[nr == 0] = 1.0
            out[s:t] = quantize_codes(Y / nr, enc.bits, sc)[1] * nr
        else:
            out[s:t] = quantize_codes(Y, enc.bits, sc)[1]
    return out


def val_r10(C, enc, Yh):
    I, _ = topk(enc.qmap(C.Qv), Yh, 10, C.Qv @ enc.muf)
    return float(recall_rows(I, C.gv, 10).mean() / 10.0)


def sweep(C, enc):
    """Transform once, quantise at every kappa, Q_val recall@10. Returns ([(kappa, r10_val)], best (kappa, val, Yh),
    seconds). Ties -> smaller kappa."""
    t = time.time(); Yf = yfull(enc, C.X); res = []; best = None
    for k in KAPPAS:
        Yh = qall(enc, Yf, k); v = val_r10(C, enc, Yh); res.append((k, v))
        if best is None or v > best[1] + 1e-12:
            best = (k, v, Yh)
        del Yh
    del Yf
    return res, best, time.time() - t


def gf_of(enc):
    """Global floats of a scalar code: data map + query map (d x d each), mean, clip scales."""
    d = len(enc.bits); return int(2 * d * d + 2 * d)


def arm_of(C, name, B, enc, sw, bits, side, cfg, t_build=0.0, **info):
    res, best, ts = sw
    for k, v in res:
        C.row(view="cand", B=B, arm=name, kappa=k, r10_val=v, cfg=cfg, **{k2: v2 for k2, v2 in info.items() if not isinstance(v2, np.ndarray)})
    return dict(name=name, B=B, enc=enc, kappa=best[0], val=best[1], Yh=best[2], bits=float(bits), code_bits=float(np.sum(enc.bits)),
                side_bits=float(side), cfg=cfg, t_build=t_build + ts)


def report(C, P, a, view="arm", akey=None, **extra):
    """Full test evaluation of an arm (its Yh is dropped afterwards). Returns the contrast record (per-query arrays)."""
    enc, Yh, kap = a["enc"], a["Yh"], a["kappa"]; t = time.time(); akey = akey or f"{a['name']}_B{a['B']:g}"
    I, _ = topk(enc.qmap(C.Qall), Yh, 100, C.Qall @ enc.muf)
    m = C.evaluate(I, name=akey)
    rt = recall_rows(I[C.nv:], C.gt, 10) / 10.0
    Qmt = enc.qmap(C.Qt); G = gather_scores(Qmt, Yh, P.Iex, C.Qt @ enc.muf).astype(F64)
    tk = lambda r: np.take_along_axis(G, r, 1)
    binv = (tk(P.tp["ra"]) < tk(P.tp["rb"])).mean(1)
    lo, hi, vr = P.rp; pinv = ((tk(lo) < tk(hi)) & vr).sum(1) / np.maximum(vr.sum(1), 1)
    E = G - P.Vex
    Yr = enc.transform(C.X[P.R]); mom = error_moments(Yr, Yh[P.R]); dec = decompose(P.Sq_t, enc.Ainv, mom)
    mse_model = None
    if not enc.isotropic:
        Gq = np.diag(enc.Ainv.T @ P.Sq_t @ enc.Ainv)
        mse_model = float(Gq @ coord_var_model(enc, C.Sx, "det", scale=np.asarray(enc.scale, F64) * kap))
    C.arrs[f"{akey}_binv"] = binv.astype(F32)
    w10, w1 = cvar(rt, 0.1), cvar(rt, 0.01)
    fin = bool(np.isfinite([m["r10"], m["r10_val"], w10, binv.mean(), pinv.mean(), dec["mse_full"]]).all())
    rng_ok = bool(0 <= m["r10"] <= 1 and 0 <= m["r10_val"] <= 1 and 0 <= m["r100"] <= 1)
    full = dec["mse_full"]
    C.row(view=view, B=a["B"], arm=a["name"], bits_total=a["bits"], code_bits=a["code_bits"], side_bits_item=a["side_bits"],
          global_floats=gf_of(enc), kappa=kap, cfg=a["cfg"], **m, r10_w10=w10, r10_w1=w1, r10_q10=float(np.quantile(rt, 0.1)),
          binv=float(binv.mean()), pinv=float(pinv.mean()), bias_top100=float(E.mean()), mse_top100=float((E ** 2).mean()),
          score_mse=full, score_mse_diag=dec["mse_diag"], offdiag_score_share=dec["offdiag_score_share"],
          bias_score_share=dec["bias_score_share"], score_mse_model=mse_model,
          model_over_emp=(mse_model / full) if (mse_model is not None and full > 1e-300) else None,
          build_s=round(a["t_build"], 2), eval_s=round(time.time() - t, 2), peak_rss_gb=round(peak_gb(), 3),
          evaluable=bool(fin and rng_ok), check=("ok" if fin and rng_ok else f"finite={fin} in_range={rng_ok}"), **extra)
    assert fin and rng_ok, (a["name"], m)          # after the row (a failed check leaves an evaluable=False row)
    a["Yh"] = None
    return dict(name=a["name"], B=a["B"], bits=a["bits"], rt=rt, binv=binv, pinv=pinv, m=m)


def _stat(metric, Z):
    """Statistic of per-query values along the last axis: lower 10% tail mean for r10_w10, else mean."""
    if metric == "r10_w10":
        k = max(1, int(np.ceil(0.1 * Z.shape[-1]))); return np.sort(Z, axis=-1)[..., :k].mean(-1)
    return Z.mean(-1)


def contrast(C, B, a, b, rng, view="contrast", **extra):
    """Paired bootstrap rows a - b for every metric both records carry (equal bits_total asserted, rule A1; the failure
    is written as an evaluable=False row first)."""
    if abs(a["bits"] - b["bits"]) >= 1e-9:
        C.row(view=view, B=B, contrast=f"{a['name']} - {b['name']}", arm_a=a["name"], arm_b=b["name"], bits_total_a=a["bits"],
              bits_total_b=b["bits"], evaluable=False, error="unequal bits_total", **extra)
        raise AssertionError(("unequal bits_total", a["name"], a["bits"], b["name"], b["bits"]))
    for metric in METRICS:
        key = "rt" if metric.startswith("r10") else metric
        if key not in a or key not in b:
            continue
        x, y = np.asarray(a[key], F64), np.asarray(b[key], F64); nq = len(x)
        if not (nq == len(y) and nq > 0):
            C.row(view=view, B=B, contrast=f"{a['name']} - {b['name']}", metric=metric, arm_a=a["name"], arm_b=b["name"],
                  evaluable=False, error=f"query counts {nq} / {len(y)}", **extra)
            raise AssertionError((a["name"], b["name"], nq, len(y)))
        va, vb = float(_stat(metric, x)), float(_stat(metric, y))
        idx = rng.integers(0, nq, (NBOOT, nq)); bs = _stat(metric, x[idx]) - _stat(metric, y[idx])
        md, lo, hi = va - vb, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
        hb = metric.startswith("r10")
        ev = bool(np.isfinite([md, lo, hi, va, vb]).all())
        better = ("a" if lo > 0 else "b" if hi < 0 else "tie") if hb else ("a" if hi < 0 else "b" if lo > 0 else "tie")
        C.row(view=view, B=B, contrast=f"{a['name']} - {b['name']}", metric=metric, arm_a=a["name"], arm_b=b["name"],
              bits_total_a=a["bits"], bits_total_b=b["bits"], value_a=va, value_b=vb, mean_delta=md, ci_lo=lo, ci_hi=hi,
              rel_change=(va / vb - 1.0) if vb > 1e-12 else None, verdict="a>b" if lo > 0 else ("a<b" if hi < 0 else "tie"),
              better=better, significant=bool(lo > 0 or hi < 0), higher_is_better=hb, evaluable=ev, n_q=nq, **extra)


def alias(C, B, recs, src, nm, reason="same Q_val choice", **kw):
    """Arm nm is the same code as the already reported arm src: copy its row (same_as=src) and its record."""
    row = [r for r in C.rows if r.get("view") == "arm" and r.get("B") == B and r.get("arm") == src][-1]
    keep = {k: v for k, v in row.items() if k not in ("tag", "data", "seed", "n", "d", "arm", "same_as", "same_reason") and k not in kw}
    C.row(**keep, arm=nm, same_as=src, same_reason=reason, **kw)
    recs[nm] = dict(recs[src], name=nm, same_as=src)


# ============================================================== one bit budget
def run_B(C, P, B, rng, ms02, g0):
    d = C.d; total = int(round(B * d)); Bint = float(B).is_integer()
    t = time.time()
    Ms = {vm: MSRQ(C.Sx, C.Sq, C.mu, total, C.alphas, C.deltas, C.seed, P.Qp, P.pairs["m"], vmodel=vm, Xs=P.Xs, Xb=P.Xb)
          for vm in VMODELS}
    M = Ms[VMODELS[0]]; tj = time.time() - t
    for vm, Mv in Ms.items():      # every vmodel starts from the same joint code (rule A1)
        assert np.array_equal(Mv.joint.bits, M.joint.bits) and np.array_equal(Mv.joint.T, M.joint.T), vm
    recs = {}
    a = arm_of(C, "joint_qaware", B, M.joint, sweep(C, M.joint), total, 0, "basis=joint(Sq),alloc=water-filling", tj,
               **{f"{k}_{vm}": v for vm, Mv in Ms.items() for k, v in Mv.objective(M.joint).items()})
    recs["joint_qaware"] = report(C, P, a); kap_j = a["kappa"]; del a
    core = "core" in PARTS
    for meth in (("rand", "pca_qaware") if core else ()):
        e = C.enc(meth, B); recs[meth] = report(C, P, arm_of(C, meth, B, e, sweep(C, e), total, 0, f"method={meth}"))
    if Bint and core:
        e = C.enc("iso_geomean_ridge", B)
        recs["iso_geomean_ridge"] = report(C, P, arm_of(C, "iso_geomean_ridge", B, e, sweep(C, e), total + 32, 32,
                                                        "isotropic G=Sx^-1#Sq (eigen-floored inverse), 1 float/item"))
        e = build_joint(C.Sx, C.Sq, C.mu, total + 32, C.alphas, C.deltas, C.seed)
        recs["joint_qaware@iso_bits"] = report(C, P, arm_of(C, "joint_qaware@iso_bits", B, e, sweep(C, e), total + 32, 0,
                                                            "joint_qaware at B d + 32 bits"))
        contrast(C, B, recs["joint_qaware@iso_bits"], recs["iso_geomean_ridge"], rng)
    elif core:
        C.row(view="skipped", B=B, arm="iso_geomean_ridge", skipped="isotropic code needs integer B")
    # ---- MSRQ chains (candidate order = tie order)
    groups = {"msrq_mean": None, "msrq_cvar": None, "msrq": None}
    for vm in VMODELS:
        for mode, als in (("mean", (None,)), ("cvar", ALPHAS)):
            for al in als:
                for lam in LAMS:
                    tb = time.time(); arm = f"msrq_{mode}"
                    for it, enc, info in Ms[vm].chain(mode, al if al is not None else 0.1, lam, TMAX, etas=ETAS):
                        base = dict(view="cand", B=B, arm=arm, vmodel=vm, mode=mode, alpha=al, lam=lam,
                                    crit_prev=info["crit_prev"], R_mean_prev=info["R_mean_prev"], R_cvar_prev=info["R_cvar_prev"],
                                    ess=info.get("ess"), tries=info.get("tries"))
                        if it == "stop":
                            C.row(**base, T=info["t"], stopped=info["reason"], accepted=False); break
                        tbuild = time.time() - tb; sw = sweep(C, enc); tb = time.time()
                        cfg = f"vmodel={vm},mode={mode},alpha={al},lam={lam},T={it}"
                        for k, v in sw[0]:
                            C.row(**base, T=it, kappa=k, r10_val=v, accepted=True, eta=info["eta"], crit=info["crit"],
                                  R_mean=info["R_mean"], R_cvar=info["R_cvar"], bound_mean=info["bound_mean"],
                                  bits_changed_vs_joint=int((enc.bits != M.joint.bits).sum()))
                        k, v, Yh = sw[1]
                        cand = dict(enc=enc, kappa=k, val=v, Yh=Yh, cfg=cfg, S_mix=info["S_mix"], vmodel=vm, mode=mode, alpha=al,
                                    lam=lam, T=it, t_build=tbuild + sw[2])
                        for g in (arm, "msrq"):
                            if groups[g] is None or v > groups[g]["val"] + 1e-12:
                                if groups[g] is not None and all(groups[g] is not groups[h] for h in groups if h != g):
                                    groups[g]["Yh"] = None
                                groups[g] = cand
                        del Yh, cand
    done = {}
    for g in (("msrq", "msrq_mean", "msrq_cvar") if core else ("msrq",)):
        c = groups[g]
        if c is None:
            C.row(view="skipped", B=B, arm=g, skipped="every chain stopped"); continue
        same = [h for h, r in done.items() if r[0] is c]
        if same:      # the same Q_val choice as an arm already reported: identical numbers by construction (rule A7 note)
            alias(C, B, recs, same[0], g); done[g] = (c, recs[g]); continue
        a = dict(name=g, B=B, enc=c["enc"], kappa=c["kappa"], val=c["val"], Yh=c["Yh"], bits=float(total),
                 code_bits=float(np.sum(c["enc"].bits)), side_bits=0.0, cfg=c["cfg"], t_build=c["t_build"])
        recs[g] = report(C, P, a, same_as=None, vmodel=c["vmodel"], mode=c["mode"], alpha=c["alpha"], lam=c["lam"], T=c["T"],
                         bits_changed_vs_joint=int((c["enc"].bits != M.joint.bits).sum()))
        done[g] = (c, recs[g])
    for g in groups:
        if groups[g] is not None:
            groups[g]["Yh"] = None
    best = groups["msrq"]
    if best is not None and core:
        t = time.time(); ea, eb = M.isolation(best["S_mix"]); tiso = time.time() - t
        # identical codes are detected, not re-run (rule A7): (a) with the joint bits IS joint_qaware; (b) when the full
        # arm kept the joint bits IS msrq (same basis, bits, seed)
        same_a = "joint_qaware" if np.array_equal(ea.bits, M.joint.bits) else None
        same_b = "msrq" if np.array_equal(best["enc"].bits, M.joint.bits) else None
        for nm, e, desc, sm in (("msrq_bits_only", ea, "basis=joint(Sq), bits from S_mix", same_a),
                                ("msrq_basis_only", eb, "basis from S_mix, bits of joint(Sq)", same_b)):
            if sm is not None:
                alias(C, B, recs, sm, nm, reason="identical code (same basis, bit vector and seed)",
                      bits_changed_vs_joint=int((e.bits != M.joint.bits).sum())); continue
            recs[nm] = report(C, P, arm_of(C, nm, B, e, sweep(C, e), total, 0, f"{desc}; S_mix of {best['cfg']}", tiso / 2),
                              bits_changed_vs_joint=int((e.bits != M.joint.bits).sum()))
    for nm in ("msrq", "msrq_mean", "msrq_cvar", "msrq_bits_only", "msrq_basis_only", "rand", "pca_qaware"):
        if nm in recs and core:
            contrast(C, B, recs[nm], recs["joint_qaware"], rng, same_as=recs[nm].get("same_as"))
    if ms02 and "baselines" in PARTS:
        baselines(C, P, B, rng, recs, g0)
    if ms02 and "calsens" in PARTS:
        if any(abs(B - b) < 1e-9 for b in CALSENS_B) and best is not None:
            calsens(C, P, B, rng, best, kap_j, total)
    return recs


# ============================================================== MS02: baselines and calibration sensitivity
def baselines(C, P, B, rng, recs, g0):
    from .dirs_aa import opq_arm, avq_arms, best_of, JP, nbytes_of, AVQ_TS, AVQ_NTRAIN, OPQ_NTRAIN
    total = int(round(B * C.d)); nb = nbytes_of(C, B); Tpq = 8 * nb; plan = getattr(C, "_ms_plan", {})
    fams = [f for f in BASELINES if f in plan.get(B, {}).get("fams", BASELINES)]
    avq_T = plan.get(B, {}).get("avq_T", AVQ_TS_MS or AVQ_TS)
    refj = recs["joint_qaware"]
    if Tpq != total:
        e = build_joint(C.Sx, C.Sq, C.mu, Tpq, C.alphas, C.deltas, C.seed)
        refj = recs["joint_qaware@pq_bits"] = report(C, P, arm_of(C, "joint_qaware@pq_bits", B, e, sweep(C, e), Tpq, 0,
                                                                  "joint_qaware at 8 floor(B d / 8) bits"))
    for f in BASELINES:
        if f not in fams:
            C.row(view="skipped", B=B, arm=f, skipped="dropped by the cost plan (MS_BUDGET_H)")
    est = cost_baselines(C, B, fams, len(avq_T)); bl = {}

    def guard(f):
        el = time.time() - g0
        if el + est.get(f, 0.0) > HARD_H * 3600:
            C.row(view="skipped", B=B, arm=f, skipped=f"runtime guard: elapsed {el / 3600:.2f} h + est {est[f] / 3600:.2f} h > {HARD_H} h"); return False
        return True

    def put(a, nm):
        r = dict(name=nm, B=B, bits=float(a["bits"]), rt=np.asarray(a["rt"], F64), m=a["m"])
        C.row(view="arm", B=B, arm=nm, bits_total=a["bits"], code_bits=a["code_bits"], side_bits_item=a["side_bits"],
              global_floats=a["gfloats"], cfg=a["cfg"], **a["m"], r10_w10=cvar(r["rt"], 0.1), r10_w1=cvar(r["rt"], 0.01),
              r10_q10=float(np.quantile(r["rt"], 0.1)), peak_rss_gb=round(peak_gb(), 3),
              **{k: v for k, v in a["info"].items() if not isinstance(v, (np.ndarray, list, dict))})
        return r
    if "opq" in fams and guard("opq"):
        a = opq_arm(C, B, nb, OPQ_NTRAIN, 10)
        if a is not None:
            bl["opq"] = put(a, "opq")
    if "avq_pq" in fams and guard("avq_pq"):
        arms = avq_arms(C, B, nb, avq_T, AVQ_NTRAIN)
        for x in arms:
            C.row(view="cand", B=B, arm="avq_pq", avq_T=x["info"]["avq_T"], r10_val=x["m"]["r10_val"])
        a = best_of(arms)
        if a is not None:
            bl["avq_pq"] = put(a, "avq_pq")
    if "joint+" in fams and guard("joint+"):
        if not float(B * C.d).is_integer():
            C.row(view="skipped", B=B, arm="joint+", skipped="B d not an integer")
        else:
            jp = JP(C, total, calib_top(C)); sel = jp.select(); a = jp.arm(sel["final"], "joint+"); jp.free()
            bl["joint+"] = put(a, "joint+")
    for nm, r in bl.items():
        if abs(r["bits"] - total) < 1e-9:
            if "msrq" in recs:
                contrast(C, B, recs["msrq"], r, rng)
            contrast(C, B, recs["joint_qaware"], r, rng)
        elif abs(r["bits"] - refj["bits"]) < 1e-9:
            contrast(C, B, refj, r, rng)
            C.row(view="skipped", B=B, contrast=f"msrq - {nm}", skipped=f"unequal memory: msrq {total} bits vs {nm} {r['bits']} bits")
        else:
            C.row(view="skipped", B=B, contrast=f"* - {nm}", skipped=f"no equal-memory partner ({r['bits']} bits)")


def calsens(C, P, B, rng, best, kap_j, total):
    """Q_cal size 1k / 10k / 90k: Sq and pair queries (<= 10k) from the first ncal of the same Q_cal permutation;
    chosen (mode, alpha, lam, T) and both kappas kept (one factor)."""
    for ncal in CALS:
        if ncal > len(C.Qc):
            C.row(view="skipped", B=B, ncal=ncal, skipped=f"Q_cal has {len(C.Qc)} queries"); continue
        t = time.time()
        try:
            idx = P.perm[:ncal]; Sq_n = second_moment(C.Qc[idx]); npq = min(ncal, NPAIRQ_MAX)
            Qpn = np.ascontiguousarray(C.Qc[idx[:npq]]); In, Vn = topk(Qpn, C.X, LB); pn = boundary_pairs(Vn, KB, CAP)
            Mn = MSRQ(C.Sx, Sq_n, C.mu, total, C.alphas, C.deltas, C.seed, Qpn, pn["m"], vmodel=best["vmodel"],
                      Xs=P.Xs, Xb=C.X[In[:min(NBQ, npq)]])
            ej = Mn.joint; Yh = qall(ej, yfull(ej, C.X), kap_j)
            aj = dict(name="joint_qaware", B=B, enc=ej, kappa=kap_j, Yh=Yh, bits=float(total), code_bits=float(np.sum(ej.bits)),
                      side_bits=0.0, cfg=f"ncal={ncal}", t_build=0.0)
            rj = report(C, P, aj, view="calsens", akey=f"joint_qaware_B{B:g}_cal{ncal}", ncal=ncal, npairq=npq)
            em = None
            for it, enc, info in Mn.chain(best["mode"], best["alpha"] if best["alpha"] is not None else 0.1, best["lam"], best["T"], etas=ETAS):
                if it == "stop":
                    C.row(view="skipped", B=B, ncal=ncal, arm="msrq", skipped=info["reason"]); break
                em = enc
            if em is None:
                continue
            am = dict(name="msrq", B=B, enc=em, kappa=best["kappa"], Yh=qall(em, yfull(em, C.X), best["kappa"]), bits=float(total),
                      code_bits=float(np.sum(em.bits)), side_bits=0.0, cfg=f"ncal={ncal},{best['cfg']}", t_build=0.0)
            rm = report(C, P, am, view="calsens", akey=f"msrq_B{B:g}_cal{ncal}", ncal=ncal, npairq=npq)
            contrast(C, B, rm, rj, rng, view="calsens", ncal=ncal)
        except (np.linalg.LinAlgError, FloatingPointError, ValueError) as ex:      # recorded, never silent (rule E)
            log("MS calsens error", ncal, repr(ex))
            C.row(view="error", B=B, ncal=ncal, error=repr(ex)[:300], evaluable=False)
        log("MS calsens", ncal, f"{time.time() - t:.0f}s")


# ============================================================== directions
def plan(C, Bs, ms02, P):
    """Cost plan from op counts (seconds -> plan rows); MS02 baselines are reduced until the estimate fits MS_BUDGET_H:
    AVQ threshold grid -> one T (0.2), then drop AVQ, joint+, OPQ (largest B first)."""
    AVQ_TS = (0.1, 0.2, 0.3, 0.4)
    if ms02:
        from .dirs_aa import AVQ_TS
    AVQ_TS = AVQ_TS_MS or AVQ_TS
    core = {B: cost_core(C.n, C.d, B, float(B).is_integer()) for B in Bs}
    cal = cost_calsens(C.n, C.d) if ms02 and "calsens" in PARTS and any(abs(B - b) < 1e-9 for b in CALSENS_B for B in Bs) else 0.0
    pl = {B: dict(fams=list(BASELINES) if ms02 and "baselines" in PARTS else [], avq_T=tuple(AVQ_TS)) for B in Bs}

    def est():
        return P.t_pairs + sum(core.values()) + cal + sum(sum(cost_baselines(C, B, pl[B]["fams"], len(pl[B]["avq_T"])).values()) for B in Bs)
    steps = []
    for B in sorted(Bs, reverse=True):
        steps.append((B, "avq_T"))
    for f in ("avq_pq", "joint+", "opq"):
        for B in sorted(Bs, reverse=True):
            steps.append((B, f))
    for B, s in steps:
        if est() <= BUDGET_H * 3600:
            break
        if s == "avq_T":
            pl[B]["avq_T"] = (0.2,)
        elif s in pl[B]["fams"]:
            pl[B]["fams"].remove(s)
    e = est()
    for B in Bs:
        C.row(view="plan", B=B, est_core_min=round(core[B] / 60, 1), fams=",".join(pl[B]["fams"]), avq_T=str(pl[B]["avq_T"]),
              est_baselines_min={k: round(v / 60, 1) for k, v in cost_baselines(C, B, pl[B]["fams"], len(pl[B]["avq_T"])).items()})
    C.row(view="plan", est_total_min=round(e / 60, 1), est_calsens_min=round(cal / 60, 1), est_pairs_min=round(P.t_pairs / 60, 2),
          budget_h=BUDGET_H, fits=bool(e <= BUDGET_H * 3600), Bs=str(Bs))
    log("MS plan", f"{e / 60:.1f} min", pl)
    return pl


def run(C, Bs, ms02):
    g0 = time.time()
    C.row(view="config", parts=",".join(PARTS), Bs=str(tuple(Bs)), cals=str(CALS), kappas=str(KAPPAS), lams=str(LAMS), alphas=str(ALPHAS), tmax=TMAX, vmodels=",".join(VMODELS), nbq=NBQ,
          etas=str(ETAS), npairq=NPAIRQ, K=KB, L=LB, cap=CAP,
          baselines=",".join(BASELINES) if ms02 else "", calsens_B=str(CALSENS_B) if ms02 else "", budget_h=BUDGET_H, hard_h=HARD_H,
          threads_omp=os.environ.get("OMP_NUM_THREADS", "unset"), cpus=os.cpu_count())
    if not ms02 and "core" not in PARTS:
        C.row(view="skipped", skipped=f"MS01 runs only the core part (MS_ARMS={','.join(PARTS)})"); return
    P = Prep(C); C._ms_plan = plan(C, Bs, ms02, P); rng = np.random.default_rng(C.seed)
    for B in Bs:
        t = time.time(); run_B(C, P, B, rng, ms02, g0)
        C.row(view="timing", B=B, minutes=round((time.time() - t) / 60, 2), peak_rss_gb=round(peak_gb(), 3))
    C.row(view="timing", total_minutes=round((time.time() - g0) / 60, 2), peak_rss_gb=round(peak_gb(), 3))


@D("MS01", "W0-02 MSRQ pilot: margin-risk (mean / CVaR) reweighted joint code vs joint_qaware, rand, pca_qaware, iso_geomean, isolation arms; worst-decile recall, boundary inversions, paired CIs (B in MS_BS, default 2,3)")
def ms01(C):
    run(C, _envl("MS_BS", (2.0, 3.0)), ms02=False)


@D("MS02", "W1-01 MSRQ main table: MS01 arms at B in MS_BS (default 2,3,4) + OPQ / AVQ-PQ / joint+ at equal bits_total (budget plan) + calibration-sample sensitivity (Q_cal 1k/10k/90k)")
def ms02(C):
    run(C, _envl("MS_BS", (2.0, 3.0, 4.0)), ms02=True)


# ============================================================== gate G1-MS (PIPELINE_R5 §3)
GATE_ARMS = ("joint_qaware", "rand", "pca_qaware", "msrq", "msrq_mean", "msrq_cvar", "msrq_bits_only", "msrq_basis_only")


def _is_ms(r, dirs):
    t = str(r.get("tag", ""))
    return any(f"_{x}_" in t or t.startswith(f"{x}_") or t.startswith(f"dir_{x}") for x in dirs)


def gate_ms(rows, arm="msrq", ref="joint_qaware", inv_red=0.15, w10_gain=0.02, mean_drop=0.01, Bs=(2.0, 3.0),
            seeds=(0, 1, 2), datas=None, dirs=("MS01",), arms=GATE_ARMS):
    """G1-MS from MS rows pooled over seed files (dirs=('MS01',) = the pilot gate; dirs=('MS02',), Bs=(2, 3, 4) for the
    main table; one direction per call). Rows of split jobs (tags that differ only by the directions.split_suffix of
    MS_BS / MS_ARMS / MS_NCAL) are merged: rows are keyed by (data, n, seed, B), never by tag; a data set is the pair
    (data, n), so t2i --nitems 100000 and full t2i are different data sets. Duplicate contrast rows of one key and
    metric (e.g. a file re-run) are counted once (the first one).

    Completeness first (experience_faults/experiences_code.md): for every data set (datas, default the ones present),
    B in Bs and seed in seeds, the rows must contain an evaluable view='arm' row of every arm in `arms`, the four
    contrast rows arm - ref (r10, r10_w10, binv, pinv, evaluable, equal bits_total) and the view='timing' row of that B
    (written after the B finished). Any missing / non-evaluable row, or an 'error' row -> evaluable False (never passed);
    the missing keys are listed in details['missing'].

    Then per (data, B) cell, seeds pooled by averaging mean_delta / ci_lo / ci_hi / rel_change (the seeds share the test
    queries, so this is an average of paired CIs, not a tighter pooled CI):
      inv_ok  = binv rel_change <= -inv_red and ci_hi < 0 (fewer boundary inversions, paired CI excludes 0);
      w10_ok  = r10_w10 mean_delta >= w10_gain and ci_lo > 0;
      mean_ok = r10 mean_delta >= -mean_drop.
    passed = complete and some cell has (inv_ok or w10_ok) and mean_ok, and no cell violates mean_ok."""
    feq = lambda a, b: a is not None and b is not None and abs(float(a) - float(b)) < 1e-9
    dk = lambda r: f"{r.get('data')}|n={r.get('n')}"
    rows = [dict(r, _ds=dk(r)) for r in rows if "tag" not in r or _is_ms(r, dirs)]
    dsets = sorted({r["_ds"] for r in rows if r.get("data") is not None}) if datas is None else list(datas)
    missing, bad = [], []
    for r in rows:
        if r.get("view") == "error":
            bad.append(f"error row: {r['_ds']} s{r.get('seed')} B={r.get('B')} {str(r.get('error', ''))[:80]}")
        if r.get("view") == "contrast" and r.get("arm_a") == arm and r.get("arm_b") == ref and not feq(r.get("bits_total_a"), r.get("bits_total_b")):
            bad.append(f"unequal bits_total: {r['_ds']} s{r.get('seed')} B={r.get('B')}")
    if not dsets:
        missing.append("no rows")
    for dt in dsets:
        for sd in seeds:
            R = [r for r in rows if r["_ds"] == dt and r.get("seed") == sd]
            for B in Bs:
                RB = [r for r in R if feq(r.get("B"), B)]
                if not any(r.get("view") == "timing" for r in RB):
                    missing.append(f"{dt}|s{sd}|B={B:g}|timing")
                for a in arms:
                    if not any(r.get("view") == "arm" and r.get("arm") == a and r.get("evaluable", True) for r in RB):
                        missing.append(f"{dt}|s{sd}|B={B:g}|arm={a}")
                for met in METRICS:
                    if not any(r.get("view") == "contrast" and r.get("arm_a") == arm and r.get("arm_b") == ref and r.get("metric") == met
                               and r.get("evaluable") for r in RB):
                        missing.append(f"{dt}|s{sd}|B={B:g}|contrast {arm}-{ref} {met}")
    complete = not missing and not bad
    C, seen = {}, set()
    for r in rows:
        if r.get("view") != "contrast" or r.get("arm_a") != arm or r.get("arm_b") != ref or r.get("metric") is None:
            continue
        if not any(feq(r.get("B"), B) for B in Bs) or r.get("seed") not in seeds or r["_ds"] not in dsets:
            continue
        key = (r["_ds"], r.get("seed"), float(r.get("B")), r["metric"])
        if key in seen:
            continue
        seen.add(key)
        C.setdefault((r["_ds"], float(r.get("B"))), {}).setdefault(r["metric"], []).append(r)
    cells = {}
    for key, mets in C.items():
        pool = {}
        for met, rs in mets.items():
            ok = [r for r in rs if r.get("evaluable") and None not in (r.get("mean_delta"), r.get("ci_lo"), r.get("ci_hi"))]
            if not ok:
                continue
            rel = [r["rel_change"] for r in ok if r.get("rel_change") is not None]
            pool[met] = dict(mean_delta=float(np.mean([r["mean_delta"] for r in ok])), ci_lo=float(np.mean([r["ci_lo"] for r in ok])),
                             ci_hi=float(np.mean([r["ci_hi"] for r in ok])), rel_change=float(np.mean(rel)) if len(rel) == len(ok) else None,
                             n_seeds=len(ok), min_ci_lo=float(min(r["ci_lo"] for r in ok)), max_ci_hi=float(max(r["ci_hi"] for r in ok)))
        ev = all(m in pool for m in ("r10", "r10_w10", "binv"))
        c = dict(evaluable=ev, **{m: pool.get(m) for m in ("r10", "r10_w10", "binv", "pinv")})
        if ev:
            b, w, mn = pool["binv"], pool["r10_w10"], pool["r10"]
            c["inv_ok"] = bool(b["rel_change"] is not None and b["rel_change"] <= -inv_red and b["ci_hi"] < 0)
            c["w10_ok"] = bool(w["mean_delta"] >= w10_gain and w["ci_lo"] > 0)
            c["mean_ok"] = bool(mn["mean_delta"] >= -mean_drop)
            c["pass"] = bool((c["inv_ok"] or c["w10_ok"]) and c["mean_ok"])
        cells[f"{key[0]}|B={key[1]}"] = c
    evc = [c for c in cells.values() if c["evaluable"]]
    evaluable = bool(complete and len(evc) == len(dsets) * len(Bs) and len(evc) > 0)
    passed = bool(evaluable and any(c["pass"] for c in evc) and all(c["mean_ok"] for c in evc))
    return dict(passed=passed, evaluable=evaluable,
                details=dict(rule=f"({arm} vs {ref}) [binv -{inv_red:.0%} & CI<0 or r10_w10 +{w10_gain} & CI>0] & r10 drop <= {mean_drop}; "
                                  f"complete rows for data x seeds {tuple(seeds)} x B {tuple(Bs)}",
                             complete=complete, missing=missing[:50], n_missing=len(missing), problems=bad[:20],
                             datas=dsets, cells=cells, n_cells=len(cells), n_evaluable=len(evc)))
