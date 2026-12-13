"""Family MA (round 5, W0-01 MARGIN-SYNTH): does the pair-variance model predict which boundary pairs invert?

Synthetic only. The job's --data is a placeholder (the CLI builds a Ctx from it; MA ignores its arrays except the clip
table): every cell builds its own problem from the job seed. Cells: distribution in {iso, aniso, mixture, t3} x
d in MA_DS (default 32, 64, 128) x average bits b in MA_BITS (default 2, 3) x quantiser in {det, dither} (x method in
{joint_qaware, rand} for MA01 / MA03). n = MA_N (20k) items, MA_NQ (2k) test queries, 20k calibration queries (Sq),
1k val queries (unused except by the shared context).

Quantisers (same basis and bit vector, block rotations included):
* det: the clipped deterministic midrise quantiser of qvs.core (clip alpha_b sigma_k, kappa = 1);
* dither: subtractive uniform dither (qvs.objectives.margin_risk.dithered_quantize) on the range +-DITHER_ALPHA sigma_k
  so that overload is rare (fraction recorded); the decoder regenerates the dither from one global 64-bit seed
  (dither_seed, dither_meta_bits = 64 per database, 64 / n bits per item).

Predictions (per test query q and pair (i in exact top-K, j in exact ranks K+1..L), margin m = s_i - s_j > 0):
v(q) = 2 q'^T C q' with C = the per-coordinate MODEL D_k (Gaussian coordinates, coord_var_model) or the measured FULL
error covariance over all items ('emp'; the covariance, not E e e^T: a common bias cancels in a pair difference);
bound = exp(-m^2 / 2v), gauss = Phi(-m / sqrt v). Exact ties (m = 0) are
excluded. Binned comparisons use quantile bins of the key (z = m / sqrt v, m alone, v alone); a bin enters the ratio
pred / emp only with emp > 0 and >= MINB pairs (rule A2); Spearman over bins needs >= 3 bins and non-constant columns.
Rows carry evaluable flags; ratios are computed before rounding (C.row rounds floats to 6 decimals; log10 fields keep
tiny rates).

MA01 pair inversion vs bound / Gaussian approximation (view='cell', one row per cell x predictor; gate_ma uses
     predictor 'bound_model');
MA02 per-query top-K change (K = 1, 10) and 1 - recall@K vs the truncated union bound over pair probabilities;
MA03 error structure: bias, full error covariance vs the diagonal model (off-diagonal energy share), exact score-MSE
     identity vs Monte Carlo, model vs measured, error inflation on the selected (exact top-K) items, runtime;
MA04 per-pair calibration under repeated dithers (MA_REPS draws): empirical inversion frequency per pair vs Phi(-z).
"""
import os, time
import numpy as np
from scipy.special import ndtr
from scipy.stats import spearmanr
from .directions import D
from .data import log
from .dirs_g import subctx
from qvs.core import random_orthogonal
from qvs.sa import topk, gather_scores, recall_rows
from qvs.objectives.margin_risk import coord_var_model, coord_sigma2, dithered_quantize, pair_var
from qvs.objectives.score_mse import error_moments, decompose, score_mse_mc, offdiag_share


def _envl(name, default, typ=float):
    v = os.environ.get(name, "")
    return tuple(typ(x) for x in v.split(",") if x.strip()) if v.strip() else tuple(default)


DISTS = ("iso", "aniso", "mixture", "t3")
DS = _envl("MA_DS", (32, 64, 128), int)
BITS = _envl("MA_BITS", (2, 3), int)
N = int(os.environ.get("MA_N", "20000")); NQ = int(os.environ.get("MA_NQ", "2000")); NCAL = 20_000; NVAL = 1_000
REPS = int(os.environ.get("MA_REPS", "16"))
K, L = 10, 100
NBINS, MINB = 20, 100
DITHER_ALPHA = 4.0
QUANTS = ("det", "dither")
PREDS = ("bound_model", "gauss_model", "bound_emp", "gauss_emp")


# ---------------------------------------------------------------- problems
def ma_problem(kind, d, seed, n=N, nq=NQ):
    """Items and queries of one synthetic cell. iso: X ~ N(0, I), q ~ N(qm, I). aniso: power-law spectra (items j^-1,
    queries j^-1.5, query basis = 0.3 item basis + 0.7 random, re-orthonormalised), non-zero query mean (as data.synth).
    mixture: 20 Gaussian clusters (centres 2 sqrt(lx), within 0.5 sqrt(lx)) in the item basis. t3: aniso items with
    Student-t (3 dof) coordinates scaled to unit variance. Queries of mixture / t3 follow the aniso query law.
    Returns X, Q_cal, Q_val, Q_test (float32)."""
    rng = np.random.default_rng([int(seed), int(d), DISTS.index(kind), 5])
    j = np.arange(1, d + 1.0); m_all = NCAL + NVAL + nq
    if kind == "iso":
        X = rng.standard_normal((n, d)); qm = 0.3 * rng.standard_normal(d)
        Q = rng.standard_normal((m_all, d)) + qm
    else:
        lx = j ** -1.0; lq = j ** -1.5
        Ux = random_orthogonal(d, rng); Uq0 = random_orthogonal(d, rng)
        Qb, _ = np.linalg.qr((0.3 * Ux + 0.7 * Uq0).T); Uq = Qb.T
        if kind == "aniso":
            Z = rng.standard_normal((n, d)) * np.sqrt(lx)
        elif kind == "t3":
            Z = rng.standard_t(3, (n, d)) / np.sqrt(3.0) * np.sqrt(lx)
        elif kind == "mixture":
            cen = rng.standard_normal((20, d)) * 2.0 * np.sqrt(lx)
            Z = cen[rng.integers(0, 20, n)] + 0.5 * rng.standard_normal((n, d)) * np.sqrt(lx)
        else:
            raise ValueError(kind)
        X = Z @ Ux
        qm = 0.5 * np.sqrt(lq.sum() / d) * rng.standard_normal(d) @ Uq
        Q = (rng.standard_normal((m_all, d)) * np.sqrt(lq)) @ Uq + qm
    X = X.astype(np.float32); Q = Q.astype(np.float32)
    return X, Q[:NCAL], Q[NCAL:NCAL + NVAL], Q[NCAL + NVAL:]


def dither_seed(seed, kind, d, b):
    return int(np.random.default_rng([int(seed), DISTS.index(kind), int(d), int(b), 77]).integers(1, 2 ** 62))


def quantise(S, enc, Y, quant, seed, kind, b, rep=0):
    """Decoded code coordinates and the model D_k of the given quantiser; info: overload fraction, dither seed."""
    if quant == "det":
        return enc.encode(S.X), coord_var_model(enc, S.Sx, "det"), dict(overload=None, dither_seed=None, dither_meta_bits=0)
    sc = np.where(enc.bits > 0, DITHER_ALPHA * np.sqrt(coord_sigma2(enc, S.Sx)), 0.0)
    ds = dither_seed(seed, kind, S.d, b) + rep
    Yh, over = dithered_quantize(Y, enc.bits, sc, ds)
    return Yh, coord_var_model(enc, S.Sx, "dither", scale=sc), dict(overload=over, dither_seed=ds, dither_meta_bits=64)


def cells(C, methods, quants=QUANTS):
    """Iterates (cell dict, S, enc, Y, Yh, Dm, qinfo, exact (Iex, Vex)) over every configured cell."""
    for kind in DISTS:
        for d in DS:
            t0 = time.time(); S = subctx(C, *ma_problem(kind, d, C.seed)); Iex, Vex = topk(S.Qt, S.X, L)
            log("MA problem", kind, d, f"{time.time() - t0:.1f}s")
            for b in BITS:
                for meth in methods:
                    enc = S.enc(meth, b); Y = enc.transform(S.X)
                    for qz in quants:
                        t = time.time(); Yh, Dm, qi = quantise(S, enc, Y, qz, C.seed, kind, b)
                        cell = dict(dist=kind, dim=d, b=b, method=meth, quant=qz, n_items=S.n, n_queries=len(S.Qt))
                        yield cell, S, enc, Y, Yh, Dm, dict(qi, t_quant_s=round(time.time() - t, 3)), (Iex, Vex)


# ---------------------------------------------------------------- comparisons
def _spear(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    if len(a) < 3 or np.ptp(a) <= 0 or np.ptp(b) <= 0:
        return None
    r = spearmanr(a, b)[0]
    return float(r) if np.isfinite(r) else None


def bin_compare(pred, emp, key, nb=NBINS, minc=MINB):
    """Quantile bins of key: per-bin mean prediction and empirical rate; Spearman over bins (>= 3 bins, non-constant)
    and the median of pred / emp over bins with emp > 0 and >= minc members (None if no such bin, rule A2)."""
    pred = np.asarray(pred, np.float64).ravel(); emp = np.asarray(emp, np.float64).ravel(); key = np.asarray(key, np.float64).ravel()
    edges = np.unique(np.quantile(key, np.linspace(0, 1, nb + 1)))
    if len(edges) < 2:
        return dict(rho=None, median_ratio=None, n_bins=1, n_bins_ratio=0, max_ratio=None, min_ratio=None)
    bi = np.clip(np.searchsorted(edges, key, side="right") - 1, 0, len(edges) - 2)
    cnt = np.bincount(bi, minlength=len(edges) - 1).astype(np.float64); keep = cnt > 0
    pm = np.bincount(bi, pred, len(edges) - 1)[keep] / cnt[keep]; em = np.bincount(bi, emp, len(edges) - 1)[keep] / cnt[keep]
    ok = (em > 0) & (cnt[keep] >= minc); rat = pm[ok] / em[ok]
    return dict(rho=_spear(pm, em), median_ratio=float(np.median(rat)) if ok.any() else None, n_bins=int(keep.sum()),
                n_bins_ratio=int(ok.sum()), max_ratio=float(rat.max()) if ok.any() else None,
                min_ratio=float(rat.min()) if ok.any() else None)


def lg(x):
    return float(np.log10(max(float(x), 1e-300)))


def pair_block(S, enc, Yh, Iex, Vex, Kq=K):
    """Estimated scores of each test query's exact top-L, margins / inversions of the pairs (top-Kq x ranks Kq+1..L)."""
    Qm = enc.qmap(S.Qt); off = S.Qt @ enc.muf
    G = gather_scores(Qm, Yh, Iex, off).astype(np.float64); Vx = Vex.astype(np.float64)
    M = Vx[:, :Kq, None] - Vx[:, None, Kq:]; inv = (G[:, :Kq, None] < G[:, None, Kq:]).astype(np.float64)
    return Qm, off, G, M, inv


def preds_of(Qm, Dm, Memp, M):
    """Predicted pair probabilities (m, K, L-K) for the four predictors, plus v per query."""
    out = {}; vs = {}
    for src, Mv in (("model", Dm), ("emp", Memp)):
        v = np.maximum(pair_var(Qm, Mv), 1e-300); z = M / np.sqrt(v)[:, None, None]; vs[src] = v
        out[f"bound_{src}"] = np.exp(-0.5 * z * z); out[f"gauss_{src}"] = ndtr(-z)
    return out, vs


# ---------------------------------------------------------------- MA01-MA04
@D("MA01", "pair inversion rate of boundary pairs vs the tail bound exp(-m^2/2v) and Phi(-m/sqrt v): binned by z, margin, v (synthetic cells)")
def ma01(C):
    for cell, S, enc, Y, Yh, Dm, qi, (Iex, Vex) in cells(C, ("joint_qaware", "rand")):
        t = time.time(); Qm, off, G, M, inv = pair_block(S, enc, Yh, Iex, Vex)
        mom = error_moments(Y, Yh); P, vs = preds_of(Qm, Dm, mom["cov"], M)
        val = M > 0; t_pred = time.time() - t
        vrat = vs["model"] / np.maximum(vs["emp"], 1e-300)
        for p in PREDS:
            pr = P[p][val]; em = inv[val]; v = vs["model" if p.endswith("model") else "emp"]
            vk = np.broadcast_to(v[:, None, None], M.shape)[val]
            bz = bin_compare(pr, em, M[val] / np.sqrt(vk)); bm = bin_compare(pr, em, M[val]); bv = bin_compare(pr, em, vk)
            er = float(em.mean()); pmn = float(pr.mean())
            C.row(dirn="MA01", view="cell", **cell, predictor=p, n_pairs=int(val.sum()), emp_rate=er, pred_mean=pmn,
                  log10_emp=lg(er), log10_pred=lg(pmn), cell_ratio=(pmn / er) if er > 0 else None,
                  rho_bins=bz["rho"], median_ratio=bz["median_ratio"], max_ratio=bz["max_ratio"], min_ratio=bz["min_ratio"],
                  n_bins=bz["n_bins"], n_bins_ratio=bz["n_bins_ratio"], rho_bins_margin=bm["rho"], median_ratio_margin=bm["median_ratio"],
                  rho_bins_v=bv["rho"], median_ratio_v=bv["median_ratio"],
                  v_model_over_emp_median=float(np.median(vrat)),
                  evaluable=bool(er > 0 and bz["rho"] is not None and bz["median_ratio"] is not None),
                  t_pred_s=round(t_pred, 3), **qi)


@D("MA02", "per-query top-K change (K = 1, 10) and 1 - recall@K vs the truncated union bound over pair probabilities (synthetic cells)")
def ma02(C):
    """Targets per test query: set_change = 1[estimated top-K != exact top-K]; miss = 1 - recall@K. Predictions:
    min(1, sum_pairs p) for set_change and min(1, sum_pairs p / K) for miss (an item of the exact top-K is displaced only
    if some item outside is ranked above it, so displaced <= number of inverted pairs). Pairs: exact top-K x ranks
    K+1..L (L = 100), i.e. the union bound TRUNCATED at rank L (pairs with deeper items are ignored: an approximation).
    At 2-3 bits with 20k items the top-10 set changes for almost every query (saturated target, evaluable False);
    K = 1 and the miss target stay informative."""
    for cell, S, enc, Y, Yh, Dm, qi, (Iex, Vex) in cells(C, ("joint_qaware",)):
        mom = error_moments(Y, Yh)
        for Kq in (1, K):
            Qm, off, G, M, inv = pair_block(S, enc, Yh, Iex, Vex, Kq)
            P, vs = preds_of(Qm, Dm, mom["cov"], M)
            val = (M > 0).astype(np.float64)
            Ik, _ = topk(Qm, Yh, Kq, off); hits = recall_rows(Ik, Iex, Kq)
            tg = dict(set_change=(hits < Kq).astype(np.float64))
            if Kq > 1:                                       # K = 1: miss == set_change by definition (no duplicate rows)
                tg["miss"] = (Kq - hits) / float(Kq)
            n_inv = (inv * val).sum((1, 2))
            for p in PREDS:
                tot = (P[p] * val).sum((1, 2))
                for tname, emp in tg.items():
                    U = np.minimum(1.0, tot if tname == "set_change" else tot / Kq)
                    bq = bin_compare(U, emp, U, nb=10, minc=50)
                    er = float(emp.mean()); pmn = float(U.mean())
                    C.row(dirn="MA02", view="cell", **cell, k=Kq, target=tname, predictor=p, emp_rate=er, pred_mean=pmn,
                          log10_emp=lg(er), log10_pred=lg(pmn), cell_ratio=(pmn / er) if er > 0 else None, rho_bins=bq["rho"],
                          median_ratio=bq["median_ratio"], n_bins=bq["n_bins"], n_bins_ratio=bq["n_bins_ratio"],
                          frac_bound_vacuous=float((U >= 1).mean()), exp_pairs_inverted=float(tot.mean()),
                          obs_pairs_inverted=float(n_inv.mean()), rho_query=_spear(U, emp),
                          evaluable=bool(0 < er < 1 and bq["rho"] is not None and bq["median_ratio"] is not None), **qi)


@D("MA03", "error structure: bias, full error covariance vs diagonal model (off-diagonal share), exact score-MSE identity vs Monte Carlo, error on selected items")
def ma03(C):
    for cell, S, enc, Y, Yh, Dm, qi, (Iex, Vex) in cells(C, ("joint_qaware", "rand")):
        t = time.time(); mom = error_moments(Y, Yh); Sq_t = (S.Qt.astype(np.float64).T @ S.Qt.astype(np.float64)) / len(S.Qt)
        dec = decompose(Sq_t, enc.Ainv, mom); t_id = time.time() - t
        t = time.time(); mc = score_mse_mc(S.Qt, enc.Ainv, Y, Yh); t_mc = time.time() - t
        Gq = np.diag(enc.Ainv.T @ Sq_t @ enc.Ainv); mse_model = float(Gq @ Dm)
        Qm = enc.qmap(S.Qt); G = gather_scores(Qm, Yh, Iex, S.Qt @ enc.muf).astype(np.float64); E = G - Vex.astype(np.float64)
        sd = np.sqrt(np.maximum(np.diag(mom["cov"]), 1e-300))
        cor = mom["cov"] / np.outer(sd, sd); np.fill_diagonal(cor, 0.0)
        full = dec["mse_full"]
        C.row(dirn="MA03", view="cell", **cell, mse_mc=mc, mse_identity=full, identity_rel_err=abs(full - mc) / mc if mc > 0 else None,
              mse_diag=dec["mse_diag"], offdiag_score_share=dec["offdiag_score_share"], bias_score_share=dec["bias_score_share"],
              offdiag_energy_share=offdiag_share(mom["M"]), max_abs_err_corr=float(np.abs(cor).max()),
              bias_rel_max=float(np.max(np.abs(mom["bias"]) / sd)), mse_model_diag=mse_model,
              model_over_emp=(mse_model / full) if full > 0 else None,
              diag_model_over_emp_median=float(np.median(Dm / np.maximum(mom["diag"], 1e-300))),
              mse_top10=float((E[:, :K] ** 2).mean()), mse_top100=float((E ** 2).mean()),
              top10_over_all=float((E[:, :K] ** 2).mean() / mc) if mc > 0 else None,
              mean_err_top10=float(E[:, :K].mean()), t_identity_s=round(t_id, 4), t_mc_s=round(t_mc, 3), **qi)


@D("MA04", "per-pair calibration of Phi(-m/sqrt v) under repeated subtractive dithers (MA_REPS draws, model v exact up to overload)")
def ma04(C):
    for cell, S, enc, Y, Yh, Dm, qi, (Iex, Vex) in cells(C, ("joint_qaware",), quants=("dither",)):
        Qm, off, G0, M, inv0 = pair_block(S, enc, Yh, Iex, Vex)
        cnt = inv0.copy(); over = [qi["overload"]]; t = time.time()
        for r in range(1, REPS):
            Yr, _, q2 = quantise(S, enc, Y, "dither", C.seed, cell["dist"], cell["b"], rep=r)
            cnt += pair_block(S, enc, Yr, Iex, Vex)[4]; over.append(q2["overload"])
        val = M > 0; freq = (cnt / REPS)[val]
        v = np.maximum(pair_var(Qm, Dm), 1e-300); z = (M / np.sqrt(v)[:, None, None])[val]
        for p, pr in (("gauss_model", ndtr(-z)), ("bound_model", np.exp(-0.5 * z * z))):
            bz = bin_compare(pr, freq, pr)
            C.row(dirn="MA04", view="cell", **cell, predictor=p, reps=REPS, n_pairs=int(val.sum()), emp_rate=float(freq.mean()),
                  pred_mean=float(pr.mean()), rho_bins=bz["rho"], median_ratio=bz["median_ratio"], n_bins_ratio=bz["n_bins_ratio"],
                  rho_pairs=_spear(pr, freq), abs_calib_err=float(np.abs(pr - freq).mean()),
                  overload_max=float(max(over)), evaluable=bool(bz["rho"] is not None and bz["median_ratio"] is not None),
                  t_reps_s=round(time.time() - t, 2), dither_seed=qi["dither_seed"], dither_meta_bits=64)


# ---------------------------------------------------------------- gate G1-MA (PIPELINE_R5 §3)
def gate_ma(rows, predictor="bound_model", rho_min=0.8, ratio_max=10.0, min_cells=5, seeds=(0, 1, 2), dists=DISTS, dims=None,
            bits=None, methods=("joint_qaware", "rand"), quants=QUANTS):
    """G1-MA from MA01 rows pooled over seed files.

    Completeness first (experience_faults/experiences_code.md): every expected MA01 cell row (dist x dim x b x method x
    quant x seed, dims / bits default to MA_DS / MA_BITS) must be present for `predictor`, else evaluable False (never
    passed); missing keys in details['missing']. A present but non-evaluable cell (no inversions, too few bins) is
    allowed and simply does not enter the statistics.

    Statistic: Spearman over cells (each cell x seed one point) between the cell's mean predicted bound and its
    empirical inversion rate >= rho_min, AND the bound is not vacuous: median over cells of the within-cell median bin
    ratio bound / empirical <= ratio_max. < min_cells evaluable cells -> evaluable False."""
    dims = tuple(DS if dims is None else dims); bits = tuple(BITS if bits is None else bits)

    def is_ma01(r):
        return r.get("dirn") == "MA01" if "dirn" in r else "_MA01_" in str(r.get("tag", ""))
    pts = [r for r in rows if is_ma01(r) and r.get("view") == "cell"]
    have = {(r.get("dist"), r.get("dim"), r.get("b"), r.get("method"), r.get("quant"), r.get("seed")) for r in pts
            if r.get("predictor") == predictor}
    missing = [f"{k}|d={d}|b={b}|{m}|{q}|s{sd}" for k in dists for d in dims for b in bits for m in methods for q in quants
               for sd in seeds if (k, d, b, m, q, sd) not in have]
    errors = [r for r in rows if r.get("view") == "error"]
    complete = not missing and not errors
    keyset = {(k, d, b, m, q, sd) for k in dists for d in dims for b in bits for m in methods for q in quants for sd in seeds}
    uniq, seen = [], set()
    for r in pts:                     # files of one seed re-run or split: each (cell, seed, predictor) counted once
        k = (r.get("dist"), r.get("dim"), r.get("b"), r.get("method"), r.get("quant"), r.get("seed"), r.get("predictor"))
        if k[:6] in keyset and k not in seen:
            seen.add(k); uniq.append(r)
    pts = uniq

    def summ(pred, sub=None):
        P = [r for r in pts if r.get("predictor") == pred and r.get("evaluable") and (sub is None or sub(r))
             and r.get("median_ratio") is not None and r.get("emp_rate", 0) > 0]
        if len(P) < min_cells:
            return dict(n_cells=len(P), rho_cells=None, median_ratio=None, evaluable=False)
        rho = _spear([r["pred_mean"] for r in P], [r["emp_rate"] for r in P])
        med = float(np.median([r["median_ratio"] for r in P]))
        rb = [r["rho_bins"] for r in P if r.get("rho_bins") is not None]
        return dict(n_cells=len(P), rho_cells=rho, median_ratio=med, median_rho_bins=float(np.median(rb)) if rb else None,
                    evaluable=rho is not None)
    main = summ(predictor)
    det = {p: summ(p) for p in PREDS}
    by_q = {q: summ(predictor, lambda r, q=q: r.get("quant") == q) for q in quants}
    by_d = {dist: summ(predictor, lambda r, dist=dist: r.get("dist") == dist) for dist in dists}
    ev = bool(complete and main["evaluable"])
    passed = bool(ev and main["rho_cells"] >= rho_min and main["median_ratio"] <= ratio_max)
    return dict(passed=passed, evaluable=ev, details=dict(rule=f"Spearman_cells(pred {predictor}, emp) >= {rho_min} and median bin ratio <= {ratio_max}; "
                                                               f"complete cells x seeds {tuple(seeds)}",
                                                          complete=complete, missing=missing[:50], n_missing=len(missing),
                                                          n_error_rows=len(errors), main=main, by_predictor=det, by_quant=by_q,
                                                          by_dist=by_d, n_seeds=len({r.get("seed") for r in pts})))
