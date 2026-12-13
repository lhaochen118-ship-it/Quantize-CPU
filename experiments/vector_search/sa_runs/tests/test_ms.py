"""Unit tests of the round-5 objectives (margin risk, score-MSE identity), the MSRQ builder and the MA / MS gates.
Run: python -m pytest experiments/vector_search/sa_runs/tests/test_ms.py -q"""
import os, sys
import numpy as np
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from qvs.core import second_moment, gaussian_clip_table, quantize_codes  # noqa: E402
from qvs.methods import build  # noqa: E402
from qvs.msrq import MSRQ, build_joint  # noqa: E402
from qvs.objectives.margin_risk import (boundary_pairs, gauss_qmse, coord_var_model, dithered_quantize, pair_var,  # noqa: E402
                                        risk, cvar_mask, cvar, sigma_w, mix_sigma, coord_moments_empirical,
                                        within_group_cov)
from qvs.objectives.score_mse import error_moments, score_mse_identity, score_mse_mc, decompose  # noqa: E402

AL, DE = gaussian_clip_table(8, 200_000)


def problem(n=3000, d=12, m=400, seed=0):
    rng = np.random.default_rng(seed)
    X = (rng.standard_normal((n, d)) * np.linspace(2, 0.3, d)).astype(np.float32)
    Q = (rng.standard_normal((m, d)) * np.linspace(0.5, 1.5, d) + 0.2).astype(np.float32)
    mu = X.mean(0).astype(np.float64)
    return X, Q, mu, second_moment(X, mu), second_moment(Q)


def test_risk_gradient_finite_difference():
    rng = np.random.default_rng(1)
    m = np.abs(rng.standard_normal((50, 30))) * 0.5; v = rng.uniform(0.05, 2.0, 50); w = rng.uniform(0.5, 2, (50, 30))
    r = risk(m, v, w)
    for h in (1e-6,):
        fd = (risk(m, v + h, w)["R"] - risk(m, v - h, w)["R"]) / (2 * h)
        assert np.allclose(fd, r["g"], rtol=1e-5, atol=1e-9)
    z = m / np.sqrt(v)[:, None]
    assert np.allclose(r["R"], (w * ndtr(-z)).sum(1)) and (r["bound"] >= r["R"] - 1e-12).all()   # exp(-z^2/2) >= Phi(-z)
    assert (r["g"] >= 0).all()


def test_boundary_pairs_small():
    V = np.array([[5.0, 4.0, 3.9, 3.0, 1.0], [9.0, 8.5, 8.4, 2.0, 1.0]]); I = np.arange(10).reshape(2, 5) + 100
    p = boundary_pairs(V, K=2, cap=2, I=I)
    assert p["m"].shape == (2, 2) and (p["ra"] < 2).all() and (p["rb"] >= 2).all()
    assert np.allclose(np.sort(p["m"][0]), [0.1, 1.0]) and np.allclose(np.sort(p["m"][1]), [0.1, 0.6])
    assert (p["ia"] == np.take_along_axis(I, p["ra"], 1)).all()
    allp = boundary_pairs(V, K=2, cap=100)
    assert allp["m"].shape == (2, 6) and (allp["m"] >= 0).all()


def test_sigma_w_psd_and_constant_weights():
    X, Q, mu, Sx, Sq = problem()
    g = np.random.default_rng(2).uniform(0, 1, len(Q)); Sw, ess = sigma_w(Q, g)
    assert np.linalg.eigvalsh(Sw).min() > -1e-10 and 1 <= ess <= len(Q)
    Sc, ess_c = sigma_w(Q, np.full(len(Q), 0.37))
    assert np.allclose(Sc, Sq, atol=1e-10) and abs(ess_c - len(Q)) < 1e-6
    for lam in (0.0, 0.3, 1.0):
        assert np.allclose(mix_sigma(Sq, Sc, lam), Sq, atol=1e-10)
    mk = cvar_mask(np.arange(10.0), 0.25); assert mk.sum() == 3 and mk[-3:].sum() == 3
    assert cvar([0, 1, 2, 3], 0.5) == 0.5


def test_score_mse_identity_matches_mc():
    X, Q, mu, Sx, Sq = problem(n=800, d=7, m=150)
    for meth, B in (("joint_qaware", 2), ("rand", 1), ("pca_qaware", 3)):
        e = build(meth, Sx, Sq, mu, B, AL, DE, np.random.default_rng(3))
        Y = e.transform(X); Yh = e.encode(X); mom = error_moments(Y, Yh, chunk=97)
        mc = score_mse_mc(Q, e.Ainv, Y, Yh, chunk=101)
        ident = score_mse_identity(Sq, e.Ainv, mom["M"])
        assert abs(ident - mc) <= 1e-9 * mc, (meth, ident, mc)
        dec = decompose(Sq, e.Ainv, mom); assert abs(dec["mse_full"] - mc) <= 1e-9 * mc
        assert abs(score_mse_identity(Sq, e.Ainv, mom["diag"]) - dec["mse_diag"]) < 1e-12 * mc


def test_gauss_qmse_matches_table_and_mc():
    import json
    ct = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "clip_table.json")))
    for b in (1, 2, 3, 4, 6, 8):                               # the cached production table (2M Monte Carlo samples)
        a, dl = ct["alphas"][b], ct["deltas"][b]
        tol = 5e-3 if b <= 4 else 3e-2                         # Monte Carlo error of the table grows with b (rare tails)
        assert abs(gauss_qmse(a, b)[0] - dl) < tol * dl, (b, gauss_qmse(a, b), dl)
    z = np.random.default_rng(4).standard_normal(400_000)
    for b, c in ((2, 1.3), (3, 3.0)):
        Lv = 1 << b; st = 2 * c / Lv; k = np.clip(np.floor(z / st) + Lv // 2, 0, Lv - 1); zh = (k - Lv // 2 + 0.5) * st
        assert abs(np.mean((z - zh) ** 2) - gauss_qmse(c, b)[0]) < 0.02 * gauss_qmse(c, b)[0]


def test_coord_model_close_to_measured_on_gaussian():
    rng = np.random.default_rng(5); d = 10; X = (rng.standard_normal((60000, d)) * np.linspace(2, 0.5, d)).astype(np.float32)
    Q = rng.standard_normal((500, d)).astype(np.float32); mu = X.mean(0).astype(np.float64); Sx = second_moment(X, mu); Sq = second_moment(Q)
    e = build("joint_qaware", Sx, Sq, mu, 2, AL, DE, np.random.default_rng(0))
    D = coord_var_model(e, Sx, "det"); Y = e.transform(X); E = (e.encode(X) - Y).astype(np.float64)
    assert np.allclose(D, (E ** 2).mean(0), rtol=0.08), (D, (E ** 2).mean(0))
    v = pair_var(e.qmap(Q), D); assert v.shape == (500,) and (v > 0).all()


def test_dithered_quantizer_unbiased():
    rng = np.random.default_rng(6); d = 5; bits = np.array([1, 2, 3, 2, 0]); sc = np.array([4.0, 4.0, 4.0, 2.0, 1.0])
    y = rng.uniform(-1.5, 1.5, (1, d)).astype(np.float32); Y = np.repeat(y, 40000, 0)
    Yh, over = dithered_quantize(Y, bits, sc, seed=11)
    assert over == 0.0
    err = Yh.astype(np.float64) - Y
    step = 2 * sc / (1 << bits)
    for k in range(4):
        se = np.sqrt(step[k] ** 2 / 12 / len(Y))
        assert abs(err[:, k].mean()) < 5 * se, (k, err[:, k].mean(), se)
        assert abs(err[:, k].var() - step[k] ** 2 / 12) < 0.03 * step[k] ** 2 / 12
    assert (Yh[:, 4] == 0).all()
    a, _ = dithered_quantize(Y[:100], bits, sc, seed=11); b1, _ = dithered_quantize(Y[:60], bits, sc, seed=11)
    b2, _ = dithered_quantize(Y[60:100], bits, sc, seed=11, row0=60)
    assert np.array_equal(a, np.vstack([b1, b2]))                                   # chunked calls reproduce the stream
    det = quantize_codes(Y[:1], bits, sc)[1]; assert det.shape == (1, d)


def test_equal_bits_and_joint_reproduction():
    X, Q, mu, Sx, Sq = problem(n=4000, d=13, m=600)
    from qvs.sa import topk
    _, V = topk(Q, X, 30)
    p = boundary_pairs(V, K=5, cap=20)
    for B in (2, 3):
        total = int(round(B * 13))
        ref = build("joint_qaware", Sx, Sq, mu, B, AL, DE, np.random.default_rng(7))
        j = build_joint(Sx, Sq, mu, total, AL, DE, 7)
        assert np.array_equal(ref.bits, j.bits) and np.allclose(ref.T, j.T) and np.array_equal(ref.encode(X), j.encode(X))
        Ib, _ = topk(Q[:40], X, 30)
        encs = []; nstep = 0
        for vm in ("model", "empirical", "boundary"):
            M = MSRQ(Sx, Sq, mu, total, AL, DE, 7, Q, p["m"], vmodel=vm, Xs=X[:2000], Xb=X[Ib])
            assert np.array_equal(M.joint.bits, j.bits)
            for mode, lam in (("mean", 0.5), ("cvar", 0.25), ("mean", 0.0)):
                prev = None
                for t, e, info in M.chain(mode, 0.2, lam, 3):
                    if t == "stop":
                        assert "reason" in info; break
                    # safeguard: the accepted criterion strictly decreases along the chain
                    assert info["crit"] < info["crit_prev"] and (prev is None or abs(info["crit_prev"] - prev) < 1e-12 * max(1, prev))
                    prev = info["crit"]; nstep += 1; encs.append(e)
                    a, b = M.isolation(info["S_mix"]); encs += [a, b]
                    assert np.array_equal(b.bits, j.bits)
            obj = M.objective(M.joint); assert obj["R_cvar"] >= obj["R_mean"] - 1e-12
        assert all(int(e.bits.sum()) == total for e in encs)
        assert nstep >= 1


def test_gates_on_synthetic_rows():
    from experiments.vector_search.sa_runs.dirs_ma import gate_ma
    from experiments.vector_search.sa_runs.dirs_ms import gate_ms, GATE_ARMS
    cells = [(k, dd, b, m, q) for k in ("iso", "t3") for dd in (32,) for b in (2,) for m in ("joint_qaware", "rand") for q in ("det", "dither")]
    rows = [dict(tag=f"dir_MA01_x_s{s}", seed=s, view="cell", predictor="bound_model", dist=k, dim=dd, b=b, method=m, quant=q,
                 emp_rate=0.01 * (i + 1) + 0.001 * s, pred_mean=0.02 * (i + 1) + 0.002 * s, median_ratio=3.0, evaluable=True)
            for s in (0, 1) for i, (k, dd, b, m, q) in enumerate(cells)]
    kw = dict(seeds=(0, 1), dists=("iso", "t3"), dims=(32,), bits=(2,))
    g = gate_ma(rows, **kw); assert g["evaluable"] and g["passed"], g
    rows_bad = [dict(r, median_ratio=50.0) for r in rows]; assert not gate_ma(rows_bad, **kw)["passed"]
    g = gate_ma(rows[:-1], **kw); assert not g["evaluable"] and not g["passed"] and g["details"]["n_missing"] == 1, g
    assert not gate_ma([], **kw)["evaluable"]
    base = dict(tag="dir_MS01_t2i_s0", data="t2i", view="contrast", arm_a="msrq", arm_b="joint_qaware", bits_total_a=400.0,
                bits_total_b=400.0, evaluable=True)
    rows = []
    for s in (0, 1, 2):
        for B in (2.0, 3.0):
            rows += [dict(base, seed=s, B=B, metric="r10", mean_delta=-0.002, ci_lo=-0.006, ci_hi=0.002, rel_change=None),
                     dict(base, seed=s, B=B, metric="r10_w10", mean_delta=0.01, ci_lo=-0.002, ci_hi=0.02, rel_change=None),
                     dict(base, seed=s, B=B, metric="binv", mean_delta=-0.01, ci_lo=-0.015, ci_hi=-0.005, rel_change=-0.2),
                     dict(base, seed=s, B=B, metric="pinv", mean_delta=-0.01, ci_lo=-0.015, ci_hi=-0.005, rel_change=-0.2),
                     dict(tag="dir_MS01_t2i_s0", data="t2i", seed=s, B=B, view="timing", minutes=1.0)]
            rows += [dict(tag="dir_MS01_t2i_s0", data="t2i", seed=s, B=B, view="arm", arm=a, evaluable=True) for a in GATE_ARMS]
    g = gate_ms(rows); assert g["evaluable"] and g["passed"], g
    rows2 = [dict(r, rel_change=-0.05) if r.get("metric") == "binv" else r for r in rows]; assert not gate_ms(rows2)["passed"]
    rows3 = [dict(r, mean_delta=-0.02) if r.get("metric") == "r10" else r for r in rows]; assert not gate_ms(rows3)["passed"]
    # incomplete: one arm row missing, one arm not evaluable, one timing row missing, or an error row -> not evaluable
    drop_arm = [r for r in rows if not (r.get("arm") == "msrq_bits_only" and r["seed"] == 2 and r["B"] == 3.0)]
    bad_arm = [dict(r, evaluable=False) if (r.get("arm") == "msrq" and r["seed"] == 1) else r for r in rows]
    no_time = [r for r in rows if not (r.get("view") == "timing" and r["seed"] == 0 and r["B"] == 2.0)]
    err = rows + [dict(tag="dir_MS01_t2i_s0", data="t2i", seed=0, B=2.0, view="error", error="x")]
    for rr in (drop_arm, bad_arm, no_time, err):
        g = gate_ms(rr); assert not g["evaluable"] and not g["passed"], g["details"]["missing"]
    assert not gate_ms(rows, seeds=(0, 1, 2, 3))["evaluable"]
    # split jobs: the same rows spread over files whose tags differ by the split suffix are merged; duplicates count once
    split = [dict(r, tag=r["tag"] + ("_MS_BS2" if r["B"] == 2.0 else "_MS_BS3")) for r in rows]
    g2 = gate_ms(split); assert g2["evaluable"] and g2["passed"], g2["details"]["missing"]
    g3 = gate_ms(rows + [dict(r, tag=r["tag"] + "_MS_ARMScore") for r in rows])
    assert g3["evaluable"] and all(c["r10"]["n_seeds"] == 3 for c in g3["details"]["cells"].values())
    # data sets are (data, n): rows with another --nitems are a separate, incomplete data set
    other = [dict(r, n=100000) for r in rows if r.get("arm") != "msrq"]
    assert not gate_ms(rows + other)["evaluable"]
    assert not gate_ms([dict(r, tag="dir_MS02_t2i_s0") for r in rows])["evaluable"]          # wrong direction
    assert not gate_ms([])["evaluable"]


def test_pair_var_uses_covariance_not_second_moment():
    rng = np.random.default_rng(3); n, d = 200_000, 6
    b = np.array([0.5, -0.3, 0.2, 0.0, 0.4, -0.1]); sd = np.linspace(0.2, 0.6, d)
    Y = rng.standard_normal((n, d)); Yh = Y + b + rng.standard_normal((n, d)) * sd        # errors = bias + noise
    mom = coord_moments_empirical(Y, Yh); q = rng.standard_normal((5, d))
    v_cov, v_M = pair_var(q, mom["cov"]), pair_var(q, mom["M"])
    E = Yh - Y; dif = (E[: n // 2] - E[n // 2:]) @ q.T                                     # pair differences e_i - e_j
    assert np.allclose(v_cov, dif.var(0), rtol=0.03)
    assert np.allclose(v_M - v_cov, 2 * (q @ mom["bias"]) ** 2, rtol=1e-6, atol=1e-9)        # the overestimate of M


def test_within_group_cov_cancels_common_component():
    rng = np.random.default_rng(4); g, L, d = 3000, 20, 5
    common = rng.standard_normal((g, 1, d)) * 3.0; noise = rng.standard_normal((g, L, d)) * np.linspace(0.1, 0.5, d)
    Y = np.zeros((g * L, d)); Yh = (common + noise).reshape(g * L, d)
    C = within_group_cov(Y, Yh, L)
    assert np.allclose(np.diag(C), np.linspace(0.1, 0.5, d) ** 2, rtol=0.05)
    E = (common + noise); dif = E[:, 0] - E[:, 1]                                             # pair inside a group
    assert np.allclose(2 * np.diag(C), dif.var(0), rtol=0.08)
    try:
        within_group_cov(Y[:-1], Yh[:-1], L); raise AssertionError("should raise")
    except ValueError:
        pass


def test_chain_safeguard_stops_when_risk_increases():
    X, Q, mu, Sx, Sq = problem(n=3000, d=10, m=300)
    from qvs.sa import topk
    _, V = topk(Q, X, 30); p = boundary_pairs(V, K=5, cap=20)

    class Worse(MSRQ):                      # every rebuilt code is declared worse than the joint start
        def _eval(self, enc, alpha):
            o, r, mk = MSRQ._eval(self, enc, alpha)
            if enc is not self.joint:
                o = dict(o, R_mean=o["R_mean"] + 1.0, R_cvar=o["R_cvar"] + 1.0)
            return o, r, mk
    M = Worse(Sx, Sq, mu, 20, AL, DE, 1, Q, p["m"])
    out = list(M.chain("mean", 0.1, 0.5, 3))
    assert len(out) == 1 and out[0][0] == "stop" and "safeguard" in out[0][2]["reason"]
    assert out[0][2]["tries"].count(":") == len(MSRQ.ETAS)
