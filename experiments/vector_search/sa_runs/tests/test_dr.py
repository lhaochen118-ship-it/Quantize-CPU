"""Unit tests of qvs/objectives/robust_cov.py (DRQP) and of the DR family (dirs_dr.py).
Run from the repo root: python -m pytest experiments/vector_search/sa_runs/tests/test_dr.py -q
1. support-function identity (random C, S_hat, rho): the maximiser S_hat + rho v v^T is feasible and attains the value,
   random feasible Sigma never exceed it;
2. the exact robust allocation (threshold sweep) equals brute force on tiny d (c = 1 and arbitrary c);
3. rho = 0 reduces to the plain water-filling (sweep, fictitious play, fixed point = joint_qaware);
4. fictitious play: lower bound <= brute-force optimum <= returned objective; spectral floor properties;
5. a tiny DR01 cell: equal bits_total across contrasted arms, every encoder spends exactly B d bits, recall in [0, 1];
6. gate_dr logic on constructed complete row sets (pass, fail on the average-recall condition, not evaluable, smoke
   rows ignored) and the completeness requirement (missing done row / arm / seed file, skipped cell, failed check row)."""
import itertools, os, sys, tempfile
import numpy as np

os.environ.setdefault("JOB_OUT", tempfile.mkdtemp(prefix="test_dr_"))
os.environ.setdefault("DR_MS", "1000"); os.environ.setdefault("DR_BS", "2")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from qvs.core import allocate_bits, second_moment  # noqa: E402
from qvs.objectives.robust_cov import (verify_support, DiagPath, objective_diag, robust_bits_fp, robust_basis_fp,  # noqa: E402
                                       robust_eval, spectral_floor, nuclear, rho_split_half, rho_bootstrap, jfit, qdiag)
from experiments.vector_search.sa_runs.data import clip_table  # noqa: E402

AL, DL = clip_table()


def rand_psd(rng, d, rank=None):
    Z = rng.standard_normal((d, rank or d)); return Z @ Z.T


def brute(d, bmax, total):
    return [np.array(b) for b in itertools.product(range(bmax + 1), repeat=d) if sum(b) == total]


def test_support_identity():
    rng = np.random.default_rng(0)
    for d, rk in ((4, None), (7, 2), (12, None), (12, 3)):
        for rho in (0.0, 0.1, 2.0):
            S = rand_psd(rng, d) + 0.5 * np.eye(d); C = rand_psd(rng, d, rk)
            out = verify_support(S, C, rho, rng, ntrial=150)
            assert out["passed"], out
            assert abs(out["value"] - (np.trace(S @ C) + rho * np.linalg.eigvalsh(C)[-1])) <= 1e-9 * abs(out["value"])


def test_diag_exact_equals_bruteforce():
    rng = np.random.default_rng(1)
    for trial in range(120):
        d = int(rng.integers(2, 5)); bmax = 3; total = int(rng.integers(0, bmax * d + 1))
        a = rng.exponential(size=d) * (rng.random(d) < .85); s = rng.exponential(size=d)
        c = np.ones(d) if trial % 2 == 0 else rng.exponential(size=d)
        path = DiagPath(a, s, c, total, DL, bmax)
        for rho in (0.0, 0.05, 0.5, 5.0, 100.0):
            b, info = path.choose(rho)
            assert b.sum() == total and b.min() >= 0 and b.max() <= bmax
            f = objective_diag(b, a, s, c, rho, DL); assert abs(f - info["obj"]) <= 1e-12 * max(1, f)
            best = min(objective_diag(bb, a, s, c, rho, DL) for bb in brute(d, bmax, total))
            assert f <= best * (1 + 1e-12) + 1e-15, (trial, rho, f, best)


def test_rho0_is_plain_waterfilling():
    rng = np.random.default_rng(2)
    for d, B in ((9, 2), (40, 3)):
        a, s = rng.exponential(size=d), rng.exponential(size=d)
        plain = allocate_bits(a * s, B * d, DL, 8)
        assert (DiagPath(a, s, 1.0, B * d, DL, 8).choose(0.0)[0] == plain).all()
        G = rng.standard_normal((d, d))
        b, info = robust_bits_fp(G, a, s, 0.0, B * d, DL, 8, iters=3)
        assert (b == plain).all() and info["t_best"] == 0 and info["gap_rel"] == 0
    from qvs.methods import build
    X = (rng.standard_normal((3000, 20)) * np.linspace(2, .2, 20)).astype(np.float32); Q = rng.standard_normal((500, 20)) @ rng.standard_normal((20, 20))
    Sx, Sq, mu = np.cov(X.T, bias=True), second_moment(Q), X.mean(0)
    f = robust_basis_fp(Sx, Sq, 0.0, 40, DL, 8, iters=3)
    e = build("joint_qaware", Sx, Sq, mu, 2, AL, DL, np.random.default_rng(0))
    assert f["t_best"] == 0 and (f["bits_both"] == e.bits).all() and (f["bits_basis"] == e.bits).all()


def test_fictitious_play_bounds_and_floor():
    rng = np.random.default_rng(3)
    for trial in range(20):
        d, bmax, total = 4, 3, 6
        G = rng.standard_normal((d, d)); a, s = rng.exponential(size=d), rng.exponential(size=d); rho = (0.1, 1.0, 10.0)[trial % 3]
        P0 = spectral_floor(rand_psd(rng, d, 2) + 1e-3 * np.eye(d), 1.0) if trial % 2 else None
        b, info = robust_bits_fp(G, a, s, rho, total, DL, bmax, iters=6, P0=P0)
        best = min(robust_eval(G, a, s, bb, rho, DL)[0] for bb in brute(d, bmax, total))
        assert info["lower"] <= best * (1 + 1e-9) and info["obj"] >= best * (1 - 1e-9), (info, best)
        assert abs(robust_eval(G, a, s, b, rho, DL)[0] - info["obj"]) <= 1e-9 * info["obj"]
    S = rand_psd(rng, 10, 4); rho = 0.3 * np.trace(S)
    P = spectral_floor(S, rho); ev = np.linalg.eigvalsh(P)
    assert ev.min() >= -1e-10 and abs(np.trace(P) - 1) < 1e-10 and abs(nuclear(rho * P) - rho) <= 1e-9 * rho
    lam = np.linalg.eigvalsh(S + rho * P); lam0 = np.linalg.eigvalsh(S)
    assert lam.min() >= lam0.min() and np.sum(lam > lam.min() * (1 + 1e-9)) <= np.sum(lam0 > lam.min())   # floored bottom
    Q = rng.standard_normal((400, 10)); r0, ds = rho_split_half(Q, 3, 0); rb, _ = rho_bootstrap(Q, 4, .9, 0)
    assert r0 > 0 and rb > 0 and len(ds) == 3


def test_rho_scale_invariance():
    """rho = c * rho0 is scale-free: queries x alpha -> rho0 x alpha^2, and the same robust bits / basis bits."""
    rng = np.random.default_rng(3); d = 12
    X = rng.standard_normal((3000, d)) * np.linspace(2, .3, d); Q = rng.standard_normal((800, d)) @ rng.standard_normal((d, d)) * .4
    Sx = second_moment(X); deltas = np.array([1.0, .36, .12, .035, .0095, .0025, 6e-4, 1.5e-4, 4e-5])
    out = []
    for alpha in (1.0, 7.0):
        Qa = Q * alpha; S = second_moment(Qa); r0, _ = rho_split_half(Qa, 3, 0)
        W, G, sv = jfit(Sx, S); a = qdiag(G, S)
        bits, _ = robust_bits_fp(G, a, sv, 3.0 * r0, 2 * d, deltas, iters=3)
        fp = robust_basis_fp(Sx, S, 3.0 * r0, 2 * d, deltas, iters=2)
        out.append((r0, np.asarray(bits), np.asarray(fp["bits_both"]), np.trace(S)))
    (r1, b1, f1, t1), (r7, b7, f7, t7) = out
    assert abs(r7 / r1 - 49.0) < 1e-6 * 49 and abs(r7 / t7 - r1 / t1) < 1e-9
    assert np.array_equal(b1, b7) and np.array_equal(f1, f7)


def _cell():
    from experiments.vector_search.sa_runs.directions import Ctx
    from experiments.vector_search.sa_runs import dirs_dr as dr
    C = Ctx("synth:d=16,n=4000", 0); C.tag = "test_dr"
    lv = (("rot45", "rot", 45), ("scale1", "scale", 1.0), ("lr_low0.5", "lr_low", .5))
    P, oracle = dr.syn_setup(C, lv, "DR01")
    m, Ql = dr.syn_logs(C, (1000,))[0]
    base = dict(dr="DR01", B=2, log_size=m, quick=0)
    Shat, rho0, lw = dr.log_stats(C, Ql, base)
    cell = dr.Cell(C, P, 2, Shat, rho0, dict(base=dict(base, log_size_eff=len(Ql)), lw_lambda=lw), {}, True, oracle, dr.SYN_ALL)
    cell.run()
    return C, cell, dr


def test_dr01_cell_equal_bits_and_ranges():
    C, cell, dr = _cell()
    for key, r in cell.res.items():
        if key[0] != "iso": assert int(r["bits"].sum()) == 2 * C.d, key
    rows = C.rows
    arms = [r for r in rows if r.get("kind") == "arm"]; cons = [r for r in rows if r.get("kind") == "contrast"]
    assert arms and cons
    for r in arms:
        assert r["bits_total"] == 2 * C.d + (32 if r["family"] == "iso" else 0)
        for k, v in r.items():
            if k.startswith("r10_") or k in ("worst_r10", "avg_r10"): assert 0 <= v <= 1, (k, v)
            if isinstance(v, float): assert np.isfinite(v), (k, v)
    for r in cons:
        assert r["bits_total_a"] == r["bits_total_b"]
        assert r["worst_lo"] <= r["worst_hi"] and r["avg_lo"] <= r["avg_hi"]
    names = {r["arm"] for r in arms}
    for need in ("plugin", "lw", "x17_minimax", "val_shrink", "val_shrink_safe", "oracle", "drqp_both@val_worst", "drqp_bits@val_worst",
                 "drqp_basis@val_worst", "pca_drqp_bits@val_worst", "drqp_both@calib", "drqp_both@oracle_test", "plugin_grp",
                 dr.PRIMARY):
        assert need in names, need
    assert all(r["oracle"] == 1 for r in arms if r["arm"] in ("oracle", "drqp_both@oracle_test"))
    assert all(r["oracle"] == 0 for r in arms if r["arm"] not in ("oracle", "drqp_both@oracle_test"))
    # robust_term labels and the knob-0 alias to the plug-in
    assert all(r.get("robust_term") == "exact" for r in arms if r["family"].startswith(("drqp", "pca_drqp")) and r.get("knob"))
    pl = cell.res[("plugin", None)]
    assert np.array_equal(cell.res[("drqp_both", 0.0)]["out"]["rec"]["source"], pl["out"]["rec"]["source"])
    design = dict(seeds=(0,), Bs=(2,), log_sizes=(1000,))
    g = dr.gate_dr(rows, **design)                                     # no done row yet: a crashed session
    assert g["evaluable"] is False and ("done", C.data, 0, 2, 1000) in g["details"]["missing"]
    rows = rows + [dict(kind="done", dr="DR01", data=C.data, seed=0, Bs=[2], log_sizes=[1000], quick=0)]
    g = dr.gate_dr(rows, **design)
    assert set(g) == {"passed", "evaluable", "details"} and isinstance(g["passed"], bool) and g["evaluable"] is True, g["details"]["missing"]
    last_arm = max(i for i, r in enumerate(rows) if r.get("kind") == "arm")
    assert dr.gate_dr(rows[:last_arm] + rows[last_arm + 1:], **design)["evaluable"] is False      # one arm row lost
    assert dr.gate_dr(rows + [dict(kind="check", check="x", ok=0, quick=0, data=C.data, seed=0)], **design)["evaluable"] is False
    assert dr.gate_dr(rows, **dict(design, seeds=(0, 1)))["evaluable"] is False                    # a seed file missing


def _full(prim, seeds=(0, 1, 2), extra=None, quick=0, ba=None, dr_id="DR01", data="synth"):
    """A complete constructed row set (GATE_DESIGN[dr_id]): prim(seed, b) -> (worst_diff, avg_diff, oracle) for the primary."""
    from experiments.vector_search.sa_runs import dirs_dr as dr
    g = dr.GATE_DESIGN[dr_id]; arms = dr.expected_arms(g["fams"], g["full"]); doms = ["source", "rot30"]
    rows = []
    for sd in seeds:
        rows.append(dict(kind="problem", dr=dr_id, data=data, seed=sd, domains=doms, quick=quick))
        rows.append(dict(kind="done", dr=dr_id, data=data, seed=sd, Bs=list(g["Bs"]), log_sizes=list(g["log_sizes"]), quick=quick))
        for B in g["Bs"]:
            for m in g["log_sizes"]:
                c = dict(dr=dr_id, data=data, seed=sd, B=B, log_size=m, quick=quick)
                rows += [dict(c, kind="arm", arm=a, r10_source=.5, r10_rot30=.4, worst_r10=.4, avg_r10=.45) for a in arms]
                for a, b in dr.contrast_pairs():
                    if a not in arms or b not in arms: continue
                    wd, ad, orc = prim(sd, b) if a == dr.PRIMARY else (0.0, 0.0, 0)
                    rows.append(dict(c, kind="contrast", a=a, b=b, bits_total_a=(ba or 128) if a == dr.PRIMARY else 128, bits_total_b=128,
                                     worst_diff=wd, worst_se=.004, avg_diff=ad, avg_se=.004, oracle_a=orc, uses_target_a=orc))
    return rows + (extra or [])


def test_gate_logic():
    from experiments.vector_search.sa_runs.dirs_dr import gate_dr
    good = _full(lambda s, b: (.03 + .002 * s, -.004, 0))
    g = gate_dr(good); assert g["evaluable"] and g["passed"], g["details"]["missing"]
    g = gate_dr(_full(lambda s, b: (.03, -.02, 0))); assert g["evaluable"] and not g["passed"] and not g["details"]["cond_avg"]
    from experiments.vector_search.sa_runs.dirs_dr import PRIMARY
    no_lw = [r for r in good if not (r.get("kind") == "contrast" and r["b"] == "lw" and r["a"] == PRIMARY)]
    g = gate_dr(no_lw); assert not g["evaluable"] and not g["passed"]
    g = gate_dr([dict(r, quick=1) for r in good]); assert not g["evaluable"] and not g["passed"]
    g = gate_dr(_full(lambda s, b: (.03, 0, 0), ba=160)); assert not g["evaluable"]                  # unequal bits
    g = gate_dr(_full(lambda s, b: ((.03, -.03, .03)[s], 0, 0))); assert g["evaluable"] and not g["passed"]   # between-cell spread
    assert not gate_dr(_full(lambda s, b: (.03, 0, 1)))["details"]["cond_no_target"]
    # completeness: a crashed session (no done row / partial cells / skipped / failed check) is never evaluable
    assert not gate_dr([r for r in good if not (r["kind"] == "done" and r["seed"] == 2)])["evaluable"]
    part = [r for r in good if not (r["seed"] == 1 and r.get("B") == 3 and r.get("log_size") == 10000 and r["kind"] == "arm")]
    assert not gate_dr(part)["evaluable"]
    assert not gate_dr([r for r in good if r["seed"] != 2])["evaluable"]                            # seed file missing
    assert not gate_dr(good + [dict(kind="skipped", dr="DR01", data="synth", seed=0, B=3, log_size=100)])["evaluable"]
    assert not gate_dr(good + [dict(kind="check", check="equal_bits", ok=0, data="synth", seed=0)])["evaluable"]
    bad_val = [dict(r, r10_rot30=float("nan")) if r["kind"] == "arm" and r["arm"] == "plugin" and r["seed"] == 0 else r for r in good]
    assert not gate_dr(bad_val)["evaluable"]


def test_gate_multi_and_split_files():
    """W1 gate on DR11 + DR12 rows (gates_r5 calls gate_dr(rows) without dr), and rows merged from split job files whose
    tags differ only by a split suffix (gates_r5.result_files keeps the newest file per basename)."""
    import json
    from experiments.vector_search.sa_runs.dirs_dr import gate_dr
    from experiments.vector_search.sa_runs import gates_r5
    good = lambda s, b: (.03, -.004, 0)
    rows = [r for d in ("t2i", "dbp") for x in ("DR11", "DR12") for r in _full(good, (0,), dr_id=x, data=d)]
    g = gate_dr(rows); assert g["evaluable"] and g["passed"] and g["details"]["gate"].startswith("W1"), g["details"]["missing"]
    assert not gate_dr([r for r in rows if r["data"] == "t2i"])["passed"]                          # one dataset only
    assert not gate_dr([r for r in rows if not (r["data"] == "dbp" and r["dr"] == "DR12")])["evaluable"]   # split missing
    assert not gate_dr([r for r in rows if not (r.get("B") == 4 and r["kind"] == "arm")])["evaluable"]
    # split files: one file per (dr, data, B, log size) plus its own problem/done rows, as a DR_BS x DR_MS split job writes
    tmp = tempfile.mkdtemp(prefix="test_dr_split_")
    for d in ("t2i", "dbp"):
        for x in ("DR11", "DR12"):
            R = _full(good, (0,), dr_id=x, data=d)
            for B in (2, 3, 4):
                for m in (1000, 10000, 90000):
                    part = [dict(r, Bs=[B], log_sizes=[m]) if r["kind"] == "done" else r for r in R
                            if r["kind"] in ("problem", "done") or (r["B"] == B and r["log_size"] == m)]
                    os.makedirs(f"{tmp}/{d}{x}{B}{m}", exist_ok=True)
                    json.dump(part, open(f"{tmp}/{d}{x}{B}{m}/dir_{x}_{d}_s0_DR_BS{B}_DR_MS{m}.json", "w"))
    files = gates_r5.result_files(f"{tmp}/**/dir_*.json")
    assert len(files) == 2 * 2 * 9
    g = gate_dr(gates_r5.rows_for(files, ("DR1",))); assert g["evaluable"] and g["passed"], g["details"]["missing"]
    # without the suffix the basenames collide and only one split survives: not evaluable (the bug the suffix fixes)
    for f in list(files.values())[:2]:
        os.rename(f, os.path.join(os.path.dirname(f), "dir_DR11_t2i_s0.json"))
    assert not gate_dr(gates_r5.rows_for(gates_r5.result_files(f"{tmp}/**/dir_*.json"), ("DR1",)))["evaluable"]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print(k, "ok")
