import math, numpy as np, torch, sys
sys.path.insert(0, "/home/user/cq")
import cq

torch.manual_seed(0)
F64 = torch.float64


def rand_H(n, N=4000, seed=0, scale_spread=3.0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(N, n, generator=g, dtype=F64)
    A = A * torch.exp(scale_spread * torch.rand(n, generator=g, dtype=F64))  # heterogeneous channels
    A = A @ (torch.eye(n, dtype=F64) + 0.3 * torch.randn(n, n, generator=g, dtype=F64) / math.sqrt(n))
    return A.t() @ A / N


def ref_gptq(W, H, bits, groupsize, percdamp=0.01, blocksize=128):
    """Line-by-line port of IST-DASLab gptq.py fasterquant (act_order=False, static_groups=False), fp64."""
    W = W.clone().to(F64)
    H = H.clone().to(F64)
    n = W.shape[1]
    maxq = 2 ** bits - 1
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    Q = torch.zeros_like(W)
    damp = percdamp * torch.mean(torch.diag(H))
    H[range(n), range(n)] += damp
    H = torch.linalg.cholesky(H)
    H = torch.cholesky_inverse(H)
    H = torch.linalg.cholesky(H, upper=True)
    Hinv = H
    scale, zero = cq.minmax_params(W, maxq, False)
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            w = W1[:, i]
            d = Hinv1[i, i]
            if groupsize != -1 and (i1 + i) % groupsize == 0:
                scale, zero = cq.minmax_params(W[:, (i1 + i):(i1 + i + groupsize)], maxq, False)
            q = cq.qdq(w, scale, zero, maxq)
            Q1[:, i] = q
            err1 = (w - q) / d
            W1[:, i:] -= err1.unsqueeze(1).matmul(Hinv1[i, i:].unsqueeze(0))
            Err1[:, i] = err1
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1.matmul(Hinv[i1:i2, i2:])
    return Q


def test_gptq_matches_reference():
    m, n = 64, 512
    W = torch.randn(m, n, dtype=F64)
    H = rand_H(n)
    for b in (2, 3, 4):
        for g in (128, -1):
            Q, _ = cq.gptq(W, H, b, g)
            Qr = ref_gptq(W, H, b, g)
            assert torch.allclose(Q, Qr, atol=1e-10), (b, g, (Q - Qr).abs().max())


def test_proxy_identity():
    """sum_k colloss_k == tr(E Hd E^T) exactly (OBS/LDL decomposition)."""
    m, n = 48, 300
    W = torch.randn(m, n, dtype=F64)
    H = rand_H(n, seed=1)
    for b in (2, 3):
        Q, closs = cq.gptq(W, H, b, 128)
        Hd, _ = cq.prep_hessian(H, 0.01)
        lhs = float(closs.sum())
        rhs = cq.distortion(W, Q, Hd)
        assert abs(lhs - rhs) / rhs < 1e-9, (lhs, rhs)


def test_gptq_with_identity_H_equals_rtn():
    W = torch.randn(32, 256, dtype=F64)
    Q, _ = cq.gptq(W, torch.eye(256, dtype=F64), 3, 128, percdamp=0.0)
    assert torch.allclose(Q, cq.rtn(W, 3, 128))


def test_gptq_beats_rtn():
    W = torch.randn(64, 512, dtype=F64)
    H = rand_H(512, seed=2)
    # (at 2 bits with strongly heterogeneous H, GPTQ can lose to RTN: feedback overflows the group range;
    #  this is a property of the reference algorithm, checked to match it exactly above)
    for b in (3, 4):
        Q, _ = cq.gptq(W, H, b, 128)
        assert cq.distortion(W, Q, H) < cq.distortion(W, cq.rtn(W, b, 128), H)


def test_sic_d_is_conditional_variance():
    n = 40
    H = rand_H(n, seed=3)
    Hd, _ = cq.prep_hessian(H, 0.0)
    U = cq.hinv_upper(Hd)
    d = 1 / torch.diag(U) ** 2
    for k in (0, 7, n - 2, n - 1):
        S = Hd[k:, k:]
        cv = S[0, 0] - (S[0, 1:] @ torch.linalg.solve(S[1:, 1:], S[1:, 0]) if S.shape[0] > 1 else 0)
        assert abs(float(cv - d[k])) / float(d[k]) < 1e-9
    # product of d = det
    assert abs(float(torch.log(d).sum() - torch.logdet(Hd))) < 1e-8


def test_klt_sic_same_gm():
    W = torch.randn(30, 64, dtype=F64) * torch.exp(torch.randn(64, dtype=F64))
    H = rand_H(64, seed=4)
    Hd, _ = cq.prep_hessian(H, 0.01)
    s, d, sig2 = cq.sic_spectrum(W, Hd)
    ev = cq.klt_spectrum(sig2, Hd)
    assert abs(np.log(s).sum() - np.log(ev).sum()) < 1e-7
    st_s, st_e = cq.spectrum_stats(s), cq.spectrum_stats(ev)
    assert abs(st_s["log2_gm"] - st_e["log2_gm"]) < 1e-9


def test_waterfilling():
    rng = np.random.default_rng(0)
    v = np.exp(rng.normal(size=500) * 2)
    for R in (0.3, 1.0, 2.0, 5.0, 12.0):
        th = cq.wf_theta(v, R)
        assert abs(cq.wf_rate(v, th) - R) < 1e-9
        d_wf = cq.wf_dist(v, th)
        d_un = v.mean() * 2 ** (-2 * R)
        assert d_wf <= d_un * (1 + 1e-12)
    st = cq.spectrum_stats(v, rates=(40.0,))
    # high rate: gap == 1/2 log2(AM/GM)
    assert abs(st["gap_bits@40"] - st["amgm_bits"]) < 1e-9
    # R_crit: at R = R_crit exactly the smallest component sits at the water level
    th = cq.wf_theta(v, st["R_crit"])
    assert abs(th / v.min() - 1) < 1e-9
    assert st["zero_frac@40"] == 0.0


def test_rotation_function_preserving():
    n = 128
    Qr = cq.haar_orthogonal(n, 0)
    assert torch.allclose(Qr @ Qr.t(), torch.eye(n, dtype=F64), atol=1e-12)
    W = torch.randn(16, n, dtype=F64)
    x = torch.randn(n, dtype=F64)
    assert torch.allclose((W @ Qr.t()) @ (Qr @ x), W @ x)
    H = rand_H(n, seed=5)
    # output energy invariant
    Wr, Hr = W @ Qr.t(), Qr @ H @ Qr.t()
    assert abs(cq.output_energy(Wr, Hr) - cq.output_energy(W, H)) / cq.output_energy(W, H) < 1e-10


def test_dead_columns():
    n = 64
    H = rand_H(n, seed=6)
    H[5, :] = 0
    H[:, 5] = 0
    W = torch.randn(8, n, dtype=F64)
    Q, closs = cq.gptq(W, H, 3, 32)
    assert torch.all(Q[:, 5] == 0)
    Qr = ref_gptq(W, H, 3, 32, blocksize=32)  # ref is up to date at group starts only when block==group
    assert torch.allclose(Q, Qr, atol=1e-10)




def test_gbits_uniform_equals_gptq():
    W = torch.randn(32, 384, dtype=F64)
    H = rand_H(384, seed=7)
    Q1, l1 = cq.gptq(W, H, 3, 128)
    Q2, l2 = cq.gptq(W, H, 8, 128, gbits=[3, 3, 3])
    assert torch.allclose(Q1, Q2) and torch.allclose(l1, l2)


def test_tier0_drops_and_proxy_identity():
    W = torch.randn(32, 384, dtype=F64)
    H = rand_H(384, seed=8)
    Q, cl = cq.gptq(W, H, 8, 128, gbits=[4, 0, 2])
    assert torch.all(Q[:, 128:256] == 0)
    Hd, _ = cq.prep_hessian(H, 0.01)
    assert abs(float(cl.sum()) - cq.distortion(W, Q, Hd)) / float(cl.sum()) < 1e-9


def test_allocator_budget():
    rng = np.random.default_rng(0)
    ng, g, n = 24, 128, 24 * 128
    tiers = [0, 2, 4, 8]
    base = np.exp(rng.normal(size=ng) * 2)
    cost = np.array([[bv * (1.0 if b == 0 else 1.5 * 2.0 ** (-2 * b)) for b in tiers] for bv in base])
    for R in (1.0, 2.141, 2.5, 3.0, 4.2):
        gb = cq.allocate_tiers(cost, tiers, g, n, R)
        eb = cq.eff_bits_of(gb, g, n)
        assert eb <= R + 1e-9, (R, eb)
        assert eb >= R - (8 * g + 24) / n - 1e-9  # within one upgrade of budget
    # larger variance groups never get fewer bits than smaller ones (monotone costs)
    gb = cq.allocate_tiers(cost, tiers, g, n, 2.5)
    order = np.argsort(base)
    assert all(gb[order[i]] <= gb[order[i + 1]] for i in range(ng - 1))


def test_tiered_beats_uniform_on_heterogeneous_layer():
    torch.manual_seed(1)
    n = 1024
    W = torch.randn(64, n, dtype=F64) * torch.exp(1.5 * torch.randn(n, dtype=F64)).unsqueeze(0)
    H = rand_H(n, N=6000, seed=9)
    Qu, _ = cq.gptq(W, H, 2, 128)
    R = cq.eff_bits_of([2] * 8, 128, n)
    Qt, _, gb, fit = cq.tiered_quant(W, H, [0, 2, 4, 8], R, 128)
    assert cq.eff_bits_of(gb, 128, n) <= R + 1e-9
    assert cq.distortion(W, Qt, H) < cq.distortion(W, Qu, H), (gb,)


def test_gptq_x_default_matches_gptq():
    W = torch.randn(40, 384, dtype=F64)
    H = rand_H(384, seed=11)
    for b in (2, 3):
        Q1, l1 = cq.gptq(W, H, b, 128)
        Q2, l2, used, Wp, cm = cq.gptq_x(W, H, b, 128, record=True)
        assert torch.equal(Q1, Q2) and torch.allclose(l1, l2)
        # static params equal to those used reproduce the run exactly
        Q3, _ = cq.gptq_x(W, H, b, 128, static=used)
        assert torch.equal(Q1, Q3)
        # clamp record consistent: unclamped entries have |w'-q| <= scale/2
        sc = torch.stack([u[0] for u in used], 1).repeat_interleave(128, 1)
        err = (Wp - Q1).abs()
        assert torch.all(err[~cm] <= sc[~cm] / 2 + 1e-9)


def test_lut_uniform_levels_equal_int_grid_when_unclamped():
    # levels at k/maxq on [xmin, xmax] reproduce the INT grid wherever zero-point rounding is exact
    x = torch.randn(16, 128, dtype=F64)
    b = 2
    lv = np.arange(4) / 3.0
    Q, _ = cq.gptq_x(x, torch.eye(128, dtype=F64), b, 128, percdamp=0.0, levels=lv)
    xmin = torch.clamp(x.min(1).values, max=0); xmax = torch.clamp(x.max(1).values, min=0)
    ref = xmin.unsqueeze(1) + (xmax - xmin).unsqueeze(1) * torch.round((x - xmin.unsqueeze(1)) / (xmax - xmin).unsqueeze(1) * 3) / 3
    assert torch.allclose(Q, ref, atol=1e-12)


def test_lloyd_gaussian():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400000)
    for b, ref in ((1, 0.3634), (2, 0.1175), (3, 0.03454)):
        c = cq.lloyd_levels(x, 2 ** b, iters=300)
        t = 0.5 * (c[1:] + c[:-1])
        mse = np.mean((x - c[np.searchsorted(t, x)]) ** 2)
        assert abs(mse / ref - 1) < 0.01, (b, mse)


def test_mse_clip_not_worse_than_minmax_rtn():
    x = torch.randn(64, 128, dtype=F64) * torch.exp(torch.randn(64, 1, dtype=F64))
    for b in (2, 3):
        maxq = 2 ** b - 1
        s0, z0 = cq.minmax_params(x, maxq, False)
        s1, z1 = cq.mse_clip_params(x, maxq)
        e0 = ((cq.qdq(x, s0[:, None], z0[:, None], maxq) - x) ** 2).sum(1)
        e1 = ((cq.qdq(x, s1[:, None], z1[:, None], maxq) - x) ** 2).sum(1)
        assert torch.all(e1 <= e0 + 1e-12)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
