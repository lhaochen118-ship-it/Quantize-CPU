import json as _json
JOB = _json.loads('{"ncalib": 128, "seqlen": 2048, "percdamp": 0.01, "kind": "e2", "model": "unsloth/Llama-3.2-1B", "tokens": "tokens_llama3.npz", "method": "rtn", "bits": 4, "groupsize": 128, "rotation": "none", "eval_c4": 64, "outdir": "/kaggle/working"}')
# cq.py — layer-wise PTQ diagnostics for the Tiered-Waterfilling hypotheses (direction C).
# Self-contained: torch + transformers + numpy. Runs on CPU (Kaggle 4 vCPU / 32 GB) or locally.
#
# Jobs (JOB["kind"]):
#   "e1": FP model -> WikiText-2 PPL, per-layer input second moments H (fp64 accum),
#         spectral stats (SIC spectrum s_k, KLT spectrum, AM/GM, R_crit, waterfilling gaps) with/without
#         random orthogonal rotation, and per-layer RTN/GPTQ distortion at several bit-widths (non-sequential).
#   "e2": sequential GPTQ/RTN of the whole model at one (bits, groupsize, rotation) -> PPL + per-layer distortion.
#
# Conventions
#   H      = (1/N) sum_t x_t x_t^T over calibration tokens (uncentered second moment), fp64.
#   D(W^)  = tr((W - W^) H (W - W^)^T)       (true output MSE * rows, undamped H)
#   GPTQ   column order 0..n-1; column k is compensated on columns > k, so its error weight is
#          d_k = 1 / U_kk^2, U = chol(Hd^{-1}) upper, Hd = H + damp*I   (= Var(x_k | x_{k+1:}) under Hd).
#   s_k    = d_k * sigma_k^2,  sigma_k^2 = mean_i W_ik^2     ("SIC spectrum", effective variances)
#   KLT    = eig(diag(sigma) Hd diag(sigma))                 (IT water-filling spectrum; prod = prod s_k)
import os, sys, json, time, math, gc, hashlib, platform

import numpy as np
import torch

F64 = torch.float64


# ----------------------------------------------------------------------------- utils
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def set_threads(n):
    torch.set_num_threads(int(n))
    os.environ["OMP_NUM_THREADS"] = str(int(n))


def best_threads(dim=2048):
    """Pick torch thread count (Kaggle: 4 vCPU = 2 cores x HT; default torch uses 2)."""
    cands = sorted({1, 2, max(1, os.cpu_count() or 1)})
    a = torch.randn(dim, dim)
    best, bt = None, 1e9
    res = {}
    for n in cands:
        torch.set_num_threads(n)
        torch.mm(a, a)
        t = time.perf_counter()
        for _ in range(4):
            torch.mm(a, a)
        dt = time.perf_counter() - t
        res[n] = 4 * 2 * dim ** 3 / dt / 1e9
        if dt < bt:
            best, bt = n, dt
    set_threads(best)
    return best, res


# ----------------------------------------------------------------------------- water-filling math (numpy, fp64)
def wf_theta(v, R):
    """Reverse water-filling level theta for spectrum v (>0) at average rate R bits/component.
    Exact: with v sorted desc, k active comps, log2 theta = (sum_{i<=k} log2 v_i - 2 n R)/k."""
    v = np.sort(np.asarray(v, dtype=np.float64))[::-1]
    n = v.size
    if R <= 0:
        return v[0]
    lv = np.log2(v)
    cs = np.cumsum(lv)
    for k in range(1, n + 1):
        lt = (cs[k - 1] - 2.0 * n * R) / k
        lo = lv[k] if k < n else -np.inf
        if lt >= lo - 1e-12 and lt <= lv[k - 1] + 1e-12:
            return float(2.0 ** lt)
    raise RuntimeError("wf_theta: no solution")


def wf_rate(v, theta):
    v = np.asarray(v, dtype=np.float64)
    return float(np.mean(np.maximum(0.0, 0.5 * np.log2(v / theta))))


def wf_dist(v, theta):
    v = np.asarray(v, dtype=np.float64)
    return float(np.mean(np.minimum(v, theta)))


def spectrum_stats(v, rates=(1.0, 1.5, 2.0, 2.5, 3.0, 4.0), qs=(0.01, 0.05, 0.10)):
    """All quantities are per component (mean over n). Zero entries (dead columns) are excluded and counted."""
    v = np.asarray(v, dtype=np.float64)
    nz = int(np.sum(~(v > 0)))
    v = v[v > 0]
    n = v.size
    lv = np.log2(v)
    am = float(np.mean(v))
    gm_l2 = float(np.mean(lv))
    out = {
        "n": int(n), "n_zero": nz,
        "log2_am": math.log2(am), "log2_gm": gm_l2,
        "amgm_bits": 0.5 * (math.log2(am) - gm_l2),           # high-rate gap 1/2 log2(AM/GM)
        "R_crit": float(np.mean(0.5 * (lv - lv.min()))),        # strict: rate below which >=1 comp gets 0 bits
        "spread_bits_p99_p01": 0.5 * float(np.quantile(lv, 0.99) - np.quantile(lv, 0.01)),
    }
    srt = np.sort(v)
    for q in qs:
        th = srt[max(0, int(math.floor(q * n)) - 1)] if q * n >= 1 else srt[0]
        out[f"R_crit_q{int(round(q * 100)):02d}"] = wf_rate(v, th)
    for R in rates:
        th = wf_theta(v, R)
        d_wf = wf_dist(v, th)
        d_un = am * 2.0 ** (-2.0 * R)
        tag = f"{R:g}"
        out[f"gap_bits@{tag}"] = 0.5 * math.log2(d_un / d_wf)
        out[f"zero_frac@{tag}"] = float(np.mean(v <= th))
        out[f"log2_Dwf@{tag}"] = math.log2(d_wf)
    return out


# ----------------------------------------------------------------------------- quantizer + GPTQ
def minmax_params(x, maxq, sym):
    """Per-row asymmetric (or symmetric) min-max params, GPTQ reference convention (range includes 0)."""
    xmin = torch.clamp(x.min(dim=1).values, max=0)
    xmax = torch.clamp(x.max(dim=1).values, min=0)
    if sym:
        xmax = torch.maximum(xmin.abs(), xmax)
        xmin = torch.where(xmin < 0, -xmax, xmin)
    both0 = (xmin == 0) & (xmax == 0)
    xmin = torch.where(both0, torch.full_like(xmin, -1.0), xmin)
    xmax = torch.where(both0, torch.full_like(xmax, 1.0), xmax)
    scale = (xmax - xmin) / maxq
    if sym:
        zero = torch.full_like(scale, (maxq + 1) / 2)
    else:
        zero = torch.round(-xmin / scale)
    return scale, zero


def qdq(x, scale, zero, maxq):
    q = torch.clamp(torch.round(x / scale) + zero, 0, maxq)
    return scale * (q - zero)


def rtn(W, bits, groupsize, sym=False):
    W = W.to(F64)
    maxq = 2 ** bits - 1
    m, n = W.shape
    Q = torch.empty_like(W)
    g = n if groupsize in (-1, 0, None) else groupsize
    for j in range(0, n, g):
        blk = W[:, j:j + g]
        s, z = minmax_params(blk, maxq, sym)
        Q[:, j:j + g] = qdq(blk, s.unsqueeze(1), z.unsqueeze(1), maxq)
    return Q


def prep_hessian(H, percdamp):
    """Returns (Hd, dead mask). Dead columns (H_ii == 0) get H_ii = 1 (GPTQ reference)."""
    H = H.to(F64).clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    damp = percdamp * torch.mean(torch.diag(H))
    H.diagonal().add_(damp)
    return H, dead


def hinv_upper(Hd):
    """U = chol(Hd^{-1}) upper (GPTQ)."""
    L = torch.linalg.cholesky(Hd)
    Hi = torch.cholesky_inverse(L)
    return torch.linalg.cholesky(Hi, upper=True)


def gptq(W, H, bits, groupsize=128, sym=False, percdamp=0.01, blocksize=128, U=None, gbits=None):
    """GPTQ (Frantar et al. 2022) with lazy batch updates, natural column order, fp64.
    Group params are computed at each group start from the *current* (feedback-updated) weights.
    Returns (Q, col_loss) with col_loss[k] = sum_i (w'_ik - q_ik)^2 / U_kk^2 (exact proxy decomposition)."""
    W = W.to(F64).clone()
    m, n = W.shape
    maxq = 2 ** bits - 1
    Hd, dead = prep_hessian(H, percdamp)
    W[:, dead] = 0
    if U is None:
        U = hinv_upper(Hd)
    g = n if groupsize in (-1, 0, None) else groupsize
    if g < n:
        blocksize = max(blocksize, g)
        blocksize = (blocksize // g) * g  # groups never straddle blocks
    Q = torch.zeros_like(W)
    loss = torch.zeros(n, dtype=F64)
    scale = zero = None
    if g >= n:
        scale, zero = minmax_params(W, maxq, sym)
    if gbits is not None:  # per-group tier: 0 = column dropped (q = 0) with error feedback (OBS-style)
        assert g < n and len(gbits) == (n + g - 1) // g
    curq = maxq
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if g < n and col % g == 0:
                if gbits is not None:
                    curq = 2 ** int(gbits[col // g]) - 1
                if curq > 0:
                    scale, zero = minmax_params(W1[:, i:i + g], curq, sym)
            w = W1[:, i]
            d = U1[i, i]
            q = qdq(w, scale, zero, curq) if curq > 0 else torch.zeros_like(w)
            Q[:, col] = q
            e = (w - q) / d
            loss[col] = torch.dot(w - q, w - q) / (d * d)
            W1[:, i:].addr_(e, U1[i, i:], alpha=-1.0)
            Err1[:, i] = e
        W[:, i2:].addmm_(Err1, U[i1:i2, i2:], alpha=-1.0)
    return Q, loss


# ----------------------------------------------------------------------------- E4: operational-loss decomposition
GAUSS_LLOYD = {1: 0.3634, 2: 0.1175, 3: 0.03454, 4: 0.009497}  # Lloyd-Max MSE for N(0,1) (Max 1960)


def lloyd_levels(x, L, iters=60):
    """1-D Lloyd-Max (k-means) levels for samples x (numpy, fp64), init at quantiles."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    c = np.quantile(x, (np.arange(L) + 0.5) / L)
    for _ in range(iters):
        t = 0.5 * (c[1:] + c[:-1])
        idx = np.searchsorted(t, x)
        s = np.bincount(idx, weights=x, minlength=L)
        n = np.bincount(idx, minlength=L)
        cn = np.where(n > 0, s / np.maximum(n, 1), c)
        if np.allclose(cn, c, rtol=0, atol=1e-12):
            break
        c = cn
    return np.sort(c)


def mse_clip_params(x, maxq, grid=40, maxshrink=0.75):
    """Per-row asym min-max params with the shrink factor (1 .. 1-maxshrink) minimizing per-row squared error."""
    xmin0 = torch.clamp(x.min(dim=1).values, max=0)
    xmax0 = torch.clamp(x.max(dim=1).values, min=0)
    best = torch.full((x.shape[0],), float("inf"), dtype=x.dtype)
    bs = bz = None
    for i in range(grid + 1):
        p = 1 - maxshrink * i / grid
        xmin, xmax = p * xmin0, p * xmax0
        both0 = (xmin == 0) & (xmax == 0)
        xmin = torch.where(both0, torch.full_like(xmin, -1.0), xmin)
        xmax = torch.where(both0, torch.full_like(xmax, 1.0), xmax)
        sc = (xmax - xmin) / maxq
        z = torch.round(-xmin / sc)
        err = ((qdq(x, sc.unsqueeze(1), z.unsqueeze(1), maxq) - x) ** 2).sum(1)
        if bs is None:
            bs, bz, best = sc.clone(), z.clone(), err
        else:
            m = err < best
            bs = torch.where(m, sc, bs)
            bz = torch.where(m, z, bz)
            best = torch.where(m, err, best)
    return bs, bz


def gptq_x(W, H, bits, g=128, percdamp=0.01, U=None, clip="minmax", levels=None, static=None, record=False):
    """GPTQ variant for the c_Q decomposition (natural order, groups aligned to blocks, fp64).
    clip:   'minmax' (reference) | 'mse' (per-row shrink search on the current, feedback-updated group)
    levels: None (uniform INT grid) or sorted normalized levels in [0,1] (LUT grid: w = xmin + (xmax-xmin)*c)
    static: optional list of (scale, zero) or (xmin, xmax) per group, used instead of computing at group start
    record: also return per-group params actually used, the matrix of feedback-updated weights W' (pre-quant),
            and the clamp mask (entries outside the grid range).
    With defaults this is bit-identical to gptq()."""
    W = W.to(F64).clone()
    m, n = W.shape
    maxq = 2 ** bits - 1
    Hd, dead = prep_hessian(H, percdamp)
    W[:, dead] = 0
    if U is None:
        U = hinv_upper(Hd)
    blocksize = max(128, g) // g * g
    Q = torch.zeros_like(W)
    loss = torch.zeros(n, dtype=F64)
    Wp = torch.zeros_like(W) if record else None
    clamp = torch.zeros(m, n, dtype=torch.bool) if record else None
    used = []
    lv = None if levels is None else torch.as_tensor(levels, dtype=F64)
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % g == 0:
                blk = W1[:, i:i + g]
                if static is not None:
                    pa, pb = static[col // g]
                elif lv is not None:
                    pa = torch.clamp(blk.min(1).values, max=0)
                    pb = torch.clamp(blk.max(1).values, min=0)
                elif clip == "mse":
                    pa, pb = mse_clip_params(blk, maxq)
                else:
                    pa, pb = minmax_params(blk, maxq, False)
                used.append((pa.clone(), pb.clone()))
            w = W1[:, i]
            d = U1[i, i]
            if lv is not None:  # pa = xmin, pb = xmax
                rng = torch.clamp(pb - pa, min=1e-30)
                u = (w - pa) / rng
                if record:
                    clamp[:, col] = (u < 0) | (u > 1)
                t = 0.5 * (lv[1:] + lv[:-1])
                q = pa + rng * lv[torch.searchsorted(t, u.contiguous())]
            else:
                if record:
                    r = torch.round(w / pa) + pb
                    clamp[:, col] = (r < 0) | (r > maxq)
                q = qdq(w, pa, pb, maxq)
            if record:
                Wp[:, col] = w
            Q[:, col] = q
            e = (w - q) / d
            loss[col] = torch.dot(w - q, w - q) / (d * d)
            W1[:, i:].addr_(e, U1[i, i:], alpha=-1.0)
            Err1[:, i] = e
        W[:, i2:].addmm_(Err1, U[i1:i2, i2:], alpha=-1.0)
    if record:
        return Q, loss, used, Wp, clamp
    return Q, loss


def static_from_Wp(Wp, bits, g, clip="minmax"):
    """Feedback-aware group params: computed from the feedback-updated weights of a previous pass."""
    maxq = 2 ** bits - 1
    out = []
    for j in range(0, Wp.shape[1], g):
        blk = Wp[:, j:j + g]
        out.append(mse_clip_params(blk, maxq) if clip == "mse" else minmax_params(blk, maxq, False))
    return out


def lut_levels_for(Wd, b, g, nsub=200000):
    """Per-layer Lloyd levels on row-group min-max normalized weights (shared by all groups of the layer)."""
    m, n = Wd.shape
    assert n % g == 0
    Wg = Wd.reshape(m, -1, g)
    mn = torch.clamp(Wg.min(2).values, max=0)
    mx = torch.clamp(Wg.max(2).values, min=0)
    u = ((Wg - mn.unsqueeze(2)) / torch.clamp(mx - mn, min=1e-30).unsqueeze(2)).reshape(-1)
    sub = u[torch.randperm(u.numel(), generator=torch.Generator().manual_seed(0))[:nsub]].numpy()
    return lloyd_levels(sub, 2 ** b)


def analyze_cq(W, H, cfg):
    """Decompose the operational loss of fixed-rate GPTQ (per linear, non-sequential)."""
    rows, arrs = [], {}
    g = cfg.get("groupsize", 128)
    for rot in cfg["rotations"]:
        if rot == "none":
            Wr, Hr = W.to(F64), H
        else:
            Qr = haar_orthogonal(W.shape[1], seed=int(rot.split(":")[1]) if ":" in rot else 0)
            Wr = W.to(F64) @ Qr.t()
            Hr = Qr @ H @ Qr.t()
            Hr = 0.5 * (Hr + Hr.t())
        m, n = Wr.shape
        Hd, dead = prep_hessian(Hr, cfg["percdamp"])
        U = hinv_upper(Hd)
        Wd = Wr.clone()
        Wd[:, dead] = 0
        s, d, sig2 = sic_spectrum(Wd, Hd, U)
        st = {"rot": rot, "m": int(m), "n": int(n), "tr_WHW": output_energy(Wr, Hr), "sum_s": float(s.sum())}
        # feedback gain per column: G_k = sum_{j<k} (U_jk / U_jj)^2 (variance multiplier of injected errors)
        Ud = torch.diag(U)
        Gk = ((U / Ud.unsqueeze(1)) ** 2).sum(0) - 1.0
        st["fb_gain_median"] = float(Gk.median())
        st["fb_gain_p90"] = float(torch.quantile(Gk, 0.9))
        # normalized weights for Lloyd codebooks: per row-group min-max to [0,1] of the original weights
        for b in cfg["bits"]:
            maxq = 2 ** b - 1
            ideal = m * float(s.sum()) * 2.0 ** (-2 * b)
            st[f"b{b}_ideal_gauss_rd"] = ideal / st["tr_WHW"]
            st[f"b{b}_ideal_lloyd"] = m * float(s.sum()) * GAUSS_LLOYD[b] / st["tr_WHW"]
            Q0, l0, used, Wp, cm = gptq_x(Wr, Hr, b, g, cfg["percdamp"], U=U, record=True)
            st[f"b{b}_minmax_relD"] = distortion(Wr, Q0, Hr) / st["tr_WHW"]
            st[f"b{b}_minmax_clamp"] = float(cm.double().mean())
            pos = cm.double().mean(0).reshape(-1, g).mean(0) if n % g == 0 else None
            if pos is not None:
                arrs[f"{rot}/b{b}_clamp_by_pos"] = pos.numpy().astype(np.float32)
            infl = (Wp ** 2).mean(0) / torch.clamp((Wd ** 2).mean(0), min=1e-30)
            st[f"b{b}_inflation_median"] = float(infl.median())
            st[f"b{b}_inflation_p90"] = float(torch.quantile(infl, 0.9))
            # RTN references
            st[f"b{b}_rtn_minmax_relD"] = distortion(Wr, rtn(Wr, b, g), Hr) / st["tr_WHW"]
            # MSE clipping at group start (standard 'mse' option)
            Q1, _ = gptq_x(Wr, Hr, b, g, cfg["percdamp"], U=U, clip="mse")
            st[f"b{b}_mseclip_relD"] = distortion(Wr, Q1, Hr) / st["tr_WHW"]
            # feedback-aware static params (2 passes) from the updated weights W'
            stat = static_from_Wp(Wp, b, g, "minmax")
            Q2, _, _, Wp2, cm2 = gptq_x(Wr, Hr, b, g, cfg["percdamp"], U=U, static=stat, record=True)
            st[f"b{b}_fbaware_minmax_relD"] = distortion(Wr, Q2, Hr) / st["tr_WHW"]
            st[f"b{b}_fbaware_minmax_clamp"] = float(cm2.double().mean())
            stat = static_from_Wp(Wp, b, g, "mse")
            Q3, _ = gptq_x(Wr, Hr, b, g, cfg["percdamp"], U=U, static=stat)
            st[f"b{b}_fbaware_mse_relD"] = distortion(Wr, Q3, Hr) / st["tr_WHW"]
            # LUT grid: Lloyd levels fitted on min-max normalized original weights of this layer
            if cfg.get("lut", True):
                if n % g == 0:
                    lv = lut_levels_for(Wd, b, g)
                    Q4, _ = gptq_x(Wr, Hr, b, g, cfg["percdamp"], U=U, levels=lv)
                    st[f"b{b}_lut_relD"] = distortion(Wr, Q4, Hr) / st["tr_WHW"]
                    arrs[f"{rot}/b{b}_lut_levels"] = lv.astype(np.float32)
        rows.append(st)
    return rows, arrs


def tier_bits_cost(b, g):
    """Stored bits per row for one group of g columns at tier b (b-bit codes + fp16 scale + b-bit zero)."""
    return 0.0 if b == 0 else g * b + 16 + b


def allocate_tiers(cost, tiers, g, n, target_bits):
    """Greedy convex-hull multiple-choice knapsack. cost[j][t] = distortion of group j at tiers[t].
    Start every group at the lowest tier, repeatedly take the upgrade with the best distortion decrease per bit
    (along each group's lower convex hull) until the per-weight budget target_bits is met. Returns tier per group."""
    import heapq
    ng = len(cost)
    sizes = [min(g, n - j * g) for j in range(ng)]
    hulls = []
    for j in range(ng):
        pts = sorted({(tier_bits_cost(b, sizes[j]), float(cost[j][t]), b) for t, b in enumerate(tiers)})
        h = []
        for p in pts:  # lower convex hull, distortion decreasing in bits
            if h and p[1] >= h[-1][1]:
                continue
            while len(h) >= 2 and (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) >= (p[1] - h[-2][1]) * (h[-1][0] - h[-2][0]):
                h.pop()
            h.append(p)
        hulls.append(h)
    pos = [0] * ng
    budget = target_bits * n - sum(hulls[j][0][0] for j in range(ng))
    heap = []
    for j in range(ng):
        if len(hulls[j]) > 1:
            a, b_ = hulls[j][0], hulls[j][1]
            heapq.heappush(heap, (-(a[1] - b_[1]) / (b_[0] - a[0]), j))
    while heap:
        _, j = heapq.heappop(heap)
        a, b_ = hulls[j][pos[j]], hulls[j][pos[j] + 1]
        if b_[0] - a[0] > budget + 1e-9:
            continue  # cannot afford; try cheaper upgrades of other groups
        budget -= b_[0] - a[0]
        pos[j] += 1
        if pos[j] + 1 < len(hulls[j]):
            a, b_ = hulls[j][pos[j]], hulls[j][pos[j] + 1]
            heapq.heappush(heap, (-(a[1] - b_[1]) / (b_[0] - a[0]), j))
    return [hulls[j][pos[j]][2] for j in range(ng)]


def eff_bits_of(gbits, g, n):
    return sum(tier_bits_cost(b, min(g, n - j * g)) for j, b in enumerate(gbits)) / n


def tiered_quant(W, H, tiers, target_bits, g=128, percdamp=0.01, alloc="meas", U=None, unif_cl=None):
    """Tiered GPTQ for one layer (natural column order, tier per aligned group of g columns).
    alloc='meas': group costs from uniform GPTQ runs at each tier (per-group sum of exact column losses);
    alloc='model': cost_j(b) = c(b) * 2^-2b * m * sum_{k in j} s_k with layer-level c(b) fitted from those runs.
    Tier 0 cost is m * sum s_k (column dropped, feedback-compensated, first-order)."""
    W = W.to(F64)
    m, n = W.shape
    Hd, dead = prep_hessian(H, percdamp)
    if U is None:
        U = hinv_upper(Hd)
    Wd = W.clone()
    Wd[:, dead] = 0
    s, _, _ = sic_spectrum(Wd, Hd, U)
    ng = (n + g - 1) // g
    gs = np.array([s[j * g:(j + 1) * g].sum() for j in range(ng)]) * m
    cost = np.zeros((ng, len(tiers)))
    fit = {}
    for t, b in enumerate(tiers):
        if b == 0:
            cost[:, t] = gs
            continue
        if unif_cl is not None and b in unif_cl:
            cl = unif_cl[b]
        else:
            _, cl = gptq(W, H, b, g, percdamp=percdamp, U=U)
            cl = cl.numpy()
            if unif_cl is not None:
                unif_cl[b] = cl
        meas = np.array([cl[j * g:(j + 1) * g].sum() for j in range(ng)])
        fit[b] = float(meas.sum() / (gs.sum() * 2.0 ** (-2 * b)))
        cost[:, t] = meas if alloc == "meas" else fit[b] * 2.0 ** (-2 * b) * gs
    gb = allocate_tiers(cost, tiers, g, n, target_bits)
    Q, cl = gptq(W, H, max(b for b in tiers), g, percdamp=percdamp, U=U, gbits=gb)
    return Q, cl, gb, fit


def distortion(W, Q, H):
    E = (W.to(F64) - Q.to(F64))
    return float(torch.sum((E @ H) * E))


def output_energy(W, H):
    W = W.to(F64)
    return float(torch.sum((W @ H) * W))


def sic_spectrum(W, Hd, U=None):
    if U is None:
        U = hinv_upper(Hd)
    d = 1.0 / torch.diag(U) ** 2
    sig2 = torch.mean(W.to(F64) ** 2, dim=0)
    return (d * sig2).numpy(), d.numpy(), sig2.numpy()


def klt_spectrum(sig2, Hd):
    s = torch.sqrt(torch.as_tensor(sig2, dtype=F64))
    M = (s[:, None] * Hd) * s[None, :]
    ev = torch.linalg.eigvalsh(M).numpy()
    return np.clip(ev, 0, None)


_ROT = {}


def haar_orthogonal(n, seed=0):
    """Haar-distributed random orthogonal matrix (Mezzadri sign fix), cached per (n, seed)."""
    key = (n, seed)
    if key not in _ROT:
        g = torch.Generator().manual_seed(1_000_003 * seed + n)
        A = torch.randn(n, n, generator=g, dtype=F64)
        Qm, R = torch.linalg.qr(A)
        Qm = Qm * torch.sign(torch.diag(R)).unsqueeze(0)
        _ROT[key] = Qm
    return _ROT[key]


# ----------------------------------------------------------------------------- data
def load_tokens(path):
    d = np.load(path)
    return {k: torch.from_numpy(d[k].astype(np.int64)) for k in d.files}


def build_tokens(tok, seqlen=2048, ncalib=128, nc4val=256, seed=0, c4_train=None, c4_val=None):
    """WikiText-2 test (GPTQ convention: '\\n\\n'.join), C4 calibration windows (GPTQ get_c4 convention)."""
    import random, gzip
    from datasets import load_dataset
    out = {}
    te = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(te["text"]), return_tensors="np").input_ids[0]
    out["wikitext2_test"] = ids.astype(np.int32)

    def read_jsonl_gz(p):
        with gzip.open(p, "rt") as f:
            return [json.loads(l)["text"] for l in f]

    tr = read_jsonl_gz(c4_train)
    random.seed(seed)
    cal = []
    while len(cal) < ncalib:
        i = random.randint(0, len(tr) - 1)
        t = tok(tr[i], return_tensors="np").input_ids[0]
        if t.shape[0] <= seqlen:
            continue
        j = random.randint(0, t.shape[0] - seqlen - 1)
        cal.append(t[j:j + seqlen])
    out["c4_calib"] = np.stack(cal).astype(np.int32)
    va = read_jsonl_gz(c4_val)
    random.seed(seed)
    vv = []
    while len(vv) < nc4val:
        i = random.randint(0, len(va) - 1)
        t = tok(va[i], return_tensors="np").input_ids[0]
        if t.shape[0] <= seqlen:
            continue
        j = random.randint(0, t.shape[0] - seqlen - 1)
        vv.append(t[j:j + seqlen])
    out["c4_val"] = np.stack(vv).astype(np.int32)
    return out


# ----------------------------------------------------------------------------- model plumbing
def load_model(name, cache_dir=None):
    from transformers import AutoModelForCausalLM
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation="sdpa",
                                                     cache_dir=cache_dir)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32, attn_implementation="sdpa",
                                                     cache_dir=cache_dir)
    model.eval()
    model.config.use_cache = False
    return model


def decoder_layers(model):
    return model.model.layers


# linear groups sharing the same input (H computed once per group)
GROUPS = [("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
          ("self_attn.o_proj",),
          ("mlp.gate_proj", "mlp.up_proj"),
          ("mlp.down_proj",)]


def get_mod(root, dotted):
    m = root
    for p in dotted.split("."):
        m = getattr(m, p)
    return m


class _Stop(Exception):
    pass


@torch.inference_mode()
def capture_layer0_inputs(model, calib):
    """Run embeddings for all calibration sequences; capture layer-0 inputs and the shared kwargs."""
    layers = decoder_layers(model)
    store = {"h": [], "kw": None}
    orig = layers[0]

    class Catcher(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.attention_type = getattr(m, "attention_type", "full_attention")

        def forward(self, hidden_states, *args, **kwargs):
            store["h"].append(hidden_states.detach().clone())
            if store["kw"] is None:
                store["kw"] = (args, kwargs)
            raise _Stop

    layers[0] = Catcher(orig)
    try:
        for i in range(calib.shape[0]):
            try:
                model(calib[i:i + 1])
            except _Stop:
                pass
    finally:
        layers[0] = orig
    args, kw = store["kw"]
    kw = {k: v for k, v in kw.items() if k not in ("past_key_value", "past_key_values", "use_cache")}
    kw["use_cache"] = False
    return torch.cat(store["h"], 0), args, kw


def run_layer(layer, h, args, kw):
    out = layer(h, *args, **kw)
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.inference_mode()
def collect_block_H(layer, inps, args, kw):
    """Forward all sequences through one decoder layer, accumulating H for each linear group (fp32 per seq -> fp64).
    Returns (dict group_first_name -> H (fp64, normalized by #tokens), outputs)."""
    Hs, cnt, hooks = {}, {}, []
    for grp in GROUPS:
        name = grp[0]
        mod = get_mod(layer, name)

        def hook(_m, inp, _o, name=name):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            xtx = (x.t() @ x).to(F64)
            if name in Hs:
                Hs[name] += xtx
            else:
                Hs[name] = xtx
            cnt[name] = cnt.get(name, 0) + x.shape[0]

        hooks.append(mod.register_forward_hook(hook))
    outs = torch.empty_like(inps)
    try:
        for i in range(inps.shape[0]):
            outs[i:i + 1] = run_layer(layer, inps[i:i + 1], args, kw)
    finally:
        for hk in hooks:
            hk.remove()
    for k in Hs:
        Hs[k] /= cnt[k]
    return Hs, outs


@torch.inference_mode()
def forward_block(layer, inps, args, kw):
    outs = torch.empty_like(inps)
    for i in range(inps.shape[0]):
        outs[i:i + 1] = run_layer(layer, inps[i:i + 1], args, kw)
    return outs


@torch.inference_mode()
def ppl(model, ids, seqlen=2048, nmax=None, chunk=512, log_every=20):
    """Standard non-overlapping-window perplexity (GPTQ convention). NLL is computed from the final hidden
    states in token chunks (exact log-softmax, fp32) to avoid a full (seqlen x vocab) logits tensor."""
    ids = ids.reshape(-1)
    nseg = ids.numel() // seqlen
    if nmax:
        nseg = min(nseg, nmax)
    base = model.model
    head = model.lm_head
    tot, ntok = 0.0, 0
    t0 = time.time()
    for s in range(nseg):
        x = ids[s * seqlen:(s + 1) * seqlen].unsqueeze(0)
        hs = base(input_ids=x).last_hidden_state[0]
        tgt = x[0, 1:]
        hs = hs[:-1]
        for c in range(0, hs.shape[0], chunk):
            lg = head(hs[c:c + chunk]).float()
            tot += float(torch.nn.functional.cross_entropy(lg, tgt[c:c + chunk], reduction="sum"))
        ntok += tgt.numel()
        if log_every and (s + 1) % log_every == 0:
            log(f"  ppl seg {s + 1}/{nseg} running={math.exp(tot / ntok):.4f} ({(time.time() - t0) / (s + 1):.1f}s/seg)")
    return math.exp(tot / ntok), nseg, ntok


# ----------------------------------------------------------------------------- per-layer analysis
def analyze_linear(W, H, cfg):
    """Spectral statistics + non-sequential RTN/GPTQ distortion for one linear layer (both rotations).
    W: (m, n) fp32 weight; H: (n, n) fp64 second moment. Returns (row dict, arrays dict)."""
    rows, arrs = [], {}
    for rot in cfg["rotations"]:
        if rot == "none":
            Wr, Hr = W.to(F64), H
        else:
            Qr = haar_orthogonal(W.shape[1], seed=int(rot.split(":")[1]) if ":" in rot else 0)
            Wr = W.to(F64) @ Qr.t()
            Hr = Qr @ H @ Qr.t()
            Hr = 0.5 * (Hr + Hr.t())
        Hd, dead = prep_hessian(Hr, cfg["percdamp"])
        Wd = Wr.clone()
        Wd[:, dead] = 0
        U = hinv_upper(Hd)
        s, d, sig2 = sic_spectrum(Wd, Hd, U)
        ev = klt_spectrum(sig2, Hd)
        st = {"rot": rot, "m": int(W.shape[0]), "n_dead": int(dead.sum())}
        for k, v in spectrum_stats(s).items():
            st["sic_" + k] = v
        for k, v in spectrum_stats(ev).items():
            st["klt_" + k] = v
        st["tr_WHW"] = output_energy(Wr, Hr)
        arrs[f"{rot}/s"] = s.astype(np.float32)
        arrs[f"{rot}/d"] = d.astype(np.float32)
        arrs[f"{rot}/sig2"] = sig2.astype(np.float32)
        arrs[f"{rot}/klt"] = ev.astype(np.float32)
        for b in cfg["bits"]:
            for g in cfg["groupsizes"]:
                Qg, closs = gptq(Wr, Hr, b, g, sym=False, percdamp=cfg["percdamp"], U=U)
                st[f"gptq_b{b}_g{g}_relD"] = distortion(Wr, Qg, Hr) / st["tr_WHW"]
                st[f"gptq_b{b}_g{g}_relDproxy"] = float(closs.sum()) / st["tr_WHW"]
                arrs[f"{rot}/gptq_b{b}_g{g}_colloss"] = closs.numpy().astype(np.float32)
                Qr_ = rtn(Wr, b, g)
                st[f"rtn_b{b}_g{g}_relD"] = distortion(Wr, Qr_, Hr) / st["tr_WHW"]
        rows.append(st)
    return rows, arrs


def analyze_tiered(W, H, cfg):
    """Layer-level H-A3/H-A4 test: uniform GPTQ vs tiered GPTQ at matched effective bits (non-sequential)."""
    rows, arrs = [], {}
    g = cfg.get("groupsize", 128)
    for rot in cfg["rotations"]:
        if rot == "none":
            Wr, Hr = W.to(F64), H
        else:
            Qr = haar_orthogonal(W.shape[1], seed=int(rot.split(":")[1]) if ":" in rot else 0)
            Wr = W.to(F64) @ Qr.t()
            Hr = Qr @ H @ Qr.t()
            Hr = 0.5 * (Hr + Hr.t())
        n = Wr.shape[1]
        Hd, dead = prep_hessian(Hr, cfg["percdamp"])
        U = hinv_upper(Hd)
        Wd = Wr.clone()
        Wd[:, dead] = 0
        s, _, _ = sic_spectrum(Wd, Hd, U)
        st = {"rot": rot, "m": int(W.shape[0]), "n": int(n), "tr_WHW": output_energy(Wr, Hr)}
        for k, v in spectrum_stats(s, rates=(2.0, 3.0), qs=(0.05,)).items():
            st["sic_" + k] = v
        ucl = {}
        for b in cfg["bits"]:
            Qu, cl = gptq(Wr, Hr, b, g, percdamp=cfg["percdamp"], U=U)
            ucl[b] = cl.numpy()
            st[f"uni_b{b}_relD"] = distortion(Wr, Qu, Hr) / st["tr_WHW"]
            st[f"uni_b{b}_eff"] = eff_bits_of([b] * ((n + g - 1) // g), g, n)
        for ti, tiers in enumerate(cfg["tier_sets"]):
            for alloc in cfg["allocs"]:
                for R in cfg["targets"]:
                    Qt, _, gb, fit = tiered_quant(Wr, Hr, tiers, R, g, cfg["percdamp"], alloc, U=U, unif_cl=ucl)
                    key = f"tier{''.join(map(str, tiers))}_{alloc}_R{R:g}"
                    st[key + "_relD"] = distortion(Wr, Qt, Hr) / st["tr_WHW"]
                    st[key + "_eff"] = eff_bits_of(gb, g, n)
                    st[key + "_hist"] = {str(b): int(sum(1 for x in gb if x == b)) for b in tiers}
                    if alloc == "meas":
                        st[key + "_cfit"] = fit
                    arrs[f"{rot}/{key}"] = np.array(gb, dtype=np.int8)
        rows.append(st)
    return rows, arrs


# ----------------------------------------------------------------------------- jobs
def job_e1(J, model, toks, outdir):
    calib = toks["c4_calib"][:J["ncalib"], :J["seqlen"]]
    res = {"job": J, "env": env_info()}
    if J.get("eval_fp", True):
        t = time.time()
        p, nseg, ntok = ppl(model, toks["wikitext2_test"], J["seqlen"], J.get("eval_nmax"))
        res["fp_ppl_wikitext2"] = p
        res["fp_ppl_nseg"] = nseg
        res["t_ppl_s"] = time.time() - t
        log(f"FP PPL wikitext2 = {p:.4f} over {nseg} segs ({time.time() - t:.0f}s)")
        json.dump(res, open(os.path.join(outdir, "summary.json"), "w"), indent=1)
    t = time.time()
    inps, args, kw = capture_layer0_inputs(model, calib)
    log(f"captured layer-0 inputs {tuple(inps.shape)} ({time.time() - t:.0f}s)")
    layers = list(decoder_layers(model))[:J.get("max_layers")]
    rows_f = open(os.path.join(outdir, "layers.jsonl"), "a")
    hdir = os.path.join(outdir, "H") if J.get("save_H") else None
    if hdir:
        os.makedirs(hdir, exist_ok=True)
    t_fw = t_an = 0.0
    lo, hi = J.get("layer_range", [0, len(layers)])
    for li, layer in enumerate(layers):
        if li >= hi:
            break
        if li < lo:
            t = time.time()
            inps = forward_block(layer, inps, args, kw)
            t_fw += time.time() - t
            log(f"layer {li}: forward only ({t_fw:.0f}s cum)")
            continue
        t = time.time()
        Hs, outs = collect_block_H(layer, inps, args, kw)
        t_fw += time.time() - t
        t = time.time()
        arrs_all = {}
        for grp in GROUPS:
            H = Hs[grp[0]]
            if hdir:
                torch.save(H.float().clone(), os.path.join(hdir, f"L{li:02d}_{grp[0].split('.')[-1]}.pt"))
            for name in grp:
                W = get_mod(layer, name).weight.data
                rows, arrs = {"e3": analyze_tiered, "e4": analyze_cq}.get(J["kind"], analyze_linear)(W, H, J)
                for r in rows:
                    r.update({"layer": li, "name": name})
                    rows_f.write(json.dumps(r) + "\n")
                for k, v in arrs.items():
                    arrs_all[f"L{li:02d}/{name}/{k}"] = v
        rows_f.flush()
        np.savez_compressed(os.path.join(outdir, f"arrays_L{li:02d}.npz"), **arrs_all)
        t_an += time.time() - t
        log(f"layer {li}: H+fwd {t_fw:.0f}s cum, analysis {t_an:.0f}s cum")
        inps = outs
        del Hs
        gc.collect()
    rows_f.close()
    res["t_forward_H_s"] = t_fw
    res["t_analysis_s"] = t_an
    json.dump(res, open(os.path.join(outdir, "summary.json"), "w"), indent=1)


def job_e2(J, model, toks, outdir):
    """Sequential quantization (GPTQ reference protocol): block inputs come from the already-quantized prefix;
    H of every linear in the block is collected with the block still in FP, then all its linears are quantized,
    then block outputs are recomputed with the quantized block."""
    calib = toks["c4_calib"][:J["ncalib"], :J["seqlen"]]
    b, g, method, rot = J["bits"], J["groupsize"], J["method"], J["rotation"]
    res = {"job": J, "env": env_info()}
    layers = list(decoder_layers(model))[:J.get("max_layers")]
    rows_f = open(os.path.join(outdir, "layers.jsonl"), "a")
    t0 = time.time()
    tot_bits = [0.0, 0]
    if method == "fp":
        pass
    elif method == "rtn" and not J.get("measure_D", False):
        for layer in layers:
            for grp in GROUPS:
                for name in grp:
                    mod = get_mod(layer, name)
                    W = mod.weight.data
                    if rot != "none":
                        Qr = haar_orthogonal(W.shape[1], seed=int(rot.split(":")[1]) if ":" in rot else 0)
                        Q = rtn(W.to(F64) @ Qr.t(), b, g) @ Qr
                    else:
                        Q = rtn(W, b, g)
                    mod.weight.data.copy_(Q.to(W.dtype))
    else:
        inps, args, kw = capture_layer0_inputs(model, calib)
        log(f"captured layer-0 inputs {tuple(inps.shape)}")
        for li, layer in enumerate(layers):
            Hs, _ = collect_block_H(layer, inps, args, kw)
            for grp in GROUPS:
                H = Hs[grp[0]]
                for name in grp:
                    mod = get_mod(layer, name)
                    W = mod.weight.data
                    if rot != "none":
                        Qr = haar_orthogonal(W.shape[1], seed=int(rot.split(":")[1]) if ":" in rot else 0)
                        Wr = W.to(F64) @ Qr.t()
                        Hr = Qr @ H @ Qr.t()
                        Hr = 0.5 * (Hr + Hr.t())
                    else:
                        Qr, Wr, Hr = None, W.to(F64), H
                    Hd, dead = prep_hessian(Hr, J["percdamp"])
                    Wd = Wr.clone()
                    Wd[:, dead] = 0
                    U = hinv_upper(Hd)
                    s, _, _ = sic_spectrum(Wd, Hd, U)
                    st = {"layer": li, "name": name, "rot": rot}
                    for k, v in spectrum_stats(s, rates=(2.0, 3.0), qs=(0.05,)).items():
                        st["sic_" + k] = v
                    if method == "tiered":
                        Q, closs, gb, fit = tiered_quant(Wr, Hr, J["tiers"], J["target_bits"], g, J["percdamp"],
                                                         J.get("alloc", "meas"), U=U)
                        st["eff"] = eff_bits_of(gb, g, Wr.shape[1])
                        st["hist"] = {str(t): int(sum(1 for x in gb if x == t)) for t in J["tiers"]}
                        tot_bits[0] += st["eff"] * Wr.numel()
                        tot_bits[1] += Wr.numel()
                    elif method == "gptq":
                        Q, closs = gptq(Wr, Hr, b, g, sym=False, percdamp=J["percdamp"], U=U)
                    elif method == "gptq_mse":
                        Q, closs = gptq_x(Wr, Hr, b, g, J["percdamp"], U=U, clip="mse")
                    elif method == "gptq_lut":
                        Q, closs = gptq_x(Wr, Hr, b, g, J["percdamp"], U=U, levels=lut_levels_for(Wd, b, g))
                    else:
                        Q, closs = rtn(Wr, b, g), None
                    e = output_energy(Wr, Hr)
                    st["tr_WHW"] = e
                    st["relD"] = distortion(Wr, Q, Hr) / e
                    if closs is not None:
                        st["relDproxy"] = float(closs.sum()) / e
                    rows_f.write(json.dumps(st) + "\n")
                    Qw = Q @ Qr if Qr is not None else Q
                    mod.weight.data.copy_(Qw.to(W.dtype))
            rows_f.flush()
            inps = forward_block(layer, inps, args, kw)
            log(f"layer {li} quantized ({time.time() - t0:.0f}s)")
            del Hs
            gc.collect()
        del inps
    rows_f.close()
    res["t_quant_s"] = time.time() - t0
    t = time.time()
    p, nseg, ntok = ppl(model, toks["wikitext2_test"], J["seqlen"], J.get("eval_nmax"))
    res["ppl_wikitext2"] = p
    res["ppl_nseg"] = nseg
    res["t_ppl_s"] = time.time() - t
    if J.get("eval_c4", 0):
        p2, n2, _ = ppl(model, toks["c4_val"][:J["eval_c4"]], J["seqlen"])
        res["ppl_c4"] = p2
        res["ppl_c4_nseg"] = n2
    if method == "tiered":
        res["eff_bits_tiered"] = tot_bits[0] / max(1, tot_bits[1])
    res["eff_bits"] = res["eff_bits_tiered"] if method == "tiered" else 32.0 if method == "fp" else (b + (16 + b) / g if g and g > 0 else float(b))
    log(f"RESULT {J['model']} {method} b={b} g={g} rot={rot}: wikitext2 PPL {p:.4f}")
    json.dump(res, open(os.path.join(outdir, "summary.json"), "w"), indent=1)


def env_info():
    return {"python": platform.python_version(), "torch": torch.__version__,
            "threads": torch.get_num_threads(), "nproc": os.cpu_count(),
            "transformers": __import__("transformers").__version__}


def main(J):
    outdir = J.get("outdir", "/kaggle/working")
    os.makedirs(outdir, exist_ok=True)
    nt, bench = best_threads()
    log(f"threads={nt} gflops={bench}")
    torch.manual_seed(0)
    tp = J["tokens"]
    if not os.path.exists(tp):
        import glob
        hits = glob.glob(f"/kaggle/input/**/{os.path.basename(tp)}", recursive=True)
        assert hits, f"tokens file {tp} not found"
        tp = hits[0]
    toks = load_tokens(tp)
    log(f"tokens from {tp}")
    t = time.time()
    model = load_model(J["model"], J.get("cache_dir"))
    log(f"loaded {J['model']} ({time.time() - t:.0f}s)")
    {"e1": job_e1, "e3": job_e1, "e4": job_e1, "e2": job_e2}[J["kind"]](J, model, toks, outdir)
    open(os.path.join(outdir, "DONE"), "w").write("ok\n")
    log("DONE")


if __name__ == "__main__" and "JOB" in globals():
    main(JOB)  # noqa: F821
