"""MSRQ: margin-risk reweighted joint quantisation (PIPELINE_R5 §2.1), an IRLS around the joint_qaware solver.

Start: joint_qaware (basis W = joint_basis(Sx, Sq), reverse water-filling of a_i s_i, random rotation inside equal-bit
blocks). Iteration t = 1..T:
  1. pair variance v(q) = 2 q'^T C q' of the current code on the pair queries Qp (label-free: calibration queries with
     their exact top-L on X), at the MSE-optimal clip (kappa = 1; the clip multiplier kappa is chosen afterwards on
     Q_val for every arm alike). C = the error COVARIANCE (a common bias cancels in e_i - e_j) from
       vmodel='model':     the Gaussian per-coordinate model D_k of the code (diagonal; items as if random);
       vmodel='empirical': measured on a random item sample Xs (full matrix);
       vmodel='boundary':  measured on the exact top-L items of a subset of the calibration queries (Xb, groups of L),
                           centred per query (within_group_cov): the errors of the items that actually compete near the
                           top-K boundary, which on heavy-tailed data are far larger than those of random items
                           (clip overload, selection coupling);
  2. g_q = dR/dv(q) for R(q) = sum_pairs Phi(-m / sqrt v) (mode 'mean'), or g_q kept only on the ceil(alpha m) riskiest
     queries (mode 'cvar', the gradient of CVaR_alpha up to a constant);
  3. Sigma_w = sum g_q q q^T / sum g_q; S_mix = lam Sq + (1 - lam) Sigma_w tr(Sq) / tr(Sigma_w);
  4. rebuild basis + allocation from S_mix (same total bits, same rotation seed);
  5. safeguard (THEORY_R5 §4, remedy (a); the undamped IRLS can cycle and increase the risk 12-24x, Prop 4.4): the
     candidate S = S_cur + eta (S_mix - S_cur) is accepted only if the chain's criterion on the pair queries (mean risk
     for mode 'mean', CVaR_alpha of the per-query risk for 'cvar') strictly decreases, trying eta = 1, 1/2, 1/4; if no
     eta does, the chain stops. The accepted criterion values are therefore monotone along every chain.
Isolation arms (rule A4), all at exactly the same total bits:
  (a) 'bits': joint basis of Sq kept, bits re-allocated with the weights a_i^mix s_i of S_mix in that basis;
  (b) 'basis': basis of S_mix, the bit vector of the joint (Sq) solution kept (positionally: both bases are sorted by
      decreasing mu_i);
  (c) 'full': basis and allocation from S_mix.
With S_basis = S_alloc = Sq and the same seed, build_joint reproduces methods.build('joint_qaware') bit for bit.
"""
from __future__ import annotations
import numpy as np

from .core import Encoder, allocate_bits
from .methods import joint_basis
from .objectives.margin_risk import (coord_var_model, coord_moments_empirical, within_group_cov, pair_var, risk,
                                     cvar_mask, sigma_w, mix_sigma)

F64 = np.float64


def build_joint(Sx, S_basis, mu, total, alphas, deltas, seed, S_alloc=None, bits=None, bmax=8):
    """Joint-basis scalar code with exactly `total` bits: W = joint_basis(Sx, S_basis); bits = water-filling of
    a_i s_i with a = diag(W^-T S_alloc W^-1) (S_alloc defaults to S_basis), or the given bit vector (positional)."""
    W, _ = joint_basis(Sx, S_basis)
    Sxt = W @ Sx @ W.T
    if bits is None:
        Wi = np.linalg.inv(W); Sa = S_basis if S_alloc is None else S_alloc
        a = np.diag(Wi.T @ Sa @ Wi); s = np.diag(Sxt)
        bits = allocate_bits(a * s, int(total), deltas, bmax)
    bits = np.asarray(bits)
    assert int(bits.sum()) == int(total), (int(bits.sum()), int(total))
    return Encoder(W, bits, mu, Sxt, alphas, block_rotate=True, rng=np.random.default_rng(seed))


class MSRQ:
    """IRLS chains of MSRQ for one total bit budget. Qp: pair queries (m, d) raw; marg: their boundary margins (m, P)
    (qvs.objectives.margin_risk.boundary_pairs on the exact top-L). Xs: item sample for vmodel='empirical'; Xb:
    (g, L, d) exact top-L items of g calibration queries for vmodel='boundary'."""
    VMODELS = ("model", "empirical", "boundary")
    ETAS = (1.0, 0.5, 0.25)

    def __init__(self, Sx, Sq, mu, total, alphas, deltas, seed, Qp, marg, vmodel="model", Xs=None, Xb=None):
        self.Sx, self.Sq, self.mu, self.total = np.asarray(Sx, F64), np.asarray(Sq, F64), mu, int(total)
        self.alphas, self.deltas, self.seed = alphas, deltas, seed
        self.Qp = np.asarray(Qp, F64); self.marg = np.asarray(marg, F64)
        if vmodel not in self.VMODELS:
            raise ValueError(vmodel)
        if vmodel == "empirical" and (Xs is None or len(Xs) == 0):
            raise ValueError("vmodel='empirical' needs an item sample Xs")
        if vmodel == "boundary":
            if Xb is None or np.ndim(Xb) != 3 or np.shape(Xb)[0] == 0 or np.shape(Xb)[1] < 2:
                raise ValueError("vmodel='boundary' needs Xb of shape (g >= 1, L >= 2, d)")
            Xb = np.asarray(Xb, np.float32); self.Lb = Xb.shape[1]; Xb = Xb.reshape(-1, Xb.shape[2])
        self.vmodel, self.Xs, self.Xb = vmodel, Xs, Xb
        self.joint = build_joint(self.Sx, self.Sq, mu, self.total, alphas, deltas, seed)

    def error_cov(self, enc):
        """Error covariance used for v(q): (d,) diagonal model or (d, d) measured (see the module docstring)."""
        if self.vmodel == "model":
            return coord_var_model(enc, self.Sx, "det")
        if self.vmodel == "empirical":
            return coord_moments_empirical(enc.transform(self.Xs), enc.encode(self.Xs), full=True)["cov"]
        return within_group_cov(enc.transform(self.Xb), enc.encode(self.Xb), self.Lb)

    def pair_v(self, enc):
        return pair_var(enc.qmap(self.Qp), self.error_cov(enc))

    def _eval(self, enc, alpha):
        r = risk(self.marg, self.pair_v(enc)); mk = cvar_mask(r["R"], alpha)
        o = dict(R_mean=float(r["R"].mean()), R_cvar=float((r["R"] * mk).sum() / mk.sum()), bound_mean=float(r["bound"].mean()))
        return o, r, mk

    def objective(self, enc, alpha=0.1):
        """Mean risk, CVaR_alpha of the risk and mean tail bound of a code on the pair queries."""
        return self._eval(enc, alpha)[0]

    def weights(self, enc, mode, alpha):
        _, r, mk = self._eval(enc, alpha)
        return self._g(r, mk, mode), r

    @staticmethod
    def _g(r, mk, mode):
        if mode == "cvar":
            return r["g"] * mk
        if mode != "mean":
            raise ValueError(mode)
        return r["g"]

    def chain(self, mode="mean", alpha=0.1, lam=0.5, T=3, min_ess_ratio=2.0, etas=None):
        """Safeguarded IRLS. Yields (t, encoder, info) for each accepted step t = 1..T; info: S_mix (the accepted
        matrix), ess, eta, crit_prev / crit (criterion before / after: R_mean for 'mean', R_cvar for 'cvar'),
        R_mean_prev / R_cvar_prev / bound_mean_prev and R_mean / R_cvar / bound_mean of the new code, tries
        ('eta:crit' of every step size tried). Stops by yielding ('stop', None, info with 'reason') when all weights
        vanish, when lam = 0 and the effective number of weighted queries is < min_ess_ratio * d (the pure Sigma_w
        would be rank-deficient, rule A2), or when no step size lowers the criterion (safeguard)."""
        etas = self.ETAS if etas is None else tuple(etas)
        key = "R_cvar" if mode == "cvar" else "R_mean"
        if mode not in ("mean", "cvar"):
            raise ValueError(mode)
        enc = self.joint; d = self.Sx.shape[0]; S_cur = self.Sq
        o, r, mk = self._eval(enc, alpha)
        for t in range(1, int(T) + 1):
            g = self._g(r, mk, mode); crit = o[key]
            info = dict(t=t, R_mean_prev=o["R_mean"], R_cvar_prev=o["R_cvar"], bound_mean_prev=o["bound_mean"], crit_prev=crit)
            if not float(g.sum()) > 1e-300:
                yield "stop", None, dict(info, reason="all risk weights vanish"); return
            Sw, ess = sigma_w(self.Qp, g); info["ess"] = ess
            if lam == 0 and ess < min_ess_ratio * d:
                yield "stop", None, dict(info, reason=f"lam=0 and ess {ess:.0f} < {min_ess_ratio:g} d"); return
            S_tgt = mix_sigma(self.Sq, Sw, lam); tries = []; acc = None
            for eta in etas:
                S = S_tgt if eta == 1.0 else S_cur + eta * (S_tgt - S_cur)
                e = build_joint(self.Sx, S, self.mu, self.total, self.alphas, self.deltas, self.seed)
                o2, r2, mk2 = self._eval(e, alpha); tries.append(f"{eta:g}:{o2[key]:.6g}")
                if o2[key] < crit * (1.0 - 1e-9):
                    acc = (eta, S, e, o2, r2, mk2); break
            info["tries"] = ",".join(tries)
            if acc is None:
                yield "stop", None, dict(info, reason=f"safeguard: no eta in {etas} lowers the Q_cal {key} ({crit:.6g})"); return
            eta, S_cur, enc, o, r, mk = acc
            yield t, enc, dict(info, eta=eta, crit=o[key], S_mix=S_cur, R_mean=o["R_mean"], R_cvar=o["R_cvar"],
                               bound_mean=o["bound_mean"], accepted=True)

    def isolation(self, S_mix):
        """Arms (a) bits only and (b) basis only for a given S_mix (same seed and total bits as the joint code)."""
        a = build_joint(self.Sx, self.Sq, self.mu, self.total, self.alphas, self.deltas, self.seed, S_alloc=S_mix)
        b = build_joint(self.Sx, S_mix, self.mu, self.total, self.alphas, self.deltas, self.seed, bits=self.joint.bits)
        return a, b
