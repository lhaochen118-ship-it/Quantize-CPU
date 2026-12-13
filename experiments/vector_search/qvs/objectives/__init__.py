"""Objectives for selection-aware quantisation (round 5).

margin_risk: boundary pairs of calibration queries, the per-coordinate error model of qvs.core.Encoder, the pair-score
             variance v(q), the inversion risk R(q) with its tail bound and gradient dR/dv, CVaR weights and the
             risk-reweighted query second moment Sigma_w (used by qvs.msrq).
score_mse:   the exact score-MSE identity E[(q^T x - s_hat)^2] = tr(Sq A^-1 M_e A^-T) (full error second moment M_e,
             bias included) and its diagonal approximation.
"""
