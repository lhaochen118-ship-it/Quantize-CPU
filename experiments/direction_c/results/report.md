# Direction C — E1/E2 results (auto-generated)

## E1 Qwen3-0.6B (28 layers, 196 linears)

| rot | R_crit strict (median [p10,p90]) | R_crit q01 | R_crit q05 | R_crit q10 | 1/2log2 AM/GM SIC | KLT | gap@2 | gap@3 | zero-frac@2 | param-wtd R_crit q05 |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 2.20 [0.91,6.55] | 0.90 [0.48,1.46] | 0.48 [0.28,1.04] | 0.33 [0.18,0.81] | 0.08 [0.04,0.33] | 0.75 [0.45,1.05] | 0.08 [0.04,0.33] | 0.08 [0.04,0.33] | 0.00 [0.00,0.00] | 0.61 |
| haar:0 | 0.43 [0.33,0.62] | 0.37 [0.28,0.54] | 0.32 [0.23,0.47] | 0.28 [0.20,0.43] | 0.05 [0.03,0.09] | 1.00 [0.79,1.29] | 0.05 [0.03,0.09] | 0.05 [0.03,0.09] | 0.00 [0.00,0.00] | 0.33 |

R_crit q05 / AM-GM bits by linear type (median, rot=none -> haar):

| linear | R_crit q05 none | haar | AM/GM none | haar | relD GPTQ b2 none | haar | relD GPTQ b3 none | haar |
|---|---|---|---|---|---|---|---|---|
| mlp.down_proj | 0.89 | 0.38 | 0.21 | 0.05 | 0.1835 | 0.1269 | 0.03016 | 0.01964 |
| mlp.gate_proj | 0.41 | 0.26 | 0.08 | 0.03 | 0.0436 | 0.0399 | 0.00749 | 0.00673 |
| mlp.up_proj | 0.41 | 0.26 | 0.04 | 0.03 | 0.1186 | 0.1140 | 0.02099 | 0.01924 |
| self_attn.k_proj | 0.34 | 0.34 | 0.11 | 0.05 | 0.0485 | 0.0420 | 0.00864 | 0.00690 |
| self_attn.o_proj | 0.97 | 0.47 | 0.26 | 0.09 | 0.0979 | 0.0880 | 0.01657 | 0.01341 |
| self_attn.q_proj | 0.31 | 0.33 | 0.06 | 0.05 | 0.0519 | 0.0457 | 0.00911 | 0.00747 |
| self_attn.v_proj | 0.51 | 0.32 | 0.06 | 0.05 | 0.1426 | 0.1363 | 0.02627 | 0.02277 |

H-A2 (Spearman across linears, rot=none): predictor vs measured relative distortion

| predictor | GPTQ b2 | GPTQ b3 | GPTQ b4 | RTN b2 | RTN b3 |
|---|---|---|---|---|---|
| pred D_unif (n*m*AM*2^-2b / trWHW) | 0.99 | 0.99 | 0.99 | 0.80 | 0.84 |
| gap@2 (wf vs uniform) | 0.16 | 0.14 | 0.13 | 0.16 | 0.01 |
| R_crit q05 | 0.41 | 0.37 | 0.36 | 0.32 | 0.23 |
| AM/GM bits | 0.16 | 0.14 | 0.13 | 0.16 | 0.01 |

Operational loss of GPTQ-g128 vs ideal Gaussian uniform-rate SIC, 1/2 log2(D_meas/D_ideal) bits (median [p10,p90]):

- none: b2: 1.10 [1.06,1.18]; b3: 0.84 [0.80,0.93]; b4: 0.74 [0.68,0.84]
- haar:0: b2: 1.05 [1.03,1.13]; b3: 0.76 [0.74,0.78]; b4: 0.65 [0.63,0.66]

Rotation effect: fraction of linears where Haar rotation lowers GPTQ distortion

- b=2: rotation helps in 98% of linears; median Δ = -0.072 bit (below R_crit_q05: n=1, median -0.329; above: n=195, median -0.071)
- b=3: rotation helps in 100% of linears; median Δ = -0.105 bit (below R_crit_q05: n=0, median +nan; above: n=196, median -0.105)
- b=4: rotation helps in 100% of linears; median Δ = -0.115 bit (below R_crit_q05: n=0, median +nan; above: n=196, median -0.115)
- GPTQ beats RTN at b=2 in 100% of linears (rot=none)
- GPTQ beats RTN at b=3 in 100% of linears (rot=none)

## E3 Qwen3-0.6B: tiered vs uniform GPTQ, per linear (non-sequential), 28 layers

Δ = 1/2 log2(D_tiered / D_uniform-at-same-bits) in bits (negative = tiered better); uniform at R=2.5 is time-sharing (linear in D) of uniform b2/b3 at the tiered layer's own eff bits. Median [p10,p90], % linears improved, and Δ of summed relD.

| variant | R | eff bits (median) | median Δ [p10,p90] | % improved | Δ on total |
|---|---|---|---|---|---|
| tier0234_meas | 2.14062 | 2.109 | -0.014 [-0.176,+0.058] | 60% | -0.139 |
| tier0234_meas | 2.5 | 2.393 | -0.071 [-0.262,+0.017] | 87% | -0.177 |
| tier0234_meas | 3.14844 | 3.148 | +0.000 [-0.102,+0.000] | 15% | -0.032 |
| tier0234_model | 2.14062 | 2.109 | -0.016 [-0.197,+0.040] | 61% | -0.144 |
| tier0234_model | 2.5 | 2.393 | -0.072 [-0.259,+0.004] | 89% | -0.169 |
| tier0234_model | 3.14844 | 3.148 | +0.000 [-0.102,+0.000] | 16% | -0.027 |
| tier0248_meas | 2.14062 | 2.135 | +0.000 [-0.123,+0.011] | 39% | -0.119 |
| tier0248_meas | 2.5 | 2.393 | +0.010 [-0.154,+0.056] | 43% | -0.127 |
| tier0248_meas | 3.14844 | 3.148 | +0.600 [+0.200,+0.691] | 3% | +0.370 |
| tier0248_model | 2.14062 | 2.135 | +0.000 [-0.124,+0.008] | 37% | -0.118 |
| tier0248_model | 2.5 | 2.393 | +0.009 [-0.167,+0.056] | 44% | -0.128 |
| tier0248_model | 3.14844 | 3.148 | +0.615 [+0.197,+0.697] | 4% | +0.377 |
| tier248_meas | 2.14062 | 2.141 | +0.000 [+0.000,+0.000] | 0% | +0.000 |
| tier248_meas | 2.5 | 2.393 | +0.004 [-0.187,+0.048] | 48% | -0.110 |
| tier248_meas | 3.14844 | 3.148 | +0.600 [+0.187,+0.688] | 4% | +0.369 |
| tier248_model | 2.14062 | 2.141 | +0.000 [+0.000,+0.000] | 0% | +0.000 |
| tier248_model | 2.5 | 2.393 | +0.004 [-0.186,+0.048] | 47% | -0.110 |
| tier248_model | 3.14844 | 3.148 | +0.611 [+0.190,+0.695] | 4% | +0.376 |
- mlp.down_proj: tiers used by tier0234_meas_R2.5: {'0': 94, '2': 154, '3': 422, '4': 2}
- mlp.gate_proj: tiers used by tier0234_meas_R2.5: {'0': 10, '2': 138, '3': 76, '4': 0}
- mlp.up_proj: tiers used by tier0234_meas_R2.5: {'0': 19, '2': 111, '3': 92, '4': 2}
- self_attn.k_proj: tiers used by tier0234_meas_R2.5: {'0': 29, '2': 83, '3': 104, '4': 8}
- self_attn.o_proj: tiers used by tier0234_meas_R2.5: {'0': 80, '2': 72, '3': 272, '4': 24}
- self_attn.q_proj: tiers used by tier0234_meas_R2.5: {'0': 22, '2': 102, '3': 97, '4': 3}
- self_attn.v_proj: tiers used by tier0234_meas_R2.5: {'0': 31, '2': 77, '3': 109, '4': 7}

## E4 Qwen3-0.6B: operational loss of fixed-rate GPTQ, 28 layers

Loss = 1/2 log2(D / D_RD) in bits, D_RD = m * sum_k s_k * 2^-2b (Gaussian rate-distortion, uniform rate). Lloyd = Gaussian fixed-rate scalar floor. Median over linears [p10,p90].

| rot | b | Lloyd floor | GPTQ min-max | GPTQ MSE-clip | feedback-aware min-max | feedback-aware MSE | GPTQ LUT (Lloyd levels) | RTN min-max | clamp % | var inflation |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 2 | 0.46 [0.46,0.46] | 1.10 [1.06,1.18] | 0.62 [0.59,0.67] | 1.12 [1.08,1.20] | 0.65 [0.62,0.73] | 0.55 [0.50,0.63] | 1.79 [1.46,2.17] | 0.12 | 1.13 |
| none | 3 | 0.57 [0.57,0.57] | 0.84 [0.80,0.93] | 0.63 [0.59,0.71] | 0.85 [0.80,0.94] | 0.66 [0.62,0.74] | 0.56 [0.52,0.63] | 1.67 [1.38,1.94] | 0.05 | 1.02 |
| none | 4 | 0.64 [0.64,0.64] | 0.74 [0.68,0.84] | 0.66 [0.61,0.76] | 0.74 [0.69,0.84] | 0.69 [0.64,0.78] | 0.53 [0.49,0.60] | 1.62 [1.29,1.87] | 0.05 | 1.01 |
| haar:0 | 2 | 0.46 [0.46,0.46] | 1.05 [1.03,1.13] | 0.58 [0.56,0.61] | 1.07 [1.05,1.15] | 0.61 [0.59,0.66] | 0.48 [0.46,0.51] | 1.96 [1.75,2.23] | 0.12 | 1.10 |
| haar:0 | 3 | 0.57 [0.57,0.57] | 0.76 [0.74,0.78] | 0.56 [0.54,0.57] | 0.77 [0.75,0.78] | 0.58 [0.57,0.60] | 0.49 [0.47,0.50] | 1.74 [1.53,2.01] | 0.05 | 1.02 |
| haar:0 | 4 | 0.64 [0.64,0.64] | 0.65 [0.63,0.66] | 0.57 [0.56,0.58] | 0.65 [0.63,0.66] | 0.60 [0.59,0.62] | 0.46 [0.44,0.47] | 1.65 [1.44,1.91] | 0.04 | 1.00 |

## E1 Qwen3-1.7B (28 layers, 196 linears)

| rot | R_crit strict (median [p10,p90]) | R_crit q01 | R_crit q05 | R_crit q10 | 1/2log2 AM/GM SIC | KLT | gap@2 | gap@3 | zero-frac@2 | param-wtd R_crit q05 |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 4.63 [1.29,6.60] | 0.84 [0.46,1.52] | 0.42 [0.26,1.06] | 0.35 [0.21,0.80] | 0.19 [0.07,0.43] | 0.72 [0.44,1.05] | 0.19 [0.06,0.42] | 0.19 [0.06,0.42] | 0.00 [0.00,0.00] | 0.59 |
| haar:0 | 0.41 [0.29,0.58] | 0.35 [0.24,0.51] | 0.30 [0.20,0.45] | 0.27 [0.18,0.40] | 0.04 [0.02,0.08] | 0.94 [0.67,1.29] | 0.04 [0.02,0.08] | 0.04 [0.02,0.08] | 0.00 [0.00,0.00] | 0.30 |

R_crit q05 / AM-GM bits by linear type (median, rot=none -> haar):

| linear | R_crit q05 none | haar | AM/GM none | haar | relD GPTQ b2 none | haar | relD GPTQ b3 none | haar |
|---|---|---|---|---|---|---|---|---|
| mlp.down_proj | 0.92 | 0.35 | 0.22 | 0.04 | 0.2061 | 0.1357 | 0.03541 | 0.02006 |
| mlp.gate_proj | 0.29 | 0.23 | 0.15 | 0.02 | 0.0465 | 0.0368 | 0.00794 | 0.00624 |
| mlp.up_proj | 0.27 | 0.22 | 0.06 | 0.02 | 0.1299 | 0.1116 | 0.02333 | 0.01888 |
| self_attn.k_proj | 0.43 | 0.31 | 0.30 | 0.05 | 0.0562 | 0.0329 | 0.00948 | 0.00546 |
| self_attn.o_proj | 0.91 | 0.43 | 0.20 | 0.08 | 0.1055 | 0.0978 | 0.01816 | 0.01514 |
| self_attn.q_proj | 0.38 | 0.31 | 0.21 | 0.05 | 0.0516 | 0.0312 | 0.00887 | 0.00527 |
| self_attn.v_proj | 0.43 | 0.30 | 0.11 | 0.05 | 0.1606 | 0.1164 | 0.03266 | 0.01910 |

H-A2 (Spearman across linears, rot=none): predictor vs measured relative distortion

| predictor | GPTQ b2 | GPTQ b3 | GPTQ b4 | RTN b2 | RTN b3 |
|---|---|---|---|---|---|
| pred D_unif (n*m*AM*2^-2b / trWHW) | 0.98 | 0.97 | 0.96 | 0.86 | 0.86 |
| gap@2 (wf vs uniform) | -0.21 | -0.24 | -0.25 | -0.19 | -0.24 |
| R_crit q05 | 0.35 | 0.31 | 0.28 | 0.42 | 0.32 |
| AM/GM bits | -0.22 | -0.24 | -0.26 | -0.19 | -0.25 |

Operational loss of GPTQ-g128 vs ideal Gaussian uniform-rate SIC, 1/2 log2(D_meas/D_ideal) bits (median [p10,p90]):

- none: b2: 1.16 [1.07,1.29]; b3: 0.92 [0.80,1.07]; b4: 0.81 [0.69,1.00]
- haar:0: b2: 1.06 [1.04,1.13]; b3: 0.77 [0.75,0.78]; b4: 0.65 [0.63,0.66]

Rotation effect: fraction of linears where Haar rotation lowers GPTQ distortion

- b=2: rotation helps in 99% of linears; median Δ = -0.224 bit (below R_crit_q05: n=1, median -0.446; above: n=195, median -0.220)
- b=3: rotation helps in 100% of linears; median Δ = -0.288 bit (below R_crit_q05: n=1, median -0.625; above: n=195, median -0.288)
- b=4: rotation helps in 100% of linears; median Δ = -0.322 bit (below R_crit_q05: n=0, median +nan; above: n=196, median -0.322)
- GPTQ beats RTN at b=2 in 100% of linears (rot=none)
- GPTQ beats RTN at b=3 in 100% of linears (rot=none)

## E4 Qwen3-1.7B: operational loss of fixed-rate GPTQ, 28 layers

Loss = 1/2 log2(D / D_RD) in bits, D_RD = m * sum_k s_k * 2^-2b (Gaussian rate-distortion, uniform rate). Lloyd = Gaussian fixed-rate scalar floor. Median over linears [p10,p90].

| rot | b | Lloyd floor | GPTQ min-max | GPTQ MSE-clip | feedback-aware min-max | feedback-aware MSE | GPTQ LUT (Lloyd levels) | RTN min-max | clamp % | var inflation |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 2 | 0.46 [0.46,0.46] | 1.16 [1.07,1.29] | 0.70 [0.62,0.87] | 1.18 [1.10,1.34] | 0.75 [0.65,1.04] | 0.62 [0.52,0.80] | 1.65 [1.45,1.97] | 0.09 | 1.09 |
| none | 3 | 0.57 [0.57,0.57] | 0.92 [0.80,1.07] | 0.72 [0.61,0.88] | 0.92 [0.81,1.08] | 0.77 [0.63,0.98] | 0.62 [0.53,0.75] | 1.50 [1.30,1.79] | 0.04 | 1.02 |
| none | 4 | 0.64 [0.64,0.64] | 0.81 [0.69,1.00] | 0.74 [0.62,0.92] | 0.82 [0.69,1.00] | 0.76 [0.65,0.95] | 0.58 [0.50,0.71] | 1.45 [1.21,1.78] | 0.03 | 1.00 |
| haar:0 | 2 | 0.46 [0.46,0.46] | 1.06 [1.04,1.13] | 0.58 [0.57,0.61] | 1.07 [1.05,1.14] | 0.61 [0.59,0.66] | 0.48 [0.47,0.51] | 1.89 [1.64,2.22] | 0.08 | 1.09 |
| haar:0 | 3 | 0.57 [0.57,0.57] | 0.77 [0.75,0.78] | 0.56 [0.54,0.57] | 0.77 [0.75,0.79] | 0.59 [0.57,0.60] | 0.50 [0.47,0.50] | 1.67 [1.42,2.00] | 0.04 | 1.02 |
| haar:0 | 4 | 0.64 [0.64,0.64] | 0.65 [0.63,0.66] | 0.58 [0.56,0.59] | 0.66 [0.64,0.67] | 0.61 [0.59,0.62] | 0.47 [0.45,0.48] | 1.57 [1.32,1.90] | 0.03 | 1.00 |

## E1 Llama-3.2-1B (16 layers, 112 linears)

| rot | R_crit strict (median [p10,p90]) | R_crit q01 | R_crit q05 | R_crit q10 | 1/2log2 AM/GM SIC | KLT | gap@2 | gap@3 | zero-frac@2 | param-wtd R_crit q05 |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 1.49 [0.80,5.26] | 0.55 [0.30,1.08] | 0.38 [0.20,0.79] | 0.33 [0.17,0.63] | 0.13 [0.03,0.43] | 0.59 [0.38,1.09] | 0.13 [0.03,0.43] | 0.13 [0.03,0.43] | 0.00 [0.00,0.00] | 0.35 |
| haar:0 | 0.39 [0.26,0.56] | 0.32 [0.23,0.50] | 0.27 [0.20,0.45] | 0.24 [0.18,0.42] | 0.03 [0.02,0.09] | 0.67 [0.43,1.06] | 0.03 [0.02,0.09] | 0.03 [0.02,0.09] | 0.00 [0.00,0.00] | 0.24 |

R_crit q05 / AM-GM bits by linear type (median, rot=none -> haar):

| linear | R_crit q05 none | haar | AM/GM none | haar | relD GPTQ b2 none | haar | relD GPTQ b3 none | haar |
|---|---|---|---|---|---|---|---|---|
| mlp.down_proj | 0.42 | 0.25 | 0.12 | 0.03 | 0.1569 | 0.1321 | 0.02731 | 0.02206 |
| mlp.gate_proj | 0.22 | 0.21 | 0.04 | 0.02 | 0.0491 | 0.0465 | 0.00856 | 0.00800 |
| mlp.up_proj | 0.21 | 0.20 | 0.03 | 0.02 | 0.1335 | 0.1217 | 0.02347 | 0.02085 |
| self_attn.k_proj | 0.43 | 0.30 | 0.31 | 0.04 | 0.0141 | 0.0094 | 0.00242 | 0.00157 |
| self_attn.o_proj | 0.81 | 0.46 | 0.21 | 0.10 | 0.1122 | 0.0983 | 0.01946 | 0.01523 |
| self_attn.q_proj | 0.37 | 0.28 | 0.16 | 0.04 | 0.0158 | 0.0111 | 0.00282 | 0.00185 |
| self_attn.v_proj | 0.37 | 0.28 | 0.11 | 0.03 | 0.1486 | 0.1169 | 0.02793 | 0.01954 |

H-A2 (Spearman across linears, rot=none): predictor vs measured relative distortion

| predictor | GPTQ b2 | GPTQ b3 | GPTQ b4 | RTN b2 | RTN b3 |
|---|---|---|---|---|---|
| pred D_unif (n*m*AM*2^-2b / trWHW) | 0.98 | 0.97 | 0.97 | 0.91 | 0.90 |
| gap@2 (wf vs uniform) | -0.33 | -0.31 | -0.30 | -0.14 | -0.13 |
| R_crit q05 | -0.01 | -0.01 | -0.01 | 0.19 | 0.19 |
| AM/GM bits | -0.32 | -0.30 | -0.30 | -0.13 | -0.12 |

Operational loss of GPTQ-g128 vs ideal Gaussian uniform-rate SIC, 1/2 log2(D_meas/D_ideal) bits (median [p10,p90]):

- none: b2: 1.11 [1.05,1.19]; b3: 0.85 [0.79,0.98]; b4: 0.74 [0.68,0.88]
- haar:0: b2: 1.06 [1.05,1.12]; b3: 0.77 [0.77,0.78]; b4: 0.66 [0.64,0.67]

Rotation effect: fraction of linears where Haar rotation lowers GPTQ distortion

- b=2: rotation helps in 100% of linears; median Δ = -0.124 bit (below R_crit_q05: n=3, median -0.334; above: n=109, median -0.119)
- b=3: rotation helps in 100% of linears; median Δ = -0.171 bit (below R_crit_q05: n=3, median -0.399; above: n=109, median -0.165)
- b=4: rotation helps in 100% of linears; median Δ = -0.174 bit (below R_crit_q05: n=0, median +nan; above: n=112, median -0.174)
- GPTQ beats RTN at b=2 in 100% of linears (rot=none)
- GPTQ beats RTN at b=3 in 100% of linears (rot=none)

## E4 Llama-3.2-1B: operational loss of fixed-rate GPTQ, 16 layers

Loss = 1/2 log2(D / D_RD) in bits, D_RD = m * sum_k s_k * 2^-2b (Gaussian rate-distortion, uniform rate). Lloyd = Gaussian fixed-rate scalar floor. Median over linears [p10,p90].

| rot | b | Lloyd floor | GPTQ min-max | GPTQ MSE-clip | feedback-aware min-max | feedback-aware MSE | GPTQ LUT (Lloyd levels) | RTN min-max | clamp % | var inflation |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 2 | 0.46 [0.46,0.46] | 1.11 [1.05,1.19] | 0.68 [0.61,0.78] | 1.12 [1.06,1.21] | 0.73 [0.65,0.94] | 0.59 [0.53,0.70] | 1.55 [1.42,1.85] | 0.07 | 1.09 |
| none | 3 | 0.57 [0.57,0.57] | 0.85 [0.79,0.98] | 0.68 [0.61,0.81] | 0.85 [0.79,0.99] | 0.71 [0.64,0.85] | 0.58 [0.54,0.66] | 1.35 [1.20,1.69] | 0.03 | 1.02 |
| none | 4 | 0.64 [0.64,0.64] | 0.74 [0.68,0.88] | 0.68 [0.62,0.81] | 0.75 [0.68,0.88] | 0.71 [0.65,0.83] | 0.54 [0.50,0.63] | 1.25 [1.10,1.59] | 0.03 | 1.00 |
| haar:0 | 2 | 0.46 [0.46,0.46] | 1.06 [1.05,1.12] | 0.59 [0.58,0.64] | 1.07 [1.05,1.14] | 0.62 [0.60,0.67] | 0.49 [0.48,0.52] | 1.63 [1.41,1.97] | 0.08 | 1.08 |
| haar:0 | 3 | 0.57 [0.57,0.57] | 0.77 [0.77,0.78] | 0.57 [0.55,0.58] | 0.78 [0.77,0.78] | 0.59 [0.59,0.60] | 0.51 [0.49,0.51] | 1.41 [1.19,1.75] | 0.03 | 1.01 |
| haar:0 | 4 | 0.64 [0.64,0.64] | 0.66 [0.64,0.67] | 0.59 [0.57,0.59] | 0.67 [0.65,0.67] | 0.62 [0.61,0.62] | 0.48 [0.46,0.49] | 1.30 [1.09,1.66] | 0.03 | 1.00 |

## E2 sequential quantization, WikiText-2 PPL (ctx 2048)

| model | method | bits | g | rot | eff bits | PPL | quant h | eval h |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-0.6B | fp | None | 128 | none | 32.000 | 20.953 | 0.00 | 1.00 |
| Qwen/Qwen3-0.6B | tiered | None | 128 | none | 2.117 | 12373.445 | 2.34 | 1.18 |
| Qwen/Qwen3-0.6B | tiered | None | 128 | none | 2.417 | 5972.329 | 2.47 | 1.29 |
| Qwen/Qwen3-0.6B | tiered | None | 128 | none | 2.132 | 96393.039 | 1.58 | 0.79 |
| Qwen/Qwen3-0.6B | tiered | None | 128 | none | 2.416 | 52965.238 | 2.32 | 1.17 |
| Qwen/Qwen3-0.6B | gptq | 4 | 128 | haar:0 | 4.156 | 22.269 | 2.03 | 1.08 |
| Qwen/Qwen3-0.6B | gptq | 4 | 128 | none | 4.156 | 26.000 | 1.84 | 0.96 |
| Qwen/Qwen3-0.6B | rtn | 4 | 128 | none | 4.156 | 25.686 | 0.00 | 0.99 |
| Qwen/Qwen3-0.6B | gptq | 3 | 128 | haar:0 | 3.148 | 35.016 | 1.56 | 0.82 |
| Qwen/Qwen3-0.6B | gptq | 3 | 128 | none | 3.148 | 53.759 | 2.22 | 1.18 |
| Qwen/Qwen3-0.6B | gptq_lut | 3 | 128 | none | 3.148 | 39.426 | 2.24 | 1.18 |
| Qwen/Qwen3-0.6B | gptq_mse | 3 | 128 | none | 3.148 | 41.265 | 2.10 | 1.11 |
| Qwen/Qwen3-0.6B | rtn | 3 | 128 | none | 3.148 | 103.091 | 0.00 | 1.20 |
| Qwen/Qwen3-0.6B | gptq | 2 | 128 | haar:0 | 2.141 | 31577.195 | 1.88 | 1.00 |
| Qwen/Qwen3-0.6B | gptq | 2 | 128 | none | 2.141 | 50762.928 | 2.21 | 1.18 |
| Qwen/Qwen3-0.6B | gptq_lut | 2 | 128 | none | 2.141 | 441.509 | 1.82 | 0.96 |
| Qwen/Qwen3-0.6B | gptq_mse | 2 | 128 | none | 2.141 | 481.111 | 2.31 | 1.22 |
| Qwen/Qwen3-1.7B | fp | None | 128 | none | 32.000 | 16.670 | 0.00 | 2.67 |
| unsloth/Llama-3.2-1B | fp | None | 128 | none | 32.000 | 9.750 | 0.00 | 1.53 |
| unsloth/Llama-3.2-1B | gptq | 4 | 128 | none | 4.156 | 60.297 | 3.85 | 1.53 |
| unsloth/Llama-3.2-1B | gptq | 3 | 128 | none | 3.148 | 43.731 | 4.21 | 1.74 |
| unsloth/Llama-3.2-1B | gptq_lut | 2 | 128 | none | 2.141 | 284.404 | 3.51 | 1.34 |
| unsloth/Llama-3.2-1B | gptq_mse | 2 | 128 | none | 2.141 | 396.105 | 3.80 | 1.49 |
