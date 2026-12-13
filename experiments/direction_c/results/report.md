# Direction C — E1/E2 results (auto-generated)

## E1 Qwen3-0.6B (14 layers, 98 linears)

| rot | R_crit strict (median [p10,p90]) | R_crit q01 | R_crit q05 | R_crit q10 | 1/2log2 AM/GM SIC | KLT | gap@2 | gap@3 | zero-frac@2 | param-wtd R_crit q05 |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 2.21 [0.92,6.88] | 0.93 [0.49,1.49] | 0.49 [0.28,1.14] | 0.31 [0.18,0.86] | 0.12 [0.04,0.34] | 0.78 [0.55,1.07] | 0.12 [0.04,0.34] | 0.12 [0.04,0.34] | 0.00 [0.00,0.00] | 0.64 |
| haar:0 | 0.46 [0.35,0.63] | 0.40 [0.30,0.55] | 0.34 [0.25,0.48] | 0.31 [0.23,0.43] | 0.06 [0.03,0.10] | 1.15 [0.86,1.31] | 0.06 [0.03,0.10] | 0.06 [0.03,0.10] | 0.00 [0.00,0.00] | 0.35 |

R_crit q05 / AM-GM bits by linear type (median, rot=none -> haar):

| linear | R_crit q05 none | haar | AM/GM none | haar | relD GPTQ b2 none | haar | relD GPTQ b3 none | haar |
|---|---|---|---|---|---|---|---|---|
| mlp.down_proj | 1.10 | 0.46 | 0.33 | 0.08 | 0.1731 | 0.1176 | 0.02865 | 0.01789 |
| mlp.gate_proj | 0.42 | 0.28 | 0.08 | 0.04 | 0.0450 | 0.0400 | 0.00775 | 0.00666 |
| mlp.up_proj | 0.39 | 0.28 | 0.04 | 0.04 | 0.0862 | 0.0826 | 0.01541 | 0.01383 |
| self_attn.k_proj | 0.44 | 0.35 | 0.15 | 0.07 | 0.0560 | 0.0423 | 0.00994 | 0.00690 |
| self_attn.o_proj | 0.92 | 0.47 | 0.25 | 0.10 | 0.0886 | 0.0758 | 0.01516 | 0.01128 |
| self_attn.q_proj | 0.31 | 0.35 | 0.08 | 0.07 | 0.0500 | 0.0428 | 0.00878 | 0.00699 |
| self_attn.v_proj | 0.46 | 0.34 | 0.14 | 0.07 | 0.1607 | 0.1388 | 0.03076 | 0.02277 |

H-A2 (Spearman across linears, rot=none): predictor vs measured relative distortion

| predictor | GPTQ b2 | GPTQ b3 | GPTQ b4 | RTN b2 | RTN b3 |
|---|---|---|---|---|---|
| pred D_unif (n*m*AM*2^-2b / trWHW) | 0.99 | 0.99 | 0.99 | 0.76 | 0.82 |
| gap@2 (wf vs uniform) | 0.34 | 0.32 | 0.31 | 0.22 | 0.19 |
| R_crit q05 | 0.36 | 0.29 | 0.29 | 0.15 | 0.13 |
| AM/GM bits | 0.34 | 0.33 | 0.32 | 0.22 | 0.19 |

Operational loss of GPTQ-g128 vs ideal Gaussian uniform-rate SIC, 1/2 log2(D_meas/D_ideal) bits (median [p10,p90]):

- none: b2: 1.11 [1.08,1.21]; b3: 0.86 [0.82,0.95]; b4: 0.75 [0.71,0.85]
- haar:0: b2: 1.06 [1.03,1.14]; b3: 0.76 [0.74,0.77]; b4: 0.64 [0.63,0.66]

Rotation effect: fraction of linears where Haar rotation lowers GPTQ distortion

- b=2: rotation helps in 97% of linears; median Δ = -0.086 bit (below R_crit_q05: n=0, median +nan; above: n=98, median -0.086)
- b=3: rotation helps in 100% of linears; median Δ = -0.139 bit (below R_crit_q05: n=0, median +nan; above: n=98, median -0.139)
- b=4: rotation helps in 100% of linears; median Δ = -0.153 bit (below R_crit_q05: n=0, median +nan; above: n=98, median -0.153)
- GPTQ beats RTN at b=2 in 100% of linears (rot=none)
- GPTQ beats RTN at b=3 in 100% of linears (rot=none)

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

## E1 Qwen3-1.7B (14 layers, 98 linears)

| rot | R_crit strict (median [p10,p90]) | R_crit q01 | R_crit q05 | R_crit q10 | 1/2log2 AM/GM SIC | KLT | gap@2 | gap@3 | zero-frac@2 | param-wtd R_crit q05 |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 5.46 [1.39,7.23] | 0.89 [0.46,1.61] | 0.42 [0.25,1.15] | 0.36 [0.22,0.91] | 0.20 [0.08,0.42] | 0.74 [0.51,1.05] | 0.20 [0.08,0.42] | 0.20 [0.08,0.42] | 0.00 [0.00,0.00] | 0.61 |
| haar:0 | 0.42 [0.31,0.57] | 0.36 [0.25,0.51] | 0.31 [0.22,0.45] | 0.28 [0.19,0.40] | 0.05 [0.02,0.09] | 0.97 [0.70,1.28] | 0.05 [0.02,0.09] | 0.05 [0.02,0.09] | 0.00 [0.00,0.00] | 0.31 |

R_crit q05 / AM-GM bits by linear type (median, rot=none -> haar):

| linear | R_crit q05 none | haar | AM/GM none | haar | relD GPTQ b2 none | haar | relD GPTQ b3 none | haar |
|---|---|---|---|---|---|---|---|---|
| mlp.down_proj | 1.26 | 0.43 | 0.32 | 0.06 | 0.2011 | 0.1314 | 0.03498 | 0.01968 |
| mlp.gate_proj | 0.29 | 0.23 | 0.15 | 0.02 | 0.0495 | 0.0390 | 0.00855 | 0.00659 |
| mlp.up_proj | 0.26 | 0.23 | 0.07 | 0.02 | 0.1061 | 0.0879 | 0.01935 | 0.01500 |
| self_attn.k_proj | 0.44 | 0.32 | 0.33 | 0.06 | 0.0642 | 0.0333 | 0.01148 | 0.00552 |
| self_attn.o_proj | 0.86 | 0.43 | 0.21 | 0.08 | 0.1031 | 0.0928 | 0.01759 | 0.01387 |
| self_attn.q_proj | 0.38 | 0.31 | 0.21 | 0.06 | 0.0523 | 0.0307 | 0.00988 | 0.00506 |
| self_attn.v_proj | 0.41 | 0.31 | 0.19 | 0.06 | 0.1760 | 0.1203 | 0.03838 | 0.01972 |

H-A2 (Spearman across linears, rot=none): predictor vs measured relative distortion

| predictor | GPTQ b2 | GPTQ b3 | GPTQ b4 | RTN b2 | RTN b3 |
|---|---|---|---|---|---|
| pred D_unif (n*m*AM*2^-2b / trWHW) | 0.98 | 0.97 | 0.97 | 0.83 | 0.84 |
| gap@2 (wf vs uniform) | 0.13 | 0.12 | 0.11 | 0.13 | 0.12 |
| R_crit q05 | 0.37 | 0.33 | 0.31 | 0.42 | 0.38 |
| AM/GM bits | 0.12 | 0.11 | 0.11 | 0.12 | 0.11 |

Operational loss of GPTQ-g128 vs ideal Gaussian uniform-rate SIC, 1/2 log2(D_meas/D_ideal) bits (median [p10,p90]):

- none: b2: 1.16 [1.08,1.30]; b3: 0.92 [0.82,1.08]; b4: 0.82 [0.71,1.01]
- haar:0: b2: 1.06 [1.04,1.13]; b3: 0.77 [0.75,0.78]; b4: 0.65 [0.63,0.66]

Rotation effect: fraction of linears where Haar rotation lowers GPTQ distortion

- b=2: rotation helps in 98% of linears; median Δ = -0.249 bit (below R_crit_q05: n=0, median +nan; above: n=98, median -0.249)
- b=3: rotation helps in 100% of linears; median Δ = -0.329 bit (below R_crit_q05: n=0, median +nan; above: n=98, median -0.329)
- b=4: rotation helps in 100% of linears; median Δ = -0.348 bit (below R_crit_q05: n=0, median +nan; above: n=98, median -0.348)
- GPTQ beats RTN at b=2 in 100% of linears (rot=none)
- GPTQ beats RTN at b=3 in 100% of linears (rot=none)

## E4 Qwen3-1.7B: operational loss of fixed-rate GPTQ, 7 layers

Loss = 1/2 log2(D / D_RD) in bits, D_RD = m * sum_k s_k * 2^-2b (Gaussian rate-distortion, uniform rate). Lloyd = Gaussian fixed-rate scalar floor. Median over linears [p10,p90].

| rot | b | Lloyd floor | GPTQ min-max | GPTQ MSE-clip | feedback-aware min-max | feedback-aware MSE | GPTQ LUT (Lloyd levels) | RTN min-max | clamp % | var inflation |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 2 | 0.46 [0.46,0.46] | 1.14 [1.07,1.26] | 0.68 [0.62,0.91] | 1.15 [1.08,1.29] | 0.76 [0.65,1.01] | 0.61 [0.52,0.82] | 1.65 [1.37,1.96] | 0.09 | 1.09 |
| none | 3 | 0.57 [0.57,0.57] | 0.91 [0.81,1.09] | 0.71 [0.61,0.92] | 0.92 [0.81,1.10] | 0.74 [0.63,0.99] | 0.62 [0.53,0.78] | 1.50 [1.30,1.77] | 0.04 | 1.02 |
| none | 4 | 0.64 [0.64,0.64] | 0.82 [0.70,1.01] | 0.75 [0.63,0.95] | 0.82 [0.70,1.01] | 0.76 [0.66,0.98] | 0.58 [0.51,0.72] | 1.42 [1.21,1.75] | 0.04 | 1.00 |
| haar:0 | 2 | 0.46 [0.46,0.46] | 1.06 [1.03,1.13] | 0.58 [0.56,0.61] | 1.08 [1.04,1.15] | 0.61 [0.59,0.66] | 0.48 [0.46,0.51] | 1.87 [1.67,2.22] | 0.09 | 1.08 |
| haar:0 | 3 | 0.57 [0.57,0.57] | 0.77 [0.75,0.78] | 0.56 [0.54,0.57] | 0.77 [0.75,0.78] | 0.58 [0.57,0.60] | 0.49 [0.48,0.50] | 1.65 [1.44,1.98] | 0.04 | 1.01 |
| haar:0 | 4 | 0.64 [0.64,0.64] | 0.65 [0.63,0.66] | 0.58 [0.56,0.59] | 0.66 [0.64,0.67] | 0.61 [0.59,0.62] | 0.47 [0.45,0.48] | 1.55 [1.34,1.88] | 0.03 | 1.00 |

## E1 Llama-3.2-1B (8 layers, 56 linears)

| rot | R_crit strict (median [p10,p90]) | R_crit q01 | R_crit q05 | R_crit q10 | 1/2log2 AM/GM SIC | KLT | gap@2 | gap@3 | zero-frac@2 | param-wtd R_crit q05 |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 1.36 [0.78,2.94] | 0.55 [0.40,0.96] | 0.37 [0.23,0.74] | 0.32 [0.20,0.63] | 0.13 [0.03,0.45] | 0.59 [0.43,1.10] | 0.13 [0.03,0.45] | 0.13 [0.03,0.45] | 0.00 [0.00,0.00] | 0.34 |
| haar:0 | 0.39 [0.26,0.54] | 0.32 [0.23,0.49] | 0.27 [0.21,0.43] | 0.24 [0.19,0.40] | 0.03 [0.02,0.09] | 0.72 [0.47,1.06] | 0.03 [0.02,0.09] | 0.03 [0.02,0.09] | 0.00 [0.00,0.00] | 0.25 |

R_crit q05 / AM-GM bits by linear type (median, rot=none -> haar):

| linear | R_crit q05 none | haar | AM/GM none | haar | relD GPTQ b2 none | haar | relD GPTQ b3 none | haar |
|---|---|---|---|---|---|---|---|---|
| mlp.down_proj | 0.42 | 0.26 | 0.11 | 0.03 | 0.1643 | 0.1350 | 0.02869 | 0.02238 |
| mlp.gate_proj | 0.24 | 0.21 | 0.04 | 0.02 | 0.0550 | 0.0512 | 0.00951 | 0.00876 |
| mlp.up_proj | 0.22 | 0.21 | 0.03 | 0.02 | 0.1265 | 0.1163 | 0.02203 | 0.01990 |
| self_attn.k_proj | 0.41 | 0.30 | 0.41 | 0.04 | 0.0151 | 0.0099 | 0.00274 | 0.00167 |
| self_attn.o_proj | 0.81 | 0.45 | 0.22 | 0.10 | 0.1132 | 0.0938 | 0.02094 | 0.01442 |
| self_attn.q_proj | 0.37 | 0.28 | 0.19 | 0.04 | 0.0186 | 0.0133 | 0.00328 | 0.00223 |
| self_attn.v_proj | 0.36 | 0.27 | 0.14 | 0.04 | 0.1708 | 0.1266 | 0.03268 | 0.02126 |

H-A2 (Spearman across linears, rot=none): predictor vs measured relative distortion

| predictor | GPTQ b2 | GPTQ b3 | GPTQ b4 | RTN b2 | RTN b3 |
|---|---|---|---|---|---|
| pred D_unif (n*m*AM*2^-2b / trWHW) | 0.98 | 0.98 | 0.98 | 0.94 | 0.94 |
| gap@2 (wf vs uniform) | -0.24 | -0.21 | -0.21 | -0.11 | -0.09 |
| R_crit q05 | 0.08 | 0.08 | 0.08 | 0.25 | 0.24 |
| AM/GM bits | -0.24 | -0.21 | -0.21 | -0.11 | -0.09 |

Operational loss of GPTQ-g128 vs ideal Gaussian uniform-rate SIC, 1/2 log2(D_meas/D_ideal) bits (median [p10,p90]):

- none: b2: 1.12 [1.02,1.18]; b3: 0.87 [0.76,0.98]; b4: 0.77 [0.65,0.89]
- haar:0: b2: 1.06 [1.05,1.12]; b3: 0.77 [0.77,0.78]; b4: 0.66 [0.65,0.67]

Rotation effect: fraction of linears where Haar rotation lowers GPTQ distortion

- b=2: rotation helps in 100% of linears; median Δ = -0.143 bit (below R_crit_q05: n=0, median +nan; above: n=56, median -0.143)
- b=3: rotation helps in 100% of linears; median Δ = -0.200 bit (below R_crit_q05: n=0, median +nan; above: n=56, median -0.200)
- b=4: rotation helps in 100% of linears; median Δ = -0.202 bit (below R_crit_q05: n=0, median +nan; above: n=56, median -0.202)
- GPTQ beats RTN at b=2 in 100% of linears (rot=none)
- GPTQ beats RTN at b=3 in 100% of linears (rot=none)

## E4 Llama-3.2-1B: operational loss of fixed-rate GPTQ, 8 layers

Loss = 1/2 log2(D / D_RD) in bits, D_RD = m * sum_k s_k * 2^-2b (Gaussian rate-distortion, uniform rate). Lloyd = Gaussian fixed-rate scalar floor. Median over linears [p10,p90].

| rot | b | Lloyd floor | GPTQ min-max | GPTQ MSE-clip | feedback-aware min-max | feedback-aware MSE | GPTQ LUT (Lloyd levels) | RTN min-max | clamp % | var inflation |
|---|---|---|---|---|---|---|---|---|---|---|
| none | 2 | 0.46 [0.46,0.46] | 1.12 [1.07,1.19] | 0.67 [0.62,0.76] | 1.13 [1.08,1.22] | 0.71 [0.65,0.83] | 0.58 [0.54,0.66] | 1.55 [1.44,1.93] | 0.07 | 1.09 |
| none | 3 | 0.57 [0.57,0.57] | 0.87 [0.81,0.99] | 0.67 [0.63,0.75] | 0.87 [0.82,0.99] | 0.70 [0.66,0.80] | 0.58 [0.54,0.66] | 1.35 [1.23,1.75] | 0.03 | 1.02 |
| none | 4 | 0.64 [0.64,0.64] | 0.76 [0.71,0.88] | 0.69 [0.63,0.79] | 0.76 [0.71,0.88] | 0.72 [0.67,0.82] | 0.55 [0.51,0.62] | 1.25 [1.13,1.66] | 0.03 | 1.00 |
| haar:0 | 2 | 0.46 [0.46,0.46] | 1.06 [1.05,1.12] | 0.59 [0.58,0.63] | 1.07 [1.05,1.14] | 0.62 [0.60,0.66] | 0.49 [0.48,0.52] | 1.62 [1.44,1.95] | 0.08 | 1.08 |
| haar:0 | 3 | 0.57 [0.57,0.57] | 0.78 [0.77,0.78] | 0.57 [0.55,0.58] | 0.78 [0.77,0.78] | 0.59 [0.59,0.60] | 0.51 [0.48,0.51] | 1.40 [1.21,1.73] | 0.03 | 1.01 |
| haar:0 | 4 | 0.64 [0.64,0.64] | 0.66 [0.65,0.67] | 0.59 [0.57,0.59] | 0.67 [0.65,0.67] | 0.62 [0.61,0.62] | 0.48 [0.46,0.49] | 1.29 [1.12,1.63] | 0.03 | 1.00 |

## E2 sequential quantization, WikiText-2 PPL (ctx 2048)

| model | method | bits | g | rot | eff bits | PPL | quant h | eval h |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-0.6B | fp | None | 128 | none | 32.000 | 20.953 | 0.00 | 1.00 |
| Qwen/Qwen3-0.6B | tiered | None | 128 | none | 2.417 | 5972.329 | 2.47 | 1.29 |
| Qwen/Qwen3-0.6B | tiered | None | 128 | none | 2.132 | 96393.039 | 1.58 | 0.79 |
| Qwen/Qwen3-0.6B | tiered | None | 128 | none | 2.416 | 52965.238 | 2.32 | 1.17 |
| Qwen/Qwen3-0.6B | rtn | 4 | 128 | none | 4.156 | 25.686 | 0.00 | 0.99 |
| Qwen/Qwen3-0.6B | gptq | 3 | 128 | haar:0 | 3.148 | 35.016 | 1.56 | 0.82 |
| Qwen/Qwen3-0.6B | gptq | 3 | 128 | none | 3.148 | 53.759 | 2.22 | 1.18 |
| Qwen/Qwen3-0.6B | gptq_lut | 3 | 128 | none | 3.148 | 39.426 | 2.24 | 1.18 |
| Qwen/Qwen3-0.6B | rtn | 3 | 128 | none | 3.148 | 103.091 | 0.00 | 1.20 |
| unsloth/Llama-3.2-1B | fp | None | 128 | none | 32.000 | 9.750 | 0.00 | 1.53 |
| unsloth/Llama-3.2-1B | gptq | 4 | 128 | none | 4.156 | 60.297 | 3.85 | 1.53 |
| unsloth/Llama-3.2-1B | gptq_lut | 2 | 128 | none | 2.141 | 284.404 | 3.51 | 1.34 |
| unsloth/Llama-3.2-1B | gptq_mse | 2 | 128 | none | 2.141 | 396.105 | 3.80 | 1.49 |
