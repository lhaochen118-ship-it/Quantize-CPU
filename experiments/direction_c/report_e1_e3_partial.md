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

## E3 Qwen3-0.6B: tiered vs uniform GPTQ, per linear (non-sequential), 14 layers

Δ = 1/2 log2(D_tiered / D_uniform-at-same-bits) in bits (negative = tiered better); uniform at R=2.5 is time-sharing (linear in D) of uniform b2/b3 at the tiered layer's own eff bits. Median [p10,p90], % linears improved, and Δ of summed relD.

| variant | R | eff bits (median) | median Δ [p10,p90] | % improved | Δ on total |
|---|---|---|---|---|---|
| tier0234_meas | 2.14062 | 2.118 | +0.004 [-0.084,+0.051] | 46% | +0.004 |
| tier0234_meas | 2.5 | 2.393 | -0.055 [-0.147,+0.020] | 81% | -0.050 |
| tier0234_meas | 3.14844 | 3.148 | +0.000 [-0.037,+0.000] | 11% | -0.003 |
| tier0234_model | 2.14062 | 2.125 | +0.000 [-0.090,+0.043] | 49% | -0.003 |
| tier0234_model | 2.5 | 2.393 | -0.061 [-0.155,+0.014] | 84% | -0.057 |
| tier0234_model | 3.14844 | 3.148 | +0.000 [-0.044,+0.000] | 12% | -0.003 |
| tier0248_meas | 2.14062 | 2.141 | +0.000 [-0.042,+0.016] | 19% | +0.001 |
| tier0248_meas | 2.5 | 2.393 | +0.026 [-0.048,+0.061] | 31% | +0.013 |
| tier0248_meas | 3.14844 | 3.148 | +0.629 [+0.393,+0.692] | 3% | +0.643 |
| tier0248_model | 2.14062 | 2.141 | +0.000 [-0.037,+0.019] | 20% | +0.001 |
| tier0248_model | 2.5 | 2.393 | +0.024 [-0.048,+0.056] | 33% | +0.012 |
| tier0248_model | 3.14844 | 3.148 | +0.633 [+0.395,+0.698] | 4% | +0.642 |
| tier248_meas | 2.14062 | 2.141 | +0.000 [+0.000,+0.000] | 0% | +0.000 |
| tier248_meas | 2.5 | 2.393 | +0.019 [-0.129,+0.050] | 36% | +0.009 |
| tier248_meas | 3.14844 | 3.148 | +0.629 [+0.271,+0.691] | 4% | +0.643 |
| tier248_model | 2.14062 | 2.141 | +0.000 [+0.000,+0.000] | 0% | +0.000 |
| tier248_model | 2.5 | 2.393 | +0.018 [-0.129,+0.048] | 35% | +0.009 |
| tier248_model | 3.14844 | 3.148 | +0.630 [+0.269,+0.697] | 4% | +0.642 |
- mlp.down_proj: tiers used by tier0234_meas_R2.5: {'0': 46, '2': 81, '3': 208, '4': 1}
- mlp.gate_proj: tiers used by tier0234_meas_R2.5: {'0': 4, '2': 72, '3': 36, '4': 0}
- mlp.up_proj: tiers used by tier0234_meas_R2.5: {'0': 15, '2': 39, '3': 56, '4': 2}
- self_attn.k_proj: tiers used by tier0234_meas_R2.5: {'0': 10, '2': 54, '3': 48, '4': 0}
- self_attn.o_proj: tiers used by tier0234_meas_R2.5: {'0': 41, '2': 36, '3': 132, '4': 15}
- self_attn.q_proj: tiers used by tier0234_meas_R2.5: {'0': 6, '2': 66, '3': 40, '4': 0}
- self_attn.v_proj: tiers used by tier0234_meas_R2.5: {'0': 15, '2': 39, '3': 56, '4': 2}

## E2 sequential quantization, WikiText-2 PPL (ctx 2048)

| model | method | bits | g | rot | eff bits | PPL | quant h | eval h |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-0.6B | fp | None | 128 | none | 32.000 | 20.953 | 0.00 | 1.00 |
| Qwen/Qwen3-0.6B | rtn | 4 | 128 | none | 4.156 | 25.686 | 0.00 | 0.99 |
| Qwen/Qwen3-0.6B | rtn | 3 | 128 | none | 3.148 | 103.091 | 0.00 | 1.20 |
