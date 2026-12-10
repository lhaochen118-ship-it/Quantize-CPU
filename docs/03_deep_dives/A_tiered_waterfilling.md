# Hướng A (chính) — Tiered Waterfilling

**Tên làm việc của paper:** *Below the Water Level: A Rate–Distortion Account of the Low-Bit Cliff in LLM Quantization,
and Hardware-Native Tiered Quantization*

> Câu hỏi trung tâm: **Vì sao các mô hình lượng tử hoá bằng định dạng chuẩn sụp đổ ở khoảng 2–3 bit, và liệu có thể vượt qua
> "vách" đó chỉ bằng các định dạng mà phần cứng hiện có đã hỗ trợ (INT2/INT4/INT8/FP4/FP8), không cần VQ/trellis/mã hoá entropy?**

---

## 1. Phân tích bản chất bài toán

### 1.1 Mô hình hoá (mức lớp)
Một lớp tuyến tính `y = W x`, với `W ∈ R^{m×n}` và `Σ = E[x xᵀ] = L Lᵀ` (Cholesky, theo thứ tự cột GPTQ).
Méo dạng đầu ra là `D(Ŵ) = E‖(W − Ŵ)x‖² = ‖(W − Ŵ) L‖_F²`.

Theo góc nhìn successive interference cancellation (GPTQ ≡ Babai nearest plane, 2507.18553): cột `k` được lượng tử hoá kèm
error feedback; méo dạng đóng góp tỉ lệ với `L_kk²`. Đặt **phương sai hiệu dụng** của cột `k` là `s_k = L_kk² · σ²_{w,k}`
(σ²_{w,k} là phương sai phần "đổi mới" (innovation) của trọng số cột k sau feedback, xấp xỉ bằng phương sai trọng số).

**Reverse waterfilling (Gaussian, mã hoá lý tưởng):** với mực nước θ,
`R_k(θ) = max(0, ½ log₂(s_k/θ))`, `D_k(θ) = min(θ, s_k)`, `R = (1/n) Σ_k R_k`.

**Cấp phát đều** (đúng như định dạng phần cứng) ở rate R: `D_unif(R) ≈ c_Q(R) · Σ_k s_k · 2^{−2R}`,
trong đó `c_Q(R)` là hệ số thất thoát vận hành của quantizer vô hướng thật (≈ πe/6 ở rate cao; lớn hơn nhiều ở 1–2 bit, cộng thêm chi phí scale theo nhóm).

### 1.2 Ba hệ quả có thể kiểm chứng
1. **Rate cao (mọi s_k > θ):** `D_unif / D_wf = AM(s)/GM(s)`, tức khoảng cách **hằng số** ½·log₂(AM/GM) bit.
   Điều này khớp với 2611.01669 (GPTQ cần thêm ½·log₂(AM/GM) bit) và giải thích vì sao W4 đã gần tối ưu, nhất là khi rotation làm AM/GM → 1.
2. **Rate tới hạn:** `R_crit = (1/n) Σ_k ½ log₂(s_k / s_min)`. Khi R < R_crit, waterfilling cho **0 bit** những cột có s_k < θ,
   còn cấp phát đều vẫn trả bit cho chúng. Khoảng cách **không còn hằng số mà tăng nhanh** khi R giảm. Cộng thêm việc `c_Q(R)` của quantizer
   vô hướng thật xấu đi mạnh ở 1–2 bit, ta có **giả thuyết vách (cliff hypothesis)**: vách 2–3 bit quan sát được là hệ quả của R < R_crit.
3. **Đảo chiều rotation ở rate thấp:** Hadamard/random rotation làm s_k đồng đều (AM/GM → 1), nên tốt cho cấp phát đều. Nhưng nó cũng **xoá cấu trúc**
   mà waterfilling khai thác (s_min bị kéo lên, R_crit giảm, nhưng tổng D ở rate thấp không giảm bằng tập trung năng lượng + tiering).
   Dự đoán: dưới R_crit, "không rotate (hoặc KLT) + tiering" thắng "Hadamard + cấp phát đều". Đây là phiên bản có định lượng của "Great Inversion" (2608.25188).

### 1.3 Mức mô hình
Định lý tuyến tính HIGGS: `ΔL ≈ Σ_ℓ c_ℓ D_ℓ`. Nếu đúng, waterfilling mở rộng thành **một mực nước toàn cục** cho mọi lớp sau khi chuẩn hoá theo `c_ℓ`.
HIGGS chỉ được kiểm chứng ở 3–8 bit. **Giả thuyết phụ:** sai lệch tuyến tính ở < 3 bit trùng với vùng R < R_crit, khi méo dạng không còn nhỏ.
Khi đó cần trọng số theo KL (YAQA) hoặc Fisher (Unified Hessian PTQ, 2610.40345) thay cho c_ℓ cố định.

### 1.4 Hiện thực hoá bằng phần cứng: K tầng rời rạc
Tập tầng `B = {0, b₁, …, b_K}`, ví dụ {0 (cắt bỏ có bù lỗi), INT2, INT4 hoặc FP4, INT8 hoặc FP8}. Mỗi tầng có distortion vận hành
`δ(b)` đo thật trên quantizer phần cứng (kể cả group scale). Bài toán:

`min Σ_k s_k δ(b_k)   s.t.  Σ_k bits(b_k) + overhead ≤ nR`

Đây là multiple-choice knapsack lồi: giải bằng Lagrangian `b_k = argmin_b s_k δ(b) + λ·bits(b)`, tối ưu tới mức sai khác một cột trên bao lồi.

**Cần chứng minh:**
- **Mệnh đề A1:** mức thất thoát rate do rời rạc hoá với K tầng cách nhau Δ bit bị chặn trên bởi một hàm của Δ và phân bố của ½ log₂ s_k (trường hợp xấu nhất theo time-sharing là ½ log₂((2^Δ + 2^{−Δ})/2); trường hợp trung bình nhỏ hơn nhiều khi các s_k trải rộng).
- **Mệnh đề A2:** tầng 0 cùng error feedback tương đương structured pruning kiểu OBS/SparseGPT. Từ đó GPTQ (một tầng), SparseGPT (tầng 0 + tầng FP16), low-rank + quant
  (SVDQuant, ResQ: tầng cao trên không gian con) và Bayesian Bits đều là **các nghiệm cục bộ của cùng một bài toán waterfilling**.

**Ràng buộc triển khai** (định nghĩa sẵn để thuật toán tôn trọng):
- **Hoán vị cột miễn phí** cho `down_proj` (hoán vị đồng thời hàng của gate/up) và cho `o_proj` (trong phạm vi head, hoán vị hàng của v_proj).
  Với QKV và gate/up (dùng chung đầu vào RMSNorm), tầng của cột được **chia sẻ**: gộp [Wq; Wk; Wv] và [Wgate; Wup] thành một lớp khi cấp phát; kernel RMSNorm xuất vector đã hoán vị.
- **Độ mịn:** khối 32/64/128 cột thẳng hàng với group scale.
- **GPU:** `y = W₈x₈ + W₄x₄ + W₂x₂` bằng 2–3 GEMM chuẩn (Marlin/Machete cho INT4, BitBLAS cho INT2, INT8 có sẵn) hoặc một kernel split-K theo tầng. Tầng 0 thì **giảm cả tính toán**.
- **Hexagon NPU:** Split → MatMul theo tầng (INT8/INT4/INT2 weight, A16) → Add; INT2/INT4/INT8 mixed precision được hỗ trợ native trên 8 Elite Gen 5. Đo overhead mỗi op qua AI Hub.

---

## 2. Phương pháp hiện có và giới hạn (định vị)

| Nhóm | Đại diện | Vì sao chưa giải quyết |
|---|---|---|
| Rounding tốt hơn, bit đều | GPTQ, GPTAQ, Qronos, YAQA, Babai | Đúng tới ~0.1 bit ở rate cao; không xử lý được R < R_crit vì giả định bit đều |
| Rotation/transform | QuaRot, SpinQuant, FlatQuant, OptRot | Làm phẳng phổ, tốt cho bit đều, nhưng theo giả thuyết A là phản tác dụng dưới R_crit |
| Waterfilling lý tưởng | WaterSIC, HRQMM-II | Mã hoá entropy, không có định dạng phần cứng; tác giả nói rate thấp còn mở |
| VQ/trellis/lattice | QTIP, AQLM, LLVQ, CurveTQ, NestQuant | Thắng nhờ space-filling gain (≤ 0.25 bit) và shaping, nhưng không có tensor core và giải mã đắt trên NPU |
| Mixed precision heuristic | SliM-LLM, MicroMix, ResQ, EvoPress, Bayesian Bits, MxMoE | Không có lý thuyết R_crit; không có tầng 0 có bù lỗi; tiêu chí cấp phát là heuristic |
| Low-rank + quant | SVDQuant, SERQ, FLRQ, ARHQ | Nhánh low-rank cố định; không liên hệ với nghiệm tối ưu |
| QAT/fine-tune ở 2 bit | PV-Tuning, EfficientQAT, ParetoQ, RelaxQAT | Đắt; **trực giao** (tiered có thể làm khởi tạo cho QAT) |

---

## 3. Giả thuyết nghiên cứu (mỗi giả thuyết có thẻ trong `state/hypotheses/`)

| ID | Giả thuyết | Dự đoán định lượng | Thí nghiệm bác bỏ rẻ nhất |
|---|---|---|---|
| H-A1 | R_crit tính từ phổ dự đoán vị trí vách | Trung vị R_crit giữa các lớp ∈ [1.5, 3] bit; bit-width mà tại đó PPL tăng > 2× FP16 nằm trong ±0.5 bit của R_crit tổng hợp, trên ≥ 3 họ model | Chỉ cần thống kê từng lớp + quét GPTQ đều (E-A1, E-A2) |
| H-A2 | Khoảng cách D_unif/D_wf dự đoán sai số thật của từng lớp | Spearman ≥ 0.7 giữa Δ dự đoán và méo dạng GPTQ đo được ở 2–3 bit | E-A2 |
| H-A3 | Tiered (K = 3–4, kernel chuẩn) vượt cấp phát đều ở cùng bits/weight hiệu dụng | Ở 2.0–2.5 bit, thu hẹp ≥ 30% khoảng cách PPL/KL tới FP16 so với GPTQ-g128 tốt nhất (có/không rotation) | E-A3 |
| H-A4 | Tầng 0 đóng góp phần lớn lợi ích ở rate thấp | 5–20% số cột ở tầng 0 khi R = 2; bỏ tầng 0 làm mất ≥ 40% lợi ích | E-A4 (ablation) |
| H-A5 | Đảo chiều rotation | Dưới R_crit: "KLT/không rotate + tiered" thắng "Hadamard + đều" và thắng "Hadamard + tiered" | E-A4 |
| H-A6 | Mực nước toàn cục (giữa các lớp) thắng mực nước từng lớp | Thêm ≥ 10% thu hẹp khoảng cách | E-A4 |
| H-A7 | Cơ chế của "low-bit favors undertrained" | Trên các checkpoint OLMo 2 / Pythia theo số token: R_crit và AM/GM thay đổi đơn điệu và giải thích ≥ 50% phương sai suy giảm PTQ | E-A9 |
| H-A8 | Lợi ích thực trên phần cứng | Ở cùng accuracy: token/Joule trên Hexagon ≥ 1.3× W4A16 đều; decode batch 1 trên GPU ≥ 1.2× W4A16 Marlin | E-A6 |

---

## 4. Lộ trình thí nghiệm (có cổng kill/go)

| Giai đoạn | Thí nghiệm | Model | Chi phí | Cổng |
|---|---|---|---|---|
| **S0 (tuần 1)** | **E-A0** Tái hiện GPTQ/AWQ/QuaRot; dựng bộ thu Σ, Hessian, s_k; unit test cho format INT2/4/8, MXFP4, NVFP4 | Llama-3.2-1B, Qwen3-1.7B | 30 GPU-h | Sai lệch ≤ 0.1 PPL so với số công bố |
| **S1 (tuần 1–2)** | **E-A1** Phổ s_k, AM/GM, R_crit cho mọi lớp của 12 model (Llama-3.x 1B–70B, Qwen3 0.6B–32B, Gemma3 1B–27B, OLMo2) | 12 model | 60 GPU-h (chỉ forward) | — (dữ liệu nền) |
| | **E-A2** Quét GPTQ đều ở 1.5–4 bit; đo D thật từng lớp, PPL, KL; tìm vị trí vách | 6 model | 120 GPU-h | **Go/Adjust H-A1, H-A2** |
| **S2 (tuần 2–4)** | **E-A3** Tiered GPTQ v1 (Lagrangian, khối 128 cột, tầng {0,2,4,8}) ở 2.0/2.25/2.5/3.0 bit | 4 model ≤ 8B | 150 GPU-h | **G2/G3: H-A3** (≥ 30% thu hẹp) |
| **S3 (tuần 4–7)** | **E-A4** Ablation: tập tầng, độ mịn, δ vận hành vs lý tưởng, rotation (none/Hadamard/KLT), mực nước toàn cục vs từng lớp, thứ tự feedback | 3 model | 250 GPU-h | Xác nhận H-A4–A6 |
| | **E-A5** Lý thuyết: chứng minh A1/A2 và hệ quả 1–3; kiểm chứng giả định (Gaussianity của s_k, phân phối của innovation) | — | 0 | Định lý + kiểm chứng số |
| **S4 (tuần 6–10)** | **E-A6** Hệ thống: kernel GPU (tổng các GEMM, sau đó fused split-K), đo decode batch 1–64; Hexagon qua AI Hub: latency + năng lượng | Llama-3.2-3B, Qwen3-4B/8B | 200 GPU-h + thiết bị | H-A8 |
| | **E-A7** Main results so với SOTA: GPTQ, AWQ, OmniQuant/EfficientQAT, SliM-LLM, MicroMix, D²Quant, Q-Palette; mốc tham chiếu QTIP/AQLM/LLVQ (VQ) và WaterSIC (entropy-coded) | 3 họ × 2 quy mô (thêm 70B nếu có tài nguyên) | 600 GPU-h | G4 |
| **S5 (tuần 8–12)** | **E-A8** Tổng quát hoá: (i) MoE Qwen3-30B-A3B, tầng theo expert + mực nước giữa các expert; (ii) checkpoint gốc INT4 (Gemma 3 QAT) → tiered 2.x bit, so với GSQ; (iii) activation-tier (mở rộng ResQ) cho W4A4; (iv) DiT (FLUX) weight-only | 4 thiết lập | 500 GPU-h | — |
| | **E-A9** Cơ chế scaling: R_crit/AM/GM theo số token trên checkpoint OLMo 2 / Pythia | 2 họ × 10 checkpoint | 80 GPU-h | H-A7 |
| | **E-A10** Đánh giá quỹ đạo dài (dùng chung hạ tầng hướng B): reasoning và long context; chi phí trên câu trả lời đúng | R1-Distill-7B/14B, Qwen3-8B | 400 GPU-h | Đảm bảo không vỡ trên tác vụ dài |

**Phân tích độ nhạy:** kích thước và nguồn calibration, kích thước khối, tập tầng, giá trị khởi tạo λ, seed.
**Phân tích khả năng mở rộng:** 0.6B → 32B (→ 70B); rate 1.5 → 4 bit; số tầng K = 2..5.
**Failure cases cần tìm chủ động:** model đã rotate sẵn hoặc đã QAT; lớp có phổ phẳng (R_crit thấp, ví dụ một số lớp attention); MoE expert hiếm được kích hoạt; INT2 với group scale lớn.

---

## 5. Các trường hợp thất bại có thể xảy ra và phương án

| Rủi ro | Dấu hiệu sớm | Phương án |
|---|---|---|
| R_crit thực tế < 1 bit (vách không do waterfilling) | E-A1 | Chuyển giải thích vách sang `c_Q(R)` (quantizer vô hướng xấu đi ở rate thấp) + group overhead; tiering vẫn có thể thắng nhờ dồn bit, nhưng lý thuyết phải đổi. Ghi negative result |
| Tiered không thắng GPTQ đều + rotation ở 2.25 bit | E-A3 | Kiểm tra bằng oracle (cấp phát theo D thật thay vì s_k ước lượng); nếu oracle cũng không thắng → Kill phương pháp, giữ phân tích như một analysis paper ngắn và chuyển trọng tâm sang hướng B |
| Ràng buộc hoán vị/chia sẻ tầng làm mất phần lớn lợi ích | E-A4 | Dùng hoán vị toàn cục của residual stream (giống fuse rotation của QuaRot); hoặc tầng theo khối không hoán vị |
| Overhead của nhiều GEMM nhỏ ăn hết lợi ích tốc độ | E-A6 | Kernel fused split-K; giới hạn K = 2–3; định vị lợi ích theo bộ nhớ/năng lượng |
| Bị scoop (nhóm WaterSIC/IST/Qualcomm ra paper tương tự) | Theo dõi hằng tuần | Quy trình scoop; điểm khác biệt dự phòng: lý thuyết vách + NPU + checkpoint gốc low-bit |
| VQ (QTIP/LLVQ) vẫn tốt hơn rõ rệt về accuracy | E-A7 | Định vị là "Pareto tốt nhất trong nhóm định dạng native"; so token/Joule; thử tiered + VQ ở tầng thấp (hai hướng không loại trừ nhau) |

---

## 6. Đầu ra mong đợi
1. Phân tích phổ của 12+ model với dữ liệu công khai (R_crit, AM/GM theo lớp), kèm hình "vách" được dự đoán và được đo.
2. Định lý: khoảng cách rate cao, rate tới hạn, cận thất thoát do rời rạc hoá K tầng, quan hệ thống nhất với pruning và low-rank.
3. Thuật toán `TieredGPTQ` (cùng chi phí với GPTQ), xuất ra `compressed-tensors` với scheme mixed per-block, cùng kernel GPU và graph QNN.
4. Bảng main results, ablation, Pareto (accuracy theo bits, theo Joule) trên GPU và Hexagon.
5. Plugin cho llm-compressor và recipe cho AIMET.

## 7. Tiêu chí chất lượng (để tự đánh giá trước G4)
- Lý thuyết **dự đoán trước** kết quả (pre-registered trong thẻ giả thuyết) chứ không phải giải thích hậu kiểm.
- Thắng ở cùng bits/weight hiệu dụng (tính cả scale, metadata tầng, hoán vị).
- Kết quả đúng trên ≥ 3 họ model và trên tác vụ dài (reasoning/long context), không chỉ PPL.
- Có số đo phần cứng thật (GPU và NPU).
