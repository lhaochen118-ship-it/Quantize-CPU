# PHẦN III — PROPOSED METHODS

## 16. Proposed Research Frameworks

**Framework F★: Selection-Aware Rate–Distortion (SARD).** Bộ mã hoá E: X → codes và bộ ước lượng điểm ŝ(q, code) được chọn để cực tiểu *tổn thất lựa chọn*, không phải MSE:

  L_sel(E) = E_q [ 1 − recall@k(q; E) ]  ≈  E_q [ Σ_j w_j(q) · P(sign(ŝ_j − τ̂_k) ≠ sign(s_j − τ_k)) ],

trong đó w_j(q) tập trung vào các item gần τ_k(q). Khung này có ba "nút điều khiển" độc lập về cấu trúc:

| Nút | Câu hỏi | Mặc định hiện nay | SARD đề xuất |
|---|---|---|---|
| **Chiều** (transform + bit/chiều) | Bit đi vào chiều nào? | Xoay ngẫu nhiên / PCA dữ liệu | Joint basis Σ_q/Σ_x + waterfilling (hướng B của repo) |
| **Clip / ước lượng** | Toạ độ lớn được xử lý thế nào? | Clip tối ưu MSE; bộ ước lượng chệch | Clip cực tiểu σ∂ (recall-optimal); hiệu chỉnh β |
| **Item** (bit/vector) | Bit đi vào vector nào? | Đều | Theo propensity π_j (BTQ-item) |

**Framework phụ F2: Decision-flip theory cho phép chọn trong LLM.** Cùng định luật σ∂ cho LM head top-1, attention top-k, MoE routing (BC6). Chỉ dùng làm thí nghiệm tổng quát hoá.

**Framework phụ F3: c_Q accounting** cho PTQ LLM (BC5). Đóng hướng C.

## 17. Candidate Methods (14 phương pháp)

| ID | Tên | Nút | Mô tả ngắn | Phụ thuộc | Nhãn |
|---|---|---|---|---|---|
| M1 | **RC-Clip** (recall-optimal clip) | Clip | Tìm κ* trên tập học: cực tiểu σ̂∂ hoặc cực đại recall@k trên 1k query học | Không | [PE] |
| M2 | **PV-Clip** | Clip | Phạm vi clip theo vector: α_j = κ·quantile_{1−ε}(|y_j|) lưu 1 float/vector | Không | [RH] |
| M3 | **β-Debias** | Ước lượng | ŝ ← (ŝ − α̂)/(1 + β̂), α̂, β̂ hồi quy e theo s gần τ trên tập học | Không | [RH] |
| M4 | **BTQ-item (analytic)** | Item | Bit theo item b_j = f(π_j), π_j giải tích; ràng buộc mean(b_j) = B | M1 tùy chọn | [PE] |
| M5 | **BTQ-item (empirical)** | Item | π_j từ tần suất top-k trên log query | — | [PE] |
| M6 | **BTQ-item (hybrid)** | Item | π_j = λ·π_giải tích + (1−λ)·π_thực nghiệm, λ theo kích thước log | — | [RH] |
| M7 | **BTQ-cluster** | Item | π theo cụm IVF thay vì theo item: lưu trữ đơn giản | IVF | [RH] |
| M8 | **BTQ-full** | Tất cả | Joint basis + RC-Clip + BTQ-item | M1, M4 | [RH] |
| M9 | **σ∂-Select** | Đánh giá | Chọn quantizer/cấu hình bằng σ̂∂ trên 1% dữ liệu | — | [RH] |
| M10 | **σ∂-Rerank** | Truy vấn | Số ứng viên rerank k' = k + z·σ̂∂·ρ̂(τ)·n | — | [RH] |
| M11 | **Two-stage residual BTQ** | Item | Item π cao lưu thêm residual code để rerank không cần full precision | M4 | [RH] |
| M12 | **KV-BTQ** | Item | Key nhận bit theo propensity attention, giải tích từ Σ_q của query attention | — | [RH] |
| M13 | **Head-RCClip** | Clip | RC-Clip cho trọng số LM head (top-1 flip) | — | [RH] |
| M14 | **Σ_q-GPTQ database coding** | Chiều | Mã hoá database bằng GPTQ/Babai với Hessian Σ_q | — | [RH] |

## 18. Mathematical Formulation and Derivations

### 18.1 Ký hiệu và giả định

- Database X = {x_j}_{j=1}^n ⊂ ℝ^d. Query q ~ P_q, với trung bình q̄ và hiệp phương sai Σ_q (không giả định P_q = P_x).
- Điểm số s_j = ⟨q, x_j⟩, ước lượng ŝ_j = s_j + e_j. Ngưỡng τ_k(q) là điểm số thứ k.
- **Giả định A1 (biên trơn):** mật độ thực nghiệm của s gần τ_k xấp xỉ hằng ρ_τ trên cửa sổ có độ rộng vài σ.
- **Giả định A2 (sai số có điều kiện):** e_j | s_j = s xấp xỉ N(α + β(s − τ), σ∂²) trong cửa sổ đó. Đây là giả định quan trọng nhất, cần được kiểm bằng X2.3.
- **Giả định A3:** k ≪ n.

### 18.2 Định luật biên (dẫn xuất bậc nhất) [TP]

Với ŝ = s + α + β(s − τ) + ε, thứ tự của ŝ trùng thứ tự của s̃ = s + ε/(1 + β) (với 1 + β > 0), vì phép biến đổi affine đồng biến không đổi thứ hạng.

Một item thật trong top-k có s = τ + g với g > 0. Nó bị loại khi bị item ngoài top-k vượt qua. Theo A1, số kỳ vọng item ngoài top-k vượt lên trên ngưỡng mới bằng ρ_τ · E[(ε/(1+β))⁺] ≈ ρ_τ σ̃/√(2π), với σ̃ = σ∂/|1 + β|. Lập luận đối xứng cho số item trong top-k bị tụt xuống. Từ đó:

  1 − recall@k ≈ c · ρ_τ · σ̃ / k   (chế độ nhiễu nhỏ),

trong đó c là hằng số phụ thuộc hình dạng. Ngoài chế độ nhiễu nhỏ, biểu thức đóng R_hom(σ̃) được tính bằng mô phỏng trên chính (q, X) với nhiễu Gaussian i.i.d. Hệ quả:

- **(i)** Mọi quantizer cho cùng σ̃ thì cho cùng recall, tới bậc nhất.
- **(ii)** MSE chỉ dự đoán được recall khi σ̃² ≈ MSE, tức khi sai số độc lập với điểm số và đồng nhất.
- **(iii)** Coupling dương (|e| lớn khi s lớn) làm tăng σ̃ tại biên trên của phân phối điểm.

**Giới hạn đã biết:** dự đoán bị chệch thấp khoảng 0.07 trong `sim1b`. Có ba nguồn khả dĩ cần kiểm:

- σ∂ biến thiên giữa các query, và theo bất đẳng thức Jensen, R_hom(E σ) ≠ E R_hom(σ);
- ε có đuôi nặng hơn Gaussian (vi phạm A2);
- cửa sổ ước lượng quá rộng.

Bản hiệu chỉnh đề xuất là tính R_hom theo từng query với σ̃(q), rồi mới lấy trung bình (X2.5).

### 18.3 Vì sao clip tối ưu MSE làm tăng σ∂ [TP]

Sau khi xoay Haar, mỗi toạ độ y_ji ≈ N(0, ‖x_j‖²/d), coi như độc lập theo bậc nhất. Lượng tử hoá với clip α sinh hai loại sai số:

- **Làm tròn:** e_round, gần đồng nhất, phương sai Δ²/12.
- **Clip:** e_clip,ji = −sign(y_ji)(|y_ji| − α)⁺. Sai số này luôn hướng về 0, tức là co ngót.

Đóng góp của clip vào ŝ_j − s_j bằng Σ_i q̃_i e_clip,ji. Vì các toạ độ bị clip là những toạ độ có |y_ji| lớn, mà các toạ độ đó lại đóng góp nhiều vào s_j khi item căn chỉnh với q, ta có Cov(e_clip, s) < 0. Do đó β < 0 và |β| tăng khi α giảm. Đồng thời phương sai phần dư tại biên tăng, vì khối lượng clip biến thiên mạnh giữa các item gần biên.

Clip tối ưu MSE cân bằng Δ²/12 với E[(|y| − α)⁺²] trên *toàn bộ* toạ độ. Clip tối ưu recall phải cân bằng trên toạ độ của *các item gần biên*. Các item này nằm ở đuôi của phân phối điểm, và toạ độ của chúng lớn hơn trung bình. Vậy:

  **Dự đoán [TP]:** κ* = α*_recall / α*_MSE > 1. κ* tăng khi query càng căn chỉnh với các hướng có phương sai dữ liệu lớn (OOD mạnh), và tăng khi k nhỏ.

Đây là dự đoán định tính có thể bác bỏ bằng H★4 và H16.

### 18.4 Cấp phát bit theo item (BTQ-item) [TP]

**Propensity.** Với q ~ N(q̄, Σ_q):

  s_j ~ N(m_j, r_j²),  m_j = q̄ᵀx_j,  r_j² = x_jᵀΣ_q x_j.

Một item gây lỗi khi nó nằm gần biên. Trọng số biên của nó là

  w_j = E_q[φ_σ(s_j − τ)] ≈ φ((τ − m_j)/√(r_j² + σ²)) / √(r_j² + σ²),

tức mật độ để s_j rơi vào cửa sổ biên. Xấp xỉ thô hơn là π_j = Φ̄((τ − m_j)/r_j). Trong mô phỏng, xếp hạng bằng π_j cho kết quả tốt; dùng w_j đúng hơn về lý thuyết và cần so sánh trong X3.2.

**Bài toán cấp phát.** Dưới mô hình sai số rate cao, Var(e_j | b_j) = c·‖x_j‖²_Σq · 2^{−2b_j}. Bài toán là

  min_{b_j} Σ_j w_j · ‖x_j‖²_{Σ_q} · 2^{−2b_j}  s.t.  (1/n) Σ_j b_j = B,  b_j ∈ {b_min, …, b_max}.

Lời giải liên tục là reverse waterfilling:

  b_j = B + ½ log₂(ν_j / GM(ν)),  ν_j = w_j ‖x_j‖²_{Σ_q},

cắt về [b_min, b_max] và làm tròn bằng thuật toán tham lam. Bài toán chính xác vì hàm δ(b) lồi (dùng lại `allocate_bits` của repo).

**Hệ quả [TP].**

- Lợi ích (bit tiết kiệm) bằng ½ log₂(AM(ν)/GM(ν)). Lợi ích lớn khi ν rất không đồng đều, tức khi w_j tập trung.
- Khi d lớn và query có hạng hiệu dụng cao, r_j ít biến thiên và m_j co về τ, nên w_j phẳng và lợi ích nhỏ. Đây là một giải thích khả dĩ cho thất bại của IVF-TQ ở d = 768 (H11).
- **Dự đoán kiểm được:** lợi ích của BTQ-item tỉ lệ với log(AM/GM) của ν đo trên dữ liệu thật (X3.6).

**Lưu ý trung thực.**

- Mô hình sai số rate cao không đúng ở 1–2 bit; trong mô phỏng, mức bit rời rạc {1, 2, 6} hoạt động tốt hơn lời giải liên tục.
- Cận ½log₂(AM/GM) là *cận theo proxy*, không phải theo recall.

### 18.5 Kết hợp với nút chiều

Nút chiều (joint basis A, waterfilling b_i theo μ_i = a_i s_i) và nút item có thể tách rời dưới mô hình sai số nhân:

  Var(e_j) ≈ c · (Σ_i a_i s_i^{(j)} 2^{−2b_i}) · 2^{−2Δb_j},

với Δb_j là độ lệch bit của item j so với trung bình. Phép tách này chỉ đúng nếu bit theo item được cộng đều trên mọi chiều. Khi đó lợi ích hai nút cộng nhau trong log (H8). Đây là [TP] với giả định mạnh; X3.4 kiểm.

### 18.6 Một mệnh đề có thể chứng minh

**Mệnh đề 1 (bất biến affine).** Nếu ŝ_j = a(q) + b(q)·s_j + ε_j với b(q) > 0 và ε_j độc lập với s_j, thì recall@k của ŝ bằng recall@k của s + ε_j/b(q).

*Chứng minh:* phép biến đổi u ↦ a + b·u đồng biến chặt nên giữ nguyên thứ hạng. ∎

Mệnh đề này tầm thường nhưng là nền cho M3 và cho việc tách β khỏi σ∂.

**Mệnh đề 2 (cận trên tổn thất recall theo σ∂) [cần chứng minh, chưa có].** Dưới A1–A2 với ε Gaussian, E[1 − recall@k] ≤ C·ρ_τσ̃/k + o(σ̃). Phác thảo: tổng hai số hạng Φ̄ theo khoảng cách tới τ, tích phân với mật độ ρ_τ, cho ∫ Φ̄(g/σ̃) dg = σ̃/√(2π). **Chưa được viết chặt chẽ. Không đưa vào bài nếu chưa có chứng minh đầy đủ được kiểm tra độc lập.**

## 19. Algorithms and Pseudocode

### Algorithm 1 — RC-Clip (M1)

```
Input: X (n×d), learn queries Q_L (m×d), bits B, k, grid K = {1.0, 1.25, …, 3.0}
Output: κ*
1  enc_base ← build_encoder(X, B)            # rotation / transform unchanged
2  sample Q_c ⊂ Q_L, |Q_c| = 1000; X_c = X (or 10% subsample + exact GT recomputed)
3  GT ← exact_topk(Q_c, X_c, k)
4  for κ in K:
5      enc ← enc_base.with_clip(κ · α_MSE(B))
6      R[κ] ← recall@k(est_topk(enc.scores(Q_c, enc.encode(X_c)), k), GT)
7  return argmax_κ R[κ]                        # ties → smaller κ
```

Chi phí là |K| lần mã hoá cộng chấm điểm trên tập con. Không cần gradient.

### Algorithm 2 — σ̂∂ estimator (M9)

```
Input: S (true scores, m×n subsample), Ŝ (estimated), k, window w (in units of local score spacing)
1  for each query q:
2      τ ← k-th largest of S[q]
3      W ← { j : |S[q,j] − τ| ≤ h_q },  h_q = score gap spanning ±w·k ranks
4      fit e = α + β(s − τ) on W by least squares → residual var v_q, slope β_q
5      σ̃_q ← sqrt(v_q) / |1 + β_q|
6  return per-query σ̃_q; summary σ̃ = median_q σ̃_q
7  predicted recall = mean_q R_hom(σ̃_q)        # R_hom table from i.i.d. Gaussian noise on same (q, X)
```

### Algorithm 3 — BTQ-item (M4)

```
Input: X, Q_L (only for q̄, Σ_q), B, levels L = {b_min..b_max}, k
1  q̄ ← mean(Q_L); Σ_q ← cov(Q_L) + λI           # shrinkage λ for small m
2  m_j ← q̄ᵀx_j; r_j ← sqrt(x_jᵀ Σ_q x_j)       # O(n d²) or O(n d r) with low-rank Σ_q
3  τ ← median over 1k sampled q of k'-th score  (k' = k or 10k)
4  w_j ← φ((τ − m_j)/sqrt(r_j² + σ0²)) / sqrt(r_j² + σ0²)
5  ν_j ← w_j · r_j²
6  b_j ← greedy_allocate(ν, mean = B, levels L)   # convex δ(b) = 2^{-2b} → exact greedy
7  group items by b_j; encode each group with encoder_b (shared rotation, RC-Clip κ*_b)
8  store: codes per tier, tier id (≤ 3 bits/vector or implicit by layout)
Query:
9  for each tier t: ŝ_t ← encoder_t.scores(q, codes_t)  # same rotated query reused
10 merge, top-k (optionally rerank top-k' with exact vectors)
```

### Algorithm 4 — BTQ-full (M8)

Biến đổi joint basis A (repo `methods.joint_basis`) → waterfilling bit theo chiều cho mức trung bình của từng tầng → RC-Clip theo tầng → BTQ-item. Ở mỗi tầng, cấp phát chiều có thể dùng lại `allocate_bits` với tổng bit = d·b_t.

## 20. Complexity Analysis

| Phương pháp | Huấn luyện | Bộ nhớ thêm | Truy vấn | Ghi chú phần cứng |
|---|---|---|---|---|
| RC-Clip | |K| × (n_c·d·log d + m_c·n_c·d) ≈ vài phút CPU với n_c = 100k | 1 scalar | Không đổi | Giữ nguyên kernel SIMD |
| PV-Clip | O(nd) | 1 float/vector (32/(dB) bit/chiều; d = 200, B = 2: +8%) | Thêm 1 nhân/vector | Như RaBitQ |
| β-Debias | O(m_c n_c) | 2 scalar | Không đổi (affine không đổi thứ hạng trong một query, chỉ có ích khi trộn tầng) | — |
| BTQ-item | O(nd²) hoặc O(ndr) để tính r_j; O(n log n) cấp phát | Tier id: 0 bit nếu lưu theo khối tầng | Tổng qua tầng: không đổi về FLOPs bình quân | Layout theo tầng giữ SIMD; cần β-debias giữa tầng |
| σ∂-Select | O(m_c n_c) | — | — | Công cụ phân tích |
| BTQ-full | Joint basis O(d³) + các mục trên | d² float cho A | Thêm O(d²) mỗi query cho A⁻ᵀq | Như `joint_qaware` |

**Ổn định số.**

- Σ_q ước lượng từ ít query cần shrinkage (Ledoit–Wolf hoặc λI).
- Khi r_j → 0, công thức w_j có σ0² chặn dưới.
- Phép cấp phát tham lam chính xác với δ lồi (repo đã kiểm bằng test).

**Tương thích phần cứng.** Tầng bit khác nhau phải nằm trong các khối bộ nhớ riêng, để mỗi khối dùng một kernel cố định (2-bit, 4-bit, 8-bit LUT). Cách này chuẩn trong FastScan/RaBitQ. Việc trộn điểm số giữa các tầng cần thang đo nhất quán; đây là chỗ β-debias có ích.

## 21. Novelty and Contribution Analysis

| Đóng góp | Trạng thái prior art | Claim cho phép (nếu thực nghiệm qua) | Claim cấm |
|---|---|---|---|
| C1. Phân rã hoán vị level/shape/coupling | Phần: 2609.09854 (close-call risk), ScaNN (loss theo điểm) | "Chúng tôi chỉ ra bằng can thiệp có đối chứng rằng coupling chiếm phần lớn tổn thất recall ở ≥ N dataset" | "Lần đầu chỉ ra MSE ≠ recall" |
| C2. Định luật σ∂ | Phần: flip ~ Φ(−|m|/σ) (2611.27155), flip bound (2609.09854) | "σ∂ dự đoán thứ hạng recall xuyên quantizer với ρ ≥ …" | "Định luật chính xác"; "định lý" khi chưa có chứng minh |
| C3. Co ngót do clip là cơ chế; RC-Clip | NOT FOUND ở dạng này | "Clip tối ưu MSE là dưới tối ưu cho recall; κ* > 1 nhất quán" | Khẳng định cho RaBitQ chính thức nếu chưa kiểm |
| C4. BTQ-item với propensity giải tích | Ý tưởng hot/cold đã có (IVF-TQ, thất bại); recommender | "Propensity giải tích làm cho cấp phát theo item hoạt động mà không cần log, nơi bộ đếm thất bại" | "Lần đầu cấp phát bit theo item" |
| C5. Joint Σ_q/Σ_x (B) | Lý thuyết đã biết | "Áp dụng cho rotation quantizer với OOD" | Mọi claim lý thuyết mới về geomean |
| C6. Tổng quát hoá LLM | VSRAQ, DAR, 2611.27155 | "Cùng chỉ báo σ∂ dự đoán flip top-1" | "Phương pháp PTQ mới cho LLM" |

## 22. Candidate Ranking (14 tiêu chí, thang 0–10)

Tiêu chí (theo yêu cầu): 1 Novelty · 2 Scientific Impact · 3 Theoretical Depth · 4 Empirical Potential · 5 NeurIPS Fit · 6 Feasibility · 7 CPU Feasibility · 8 Expected Gain · 9 Risk (10 = rủi ro thấp) · 10 Generality · 11 Simplicity · 12 Reproducibility · 13 Scalability · 14 Reviewer Acceptance.

| Ứng viên | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | **Tổng /140** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **P★ = BC1 + BC2 (SARD/BTQ)** | 7 | 8 | 6 | 8 | 8 | 8 | 9 | 8 | 5 | 7 | 8 | 9 | 7 | 6 | **104** |
| BC1 riêng (σ∂ + RC-Clip) | 7 | 7 | 6 | 7 | 7 | 9 | 10 | 7 | 6 | 7 | 9 | 9 | 8 | 6 | 105 |
| BC2 riêng (BTQ-item) | 5 | 6 | 5 | 7 | 6 | 8 | 9 | 7 | 5 | 6 | 7 | 8 | 6 | 5 | 90 |
| BC3 (B thu hẹp) | 4 | 5 | 4 | 6 | 5 | 9 | 9 | 5 | 7 | 4 | 7 | 9 | 7 | 5 | 86 |
| BC4 (GPTQ < RTN) | 6 | 6 | 6 | 4 | 6 | 6 | 7 | 3 | 3 | 5 | 6 | 7 | 5 | 5 | 75 |
| BC5 (c_Q) | 5 | 4 | 5 | 5 | 4 | 9 | 9 | 3 | 7 | 4 | 7 | 8 | 6 | 4 | 80 |
| BC6 (LLM selection) | 4 | 7 | 5 | 5 | 7 | 6 | 6 | 4 | 4 | 8 | 6 | 7 | 5 | 5 | 79 |
| BC7 (Σ_q-GPTQ db) | 4 | 4 | 5 | 5 | 4 | 7 | 8 | 4 | 6 | 4 | 5 | 8 | 6 | 4 | 74 |
| BC8 (hubness) | 6 | 4 | 3 | 3 | 4 | 7 | 8 | 3 | 3 | 4 | 6 | 7 | 6 | 3 | 67 |

**Cách đọc.** BC1 và P★ gần như hoà. P★ được chọn làm hướng chính vì BC1 (chẩn đoán + RC-Clip) chỉ có một "phương pháp" nhỏ (một tham số), dễ bị reviewer xem là "trick". BTQ-item thêm một phương pháp có cấu trúc, có lý thuyết cấp phát. Thứ tự triển khai vẫn là **BC1 trước** (rẻ, cổng quyết định), rồi BC2. Điểm số là đánh giá chủ quan của tài liệu này, không phải số đo.
