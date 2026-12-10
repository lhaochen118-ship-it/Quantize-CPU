# PHẦN VII — HỢP NHẤT VỚI KẾ HOẠCH V1.0 ("QUANTIZATION BEYOND AVERAGE DISTORTION")

## 47. Nguồn và nguyên tắc hợp nhất

**Hai nguồn.**

- **Tài liệu A** (Phần I–VI ở trên): kế hoạch "Selection-Aware Quantization", kèm mô phỏng Level 1 trong `research_plan/sims/`.
- **Tài liệu V1.0**: "Quantization Beyond Average Distortion", Research Master Plan V1.0, 10/12/2026, 30 trang, do người dùng cung cấp. Tài liệu này được đính **nguyên văn** ở Phụ lục V1.0 cuối file. Trích dẫn dạng `V1.0 §n` là số mục của nó; ID của nó được thêm tiền tố `V1-` (V1-H07, V1-M3, V1-X24) để không trùng ID của tài liệu A (H★1, M4, X2.1).

**Nguyên tắc.**

1. Không xoá kết quả âm của bên nào.
2. Khi hai bên mâu thuẫn, ghi cả hai và nêu thí nghiệm phân xử.
3. Khi một bên chặt chẽ hơn (protocol, kiểm mã, ngân sách byte), lấy bên chặt chẽ hơn.
4. Mọi phát biểu của V1.0 về mã đã được kiểm lại trực tiếp trong mã nguồn trong phiên hợp nhất (§49.3).

**Phần VII thay thế các mục sau của tài liệu A khi có khác biệt:**

| Chủ đề | Mục của A bị thay thế | Thay bằng |
|---|---|---|
| Protocol thống kê và chia tập | §23 | §53 |
| Cổng và thứ tự chạy | §29, §32, §42 | §55 |
| Thứ tự ưu tiên hướng | §34 | §56 |

## 48. Hội tụ và bất đồng

### 48.1 Hai kế hoạch độc lập đi tới cùng một chẩn đoán

| Điểm | Tài liệu A | V1.0 |
|---|---|---|
| MSE trung bình không đủ để dự đoán recall | F5: Spearman 0.18 ở 1 bit (tính lại từ JSON) | V1.0 §03: "MSE toàn cục không đủ"; phản ví dụ chính xác k = 1 (V1.0 §07) |
| Sai số trên top-k lớn hơn MSE toàn cục | F6: 1.7–17× | F-B04: 2–17× |
| Clip là nghi phạm cơ chế | I3: nới clip 2× nâng recall 3 bit từ 0.32 lên 0.62 (L1) | V1-H14, V1-H19, V1-X24: "top score error thiên về âm vì clip" (giả thuyết, chưa chạy) |
| Can thiệp hoán vị/xáo sai số | X1.1 (đã chạy L1), X2.2 | V1-H13, V1-X23 (đề xuất) |
| Preconditioner geomean không mới | §8 | V1.0 §06: "không phải claim novelty" |
| Phải so với SOTA chính thức ở cùng byte | §26 | V1.0 §12, V1-X06–X11 (chi tiết hơn) |
| Hướng A đóng | Có | Có |

Việc hai phân tích độc lập cùng chỉ ra cơ chế clip, và một bên đã có bằng chứng L1 cho nó, làm tăng độ tin rằng đây là hướng đáng kiểm đầu tiên. Đây **không phải** bằng chứng mới về dữ liệu thật.

### 48.2 Bất đồng và cách phân xử

| # | Bất đồng | A nói | V1.0 nói | Phân xử bằng |
|---|---|---|---|---|
| D1 | Hướng nào ưu tiên | P★ (selection-aware: clip + item + σ∂) | P2 = RQG (hình học Σ_q/Σ_x vững, tương ứng BC3/B1 của A) làm nền; P1 = DQG (decision-aware) là "cược" | Không cần chọn trước: cổng hợp nhất G0 → G1 ∥ G★1 (§55). Cả hai cần baseline chính thức |
| D2 | Trọng số theo biên có giúp không? | Có, theo trục **clip** và trục **item** (L1, hiệu ứng lớn) | Không, theo trục **chiều**: Pair-DP thua global DP 0.117 điểm % (pilot n = 2 500, d = 16, 2 seed) | **Không mâu thuẫn**: hai bên kiểm hai trục khác nhau (§50.1). Cần kiểm cả ba trục trên cùng dữ liệu (X7.1) |
| D3 | Dither | Bác bỏ ở L1 cho recall (`sim1b`) | Đề xuất Bounded-Dither (V1-M7) vì cho cận xác suất Hoeffding | Hai mục đích khác: A đo recall, V1.0 cần chứng chỉ. Giữ V1-M7 chỉ cho mục đích chứng chỉ/rerank (V1-X31, V1-X33–34) |
| D4 | Ngân sách | 250–400 "CPU-h" | 180–300 session-h cho tập con găng | Đơn vị thống nhất ở §55: **session-h** = 1 phiên Kaggle 4 vCPU trong 1 giờ. Số "CPU-h" trong Phần IV của A được hiểu là session-h |
| D5 | Ngưỡng thành công | Δrecall ≥ 0.05 ở 3 bit (với baseline nội bộ) | ΔR ≥ 2 điểm % ở 2 bit/chiều so với baseline chính thức mạnh nhất cùng byte, cận dưới CI > 0; ID không thua quá 1 điểm %; QPS ≥ 90% | Lấy **V1.0** cho claim SOTA (chặt hơn, đúng đối thủ). Giữ ngưỡng của A làm cổng sàng lọc cơ chế |
| D6 | Số seed | ≥ 3 | Sàng lọc 2 seed (2026, 2027), xác nhận 5 seed (2026–2030) | Lấy V1.0 |

## 49. Bằng chứng và kiểm tra bổ sung từ V1.0

### 49.1 Kết quả lịch sử bổ sung (từ repo, theo V1.0 §03–04)

| ID | Phát biểu | Nhãn | Ghi chú hợp nhất |
|---|---|---|---|
| F-B05 | recall@10 sau rerank top-100 của joint: 0.949 (2 bit), 0.997 (3 bit) | [PE] reported | Chi phí đọc full vector để rerank chưa được tính |
| F-B01 bổ sung | Ở 1 bit, iso_geo thêm 32 bit/vector = 0.16 bit/chiều với d = 200 | [VF] số học | **Sửa F2 của A:** iso_geomean 1 bit *không* thắng ở cùng ngân sách nếu chưa trừ 0.16 bit/chiều |
| F-C01 | R_crit q05 trung vị Qwen 0.48 bit; Haar 0.32. R_crit strict trung vị 2.20 là metric khác | [PE] | Bổ sung F7 |
| F-C03/04 | Hao hụt 2 bit: minmax ~1.08 bit; MSE-clip 0.62; LUT 0.54; feedback-aware clip 0.65; tràn biên ~0.12% | [PE] | Bổ sung F9 |
| F-C05 | Qwen3-0.6B: FP 20.953; GPTQ4 26.00; RTN4 25.69; **Haar GPTQ4 22.27** | [PE] | **Quan trọng cho BC4:** GPTQ4 có xoay Haar tốt hơn RTN4 rõ rệt; chỉ GPTQ không xoay mới kém RTN. Giả thuyết "GPTQ < RTN do calib shift" phải giải thích vì sao xoay làm hiện tượng biến mất |
| F-C06 | GPTQ2 PPL 50 763 (không xoay), 31 577 (Haar) | [PE] | 2 bit sụp đổ; không suy ra nguyên nhân từ PPL |

### 49.2 Pilot âm của V1.0 [PE âm, 2 seed]

V1.0 §10 đặt ra câu hỏi: cấp phát bit theo **chiều** với chi phí trọng số margin (Pair-DP: cặp hạng 10 với 11–30 và 6–10 với 11, w = 1/max(m, 0.05)²) có thắng cấp phát theo MSE toàn cục (global DP) không. Thiết lập: tổng hợp n = 2 500, d = 16, 2 bit/chiều.

| | Đều | Global DP | Boundary (Pair-DP) |
|---|---|---|---|
| Recall@10 trung bình 2 seed | 0.4773 | **0.5244** | 0.5232 |

Boundary không thắng ở seed nào. Kết quả âm này được đưa vào `negative_findings` khi hợp nhất vào repo. Diễn giải hợp nhất ở §50.1.

### 49.3 Kiểm toán mã (V1.0 §02) — đã kiểm lại trực tiếp

| # | Phát biểu của V1.0 | Kiểm lại trong `qvs/methods.py` | Kết luận |
|---|---|---|---|
| 1 | `joint_basis` không trực giao; truy vấn phải dùng A^{-T} | Đúng: docstring ghi "Non-orthogonal W". `Encoder` dùng A^{-T}q | **Theo thiết kế, không phải lỗi**; vẫn cần unit test quy ước hàng/cột (V1-X05) |
| 2 | `iso_geomean` gọi `inv(Sx)` trước khi chặn sàn eigenvalue | Đúng: `geomean(np.linalg.inv(Sx), Sq)`; phần sàn `eps·w.max()` chỉ nằm trong `psd_sqrt`, áp *sau* phép nghịch đảo | **Rủi ro thật** với Σ_x gần suy biến (embedding OpenAI 1536 chiều có thể có phổ đuôi rất nhỏ). Sửa: nghịch đảo qua eigen có sàn hoặc ridge; kiểm trên DBpedia (V1-X17) |
| 3 | Phần bù của LeanVec-OOD có thể không trực giao khi eigenvalue 0 trùng | Phần bù lấy từ eigvec của (I − P)Σ_x(I − P): không gian của P có eigenvalue 0 và có thể lẫn với hướng 0 của phần bù | **Rủi ro hợp lý**; cần test trực giao T Tᵀ ≈ I |
| 4 | `predicted_mse` bỏ thành phần ngoài đường chéo và bias | Đúng: chỉ dùng diag(T Σ_x Tᵀ) và diag(T^{-T} Σ_q T^{-1}) | Đúng. F3 (tỉ số 0.97–1.11) là kiểm *thực nghiệm* của mô hình chéo, không phải đẳng thức |
| 5 | pca_recon cấp phát theo s, khác SAQ chính thức | `pca_recon` dùng w = s, `pca_sym` dùng s² | Đúng. pca_recon chỉ là "SAQ-like"; phải chạy SAQ chính thức (V1-X07) |

## 50. Lý thuyết hợp nhất

### 50.1 Ba trục của trọng số biên: vì sao A thắng còn V1.0 thua

Theo khung SARD (§16), có ba nơi đặt "trọng số theo biên":

| Trục | Kiểm bởi | Kết quả L1 | Giải thích đề xuất [TP] |
|---|---|---|---|
| **Chiều** (bit/chiều theo trọng số margin) | V1.0 Pair-DP | Không lợi (−0.1 điểm %) | Với query OOD, các item gần biên của *mọi* query cộng lại trải trên gần như mọi chiều theo cùng tỉ lệ a_i s_i. Trọng số biên vì vậy gần tỉ lệ với trọng số toàn cục, và global DP đã gần tối ưu. Dự đoán: Pair-DP chỉ thắng khi các item gần biên có hiệp phương sai rất khác với toàn bộ database |
| **Clip** (phạm vi lượng tử hoá) | A, `sim1b` | Lợi lớn (×1.9 recall ở 3 bit) | Clip tác động *không đồng đều theo item*: đúng các item điểm cao bị co lại (§18.3) |
| **Item** (bit/vector) | A, `sim5`, `sim5b` | Lợi lớn (2 bit > 3 bit đều) | Propensity tập trung trên một tập nhỏ item; ½log₂(AM/GM) của ν lớn (§18.4) |

**Mệnh đề hợp nhất [RH]:** lợi ích của trọng số biên tỉ lệ với mức *không đồng đều* của trọng số đó dọc theo trục được điều khiển. Trục chiều có độ không đồng đều thấp; trục item và trục clip có độ không đồng đều cao. Thí nghiệm phân xử X7.1 (§54) đo cả ba trục trên cùng dữ liệu, cùng quantizer, cùng ngân sách.

### 50.2 Các cận của V1.0 và quan hệ với định luật σ∂

V1.0 §07 đưa ra ba cận *tổng quát, không giả định Gaussian*:

1. **Cantelli** cho một cặp: P(đảo | m, C) ≤ σ²/[σ² + (m − β)²] khi m > β, với β, σ² là kỳ vọng và phương sai của η_j − η_i.
2. **Markov:** P(đảo | m, C) ≤ E[(η_i − η_j)²]/m².
3. **Hợp:** E[1 − recall@k] ≤ min(1, E[#cặp đảo qua biên]/k).

Quan hệ với A:

- β trong cận Cantelli chính là thành phần chệch có điều kiện mà A gọi là coupling. Cận đúng với mọi phân phối, nhưng thường lỏng.
- Định luật σ∂ (§18.2) là xấp xỉ bậc nhất *dưới giả định Gaussian cục bộ*, chặt hơn nhưng có điều kiện.
- **Đề xuất cho bài:** dùng cận Cantelli/hợp làm kết quả *có thể chứng minh* (V1.0 tự đánh giá là "bound cơ bản, không tự thân novelty"), và định luật σ∂ làm *dự đoán thực nghiệm*. Báo cáo cả hai trên cùng dữ liệu (X7.2). Cách này trả lời trực tiếp Reviewer 2 ở §38.

**Phản ví dụ chính xác** (V1.0 §07, k = 1). Điểm thật là (1.00, 0.99, 0).

- Phương pháp A ước lượng (0.994, 0.996, 0): MSE = 0.000024 nhưng đảo top-1.
- Phương pháp B cộng 0.1 cho mọi điểm: MSE = 0.01 nhưng thứ hạng đúng.

Phản ví dụ này minh hoạ Mệnh đề 1 của A (bất biến affine) và nên vào Hình 1 của bài.

### 50.3 Chứng minh mệnh đề geomean (từ V1.0 §06)

V1.0 cho chứng minh ngắn qua bất đẳng thức Cauchy–Schwarz Frobenius. Đặt H = S^{1/2} G S^{1/2} và M = S^{1/2} Q S^{1/2}. Khi đó tr(H)·tr(H⁻¹M) ≥ (tr M^{1/2})², đẳng thức khi H ∝ M^{1/2}. Suy ra G* ∝ S⁻¹ # Q.

Chứng minh này khớp với kiểm số T1 của A (`sim4`, sai lệch 10⁻⁶). V1.0 cũng nêu điều kiện đúng của mô hình: chỉ đúng cho surrogate với residual đẳng hướng, và đẳng thức D = tr(A^{-T}QA^{-1}E[eeᵀ]) mất hiệu lực khi điều kiện hoá trên biến cố top-k. Nhận xét thứ hai chính là lý do phải chuyển sang đại lượng tại biên.

**Mệnh đề cấp phát nguyên (V1.0 §06):** heap greedy là chính xác khi lợi ích biên giảm dần, chứng minh bằng đối số trao đổi. Nếu không giảm dần, hoặc có phí khối, phải dùng DP. Áp dụng cho Algorithm 3 của A: cấp phát theo item bằng greedy chỉ chính xác khi δ(b) lồi theo b trên tập mức {1, 2, 6}. Tập này **không** đều nên cần kiểm lồi trên mức thực dùng, hoặc dùng DP.

### 50.4 Cận dither (V1.0 §09)

Với dither trừ độc lập và không quá tải: P(|zᵀe| ≥ t) ≤ 2exp(−2t²/Σz_i²Δ_i²). Cận chỉ đúng khi không clip. Điều này nối với I3: dither chỉ hữu ích khi clip đủ rộng để không quá tải, đúng vùng κ lớn mà RC-Clip chọn. Đây là tương tác cần đo (X7.3), không phải claim.

## 51. Danh mục phương pháp hợp nhất

| ID hợp nhất | Nguồn | Tên | Trục | Trạng thái bằng chứng | Quyết định |
|---|---|---|---|---|---|
| U1 | A-M1 (+ V1-H19) | RC-Clip / tail-conditional clipping | Clip | [PE] L1 dương | **Lõi** |
| U2 | A-M4–M6 | BTQ-item | Item | [PE] L1 dương | **Lõi** |
| U3 | V1-M1 + V1-M2 + `joint_qaware` | Geo-Ridge / Joint-DP | Chiều | [VF] T2I (F1), chưa so chính thức | **Lõi** (thành phần chiều) |
| U4 | V1-M3, V1-M4 | Pair-DP / Pair-Cov | Chiều (biên) | [PE] âm (pilot V1.0) | Chỉ chạy V1-X25; đóng nếu < 1 điểm % |
| U5 | A-M3 + V1-M6 | β-Debias / Bias-Cal | Ước lượng | [RH] | Cần cho BTQ (trộn tầng) |
| U6 | A-M9, A-M10 + V1-M8 | σ∂-Select / σ∂-Rerank / Certi-Refine | Truy vấn | [RH] | Phụ; G4 |
| U7 | V1-M7 | Bounded-Dither | Chứng chỉ | [RH]; dither cho recall [RF L1] | Chỉ cho chứng chỉ |
| U8 | V1-M5 | Robust-Group (CVaR) | Robustness | [RH] | Phụ; liên kết A-X4.4 |
| U9 | V1-M9 | Structured-Geo (block, low-rank) | Hiệu năng | [RH] | Cần nếu U3 vào bài (chi phí O(d²) mỗi query) |
| U10 | V1-M10 + A-M13 | Decision-PTQ / Head-RCClip | LLM | [RH] | Nhánh C/BC6 |
| U11 | A-M11, A-M12, A-M14 | Residual BTQ, KV-BTQ, Σ_q-GPTQ | — | [SI/RH] | P3 |

**Nguyên tắc tối giản** (V1.0 §08, đồng ý): không cộng mọi module. Thêm từng phần qua ablation; bài cuối chỉ giữ những gì cần thiết (V1-X47).

## 52. Ngân hàng giả thuyết hợp nhất

Giả thuyết của A (H★1–H32) và V1.0 (V1-H01–H30) được giữ nguyên ID. Các cặp trùng hoặc gần trùng được gộp như sau. Một trong hai kiểm là đủ, theo thẻ hợp nhất.

| Giả thuyết A | Giả thuyết V1.0 | Quan hệ | Thẻ phân xử |
|---|---|---|---|
| H★1 (coupling trên dữ liệu thật) | V1-H13 (pair covariance, shuffle) | Cùng câu hỏi, A dùng hoán vị trong từng query, V1.0 xáo trong từng bin margin | X2.2 ≡ V1-X23: chạy cả hai cách xáo |
| H★3, H★4, H17 (clip) | V1-H14, V1-H19 | Trùng | X2.1 + V1-X24 gộp |
| H★2, H9, H13 (σ∂ dự đoán) | V1-H11 (margin scarcity), V1-H21 (risk calibration) | Bổ sung: V1.0 nhấn calibration chéo dataset (Brier/ECE) | X2.3 + V1-X21 + V1-X29 |
| H30 (β-debias) | V1-H20 | Trùng | X2.9 ≡ V1-X28 |
| H31, X3.5 (ước lượng Σ_q từ ít query) | V1-H05 | Trùng | V1-X19 |
| X3.9 (trôi) | V1-H06, V1-H07 | Trùng một phần | V1-X20 |
| I-26 dither [RF L1] | V1-H22 | Khác mục đích (§48.2, D3) | V1-X31 |
| H21, H22 (GPTQ < RTN) | V1-H27, V1-H28 | Trùng; V1.0 thêm replay tuần tự | V1-X43, V1-X44 |
| H23 (c_Q) | V1-H29 | Trùng | V1-X45 |
| — | V1-H01–H04, H08–H10 (hình học, ridge, phổ) | Chỉ có ở V1.0 | V1-X14–X18 |
| H★5, H★6, H7, H11 (BTQ-item) | — | Chỉ có ở A | X3.x |
| — | V1-H15, H16 (Pair-DP) | Chỉ ở V1.0, pilot âm | V1-X25, X26 |
| — | V1-H23–H26 (block, refine, structured, progressive read) | Chỉ ở V1.0 | V1-X32–X39 |

**Giả thuyết mới sinh từ hợp nhất:**

| ID | Giả thuyết | Bác bỏ nếu | Thẻ |
|---|---|---|---|
| HU1 | Lợi ích trọng số biên trên một trục tỉ lệ với log(AM/GM) của trọng số dọc trục đó (§50.1) | Thứ tự lợi ích ba trục không khớp thứ tự độ không đồng đều | X7.1 |
| HU2 | Cận Cantelli/hợp đúng (không vi phạm) nhưng lỏng; σ∂ chặt hơn ≥ 2× về MAE | Cận bị vi phạm (lỗi cài đặt) hoặc σ∂ không chặt hơn | X7.2 |
| HU3 | Với clip theo RC-Clip (κ ≥ 1.5), dither trừ cho chứng chỉ xác suất đúng (không quá tải) mà không mất recall | Quá tải > δ hoặc recall giảm > 1 điểm % | X7.3 |
| HU4 | Hiện tượng GPTQ4 < RTN4 chỉ xảy ra khi không xoay (F-C05: Haar GPTQ4 22.27 tốt hơn RTN4 25.69) do outlier + error feedback lan truyền | Hiện tượng còn khi có xoay | V1-X44 mở rộng |

## 53. Protocol thực nghiệm hợp nhất (thay §23)

Lấy **protocol của V1.0 §12** làm chuẩn, bổ sung từ A:

1. **Đóng băng:** repo SHA, data SHA, config SHA cho mọi run.
2. **Chia query theo ID:** Q_cal / Q_val / Q_test, không trùng, có kiểm trùng lặp. Mọi tham số (κ, tầng bit, λ ridge, cửa sổ σ∂) chỉ chọn trên Q_cal/Q_val. A dùng "query học" cho Q_cal ∪ Q_val.
3. **Seed:** sàng lọc 2026/2027; xác nhận 5 seed 2026–2030.
4. **Thống kê:** bootstrap cặp theo query, 10 000 mẫu, CI 95%, phân tầng nếu có nhóm. Bổ sung từ A (hmm_experience/02): Holm cho nhiều so sánh; DerSimonian–Laird xuyên dataset; Steiger cho so sánh hai tương quan (X2.3).
5. **Ngân sách byte vật lý:** tính scale, chuẩn, chỉ số, padding, codebook chia đều, *và* (từ A) tier id của BTQ cùng phần chia sẻ của ma trận A.
6. **GT chính xác:** tính theo khối bằng FP32, kiểm hoà bằng FP64.
7. **Cổng claim SOTA:** ΔR ≥ 2 điểm % ở 2 bit/chiều so với baseline chính thức mạnh nhất cùng byte, cận dưới CI > 0; 3 bit không giảm; ID không thua quá 1 điểm %; QPS ≥ 90% baseline ở cùng recall, hoặc Pareto tốt hơn. Đây là ngưỡng *preregistration*, không phải kết quả.
8. **Cổng cơ chế** (từ A, dùng để sàng lọc, không dùng để claim): §25 thẻ X2.1–X2.3, X3.1.
9. **Schema log** (V1.0 §12): run_id, exp_id, hypothesis_id, method, seed, data_sha, git_sha, config_sha, runtime, RAM, status, metrics, raw output, failure reason. A thêm: kappa, sigma_b, corr_se, clipfrac_top, tier_bits.
10. **Đơn vị chi phí:** session-h = 1 phiên Kaggle 4 vCPU trong 1 giờ, nhân dự phòng 2–4× cho job mới.

## 54. Thẻ thí nghiệm hợp nhất

### 54.1 Bảng ánh xạ V1.0 ↔ A

| V1.0 | Nội dung | Tương ứng ở A | Hợp nhất |
|---|---|---|---|
| V1-X01 | Audit/manifest | X6.3, X6.4 | Gộp vào **G0** |
| V1-X02 | Thu E2 DBpedia | X5.10 | G0 |
| V1-X03 | Dựng MSMARCO | §42 bước 8 | G0 (4–12 session-h) |
| V1-X04 | Tái lập E1/E1b | X6.2 | G0 |
| V1-X05 | Test mã (A⁻¹, centering, DP brute-force d ≤ 8, rank-deficient, overhead chuẩn) | §41 tiêu chuẩn mã | G0; **thêm test cho mục 2 và 3 của §49.3** |
| V1-X06–X10 | RaBitQ, SAQ, LeanVec, ScaNN, PQ/OPQ/TurboQuant chính thức | X4.1, X2.4, X2.14, X2.15, §26 | G1 |
| V1-X11 | Ngân sách lưu trữ khớp | X4.3, X6.4 | G1 |
| V1-X12, X13 | Xác nhận joint OOD; ID không thua | H29, X3.13 | G1 |
| V1-X14–X18 | Định lý geomean, mô hình trace chính xác, lệch phổ, ridge, δ thực nghiệm | X1.6 (một phần), X1.12 | G2 |
| V1-X19, X20 | Hiệu quả mẫu, trôi | X3.5, X2.12, X3.9 | G2 |
| V1-X21 | Atlas margin | X2.3 | G★1 / G3 |
| V1-X22 | Dịch chung | Mệnh đề 1 | G3 (0.2 session-h) |
| V1-X23 | Xáo residual | X2.2 | G★1 |
| V1-X24 | Cơ chế clip | X2.1, X2.13 | G★1 |
| V1-X25, X26 | Pair-DP, Pair-Cov thật | — | G3; đóng nếu < 1 điểm % |
| V1-X27 | Lấy mẫu cặp khó | — | G3 |
| V1-X28 | Hiệu chỉnh chệch | X2.9 | G3 |
| V1-X29 | Dự đoán rủi ro chéo dataset | X2.5, X2.11 | G3 |
| V1-X30 | Group CVaR | X4.4 | G3 |
| V1-X31–X34 | Dither, tập trung khối, chứng chỉ, refine xác suất | I-26, X4.5 | G4 |
| V1-X35–X38 | Biến đổi cấu trúc, đóng gói bit, đo thời gian CPU, tích hợp IVF | X4.2, X4.3, X4.6, X4.8 | G4 |
| V1-X39 | Đọc lũy tiến | X3.11 | G4 |
| V1-X40 | Dataset OOD mới (CLIP) | X4.9 | G4 |
| V1-X41–X46 | Thu C, baseline scale, đổi miền calib, replay tuần tự, phân rã lưới, decision-PTQ | X5.4–X5.6, X5.1–X5.2 | G5 |
| V1-X47–X50 | Ablation cuối, tái lập độc lập, báo cáo stress/failure, artifact bài | §27, X6.1, §28 cực trị, §40 | G6 |
| — | BTQ-item (X3.1–X3.14), d lớn (X1.8) | Chỉ có ở A | G★1 (L2) / G★2 |

### 54.2 Thẻ mới sinh từ hợp nhất

| ID | Câu hỏi | Thiết kế | Thành công / bác bỏ | Chi phí |
|---|---|---|---|---|
| **X7.1** | Trục nào của trọng số biên có lợi (HU1)? | Cùng dữ liệu (tổng hợp L1, rồi T2I 200k), cùng quantizer `rand`/`iso_identity`, cùng 2 bit: (a) Pair-DP theo chiều (mã V1.0), (b) RC-Clip, (c) BTQ-item, (d) kết hợp. Đo log(AM/GM) của trọng số dọc từng trục | Thứ tự lợi ích khớp thứ tự log(AM/GM) → HU1 đứng | L1: container ≤ 10 phút; L2: 2 session-h |
| **X7.2** | Cận Cantelli/hợp so với σ∂ (HU2) | Trên mọi cấu hình của X2.1: tính cận hợp E[#đảo]/k với β, σ² ước lượng theo bin margin; so với recall thật và dự đoán σ∂ | Cận không bị vi phạm (kiểm tính đúng); báo cáo độ chặt | Dùng chung mã hoá X2-core; +0.5 session-h |
| **X7.3** | Dither + RC-Clip cho chứng chỉ (HU3) | κ ∈ {1.5, 2, 2.5}, dither trừ độc lập; đo tỉ lệ quá tải, độ phủ cận Hoeffding ở δ = 0.01/0.05, recall | Phủ ≥ 1 − δ và recall giảm ≤ 1 điểm % | 1 session-h |
| **X7.4** | Sửa nghịch đảo Σ_x trong iso_geomean (§49.3 mục 2) | So `inv(Sx)` với nghịch đảo eigen có sàn/ridge trên DBpedia-1536 | Kết quả khác > 0.5 điểm % → kết quả iso_geomean cũ trên dữ liệu suy biến phải chạy lại | 1 session-h |

## 55. Cổng, lộ trình và ngân sách hợp nhất (thay §29, §32, §42)

```
G0  (bắt buộc, ~1–2 ngày): V1-X01..X05 + X7.4 + thu E2/C (V1-X02, V1-X41)
     └─ fail → sửa, không mở việc mới
      │
      ├── G1  (V1.0, cao nhất): baseline chính thức + ngân sách byte (V1-X06..X13)
      │
      └── G★1 (A, song song, rẻ ~10–20 session-h): X2-core (X2.1+X2.2+X2.3 ≡ V1-X21/23/24),
                X3.1-L2 (T2I), X1.8, X7.1, X5.4
      │
   Decision D-U1 (cuối tuần 1):
      ├─ G★1 pass (clip/coupling/σ∂ thật) AND G1 baseline sẵn → primary = P★ (A) với U3 làm trục chiều
      ├─ G★1 fail, G1 cho joint ≥ baseline chính thức +2 pp → primary = P2/RQG (V1.0) ≡ B1 (A)
      ├─ cả hai yếu, BTQ-item thắng → B2 (A)
      └─ tất cả fail → V1.0 §14 "radical pivot" (H02/H11/H28 như discovery) hoặc analysis paper
      │
G2 (hình học, mẫu, trôi: V1-X14..X20) — cần cho cả P★ (U3) lẫn P2
G3 (cơ chế & rủi ro quyết định: V1-X21..X30, X2.x, X3.x, X7.2)
G4 (ước lượng/chứng chỉ, CPU đóng gói, OOD ngoài: V1-X31..X40, X4.x, X7.3)
G5 (C: V1-X41..X46) — chỉ mở mới sau cổng novelty
G6 (xác nhận người thắng đã đóng băng, tái lập, artifact: V1-X47..X50)
```

**Ngân sách** (session-h, ước lượng chưa đo, nhân dự phòng 2–4× cho job mới):

| Khối | Session-h |
|---|---|
| G0 | 15–30 |
| G1 | 40–80 |
| G★1 | 10–20 |
| G2 + G3 | 60–120 |
| G4 | 50–100 |
| G5 (phần còn lại của C) | 30–60 |
| G6 | 15–30 |
| **Tổng tập con găng** | **~220–440** |

- Tỉ lệ đề xuất (theo V1.0, chỉnh nhẹ): 70% cho B/P★, 20% cho C đang chạy, 10% dự phòng.
- Năng lực tối đa 50 phiên đồng thời *chỉ khi* quota và điều khoản của Kaggle cho phép; không coi là bảo đảm.

**Lịch** (từ 10/12/2026; hạn NeurIPS 2027 chưa xác minh):

| Thời gian | Việc |
|---|---|
| Tuần 1 | G0, G1 ∥ G★1, D-U1 |
| Tuần 2–3 | G2, G3 |
| Tuần 4–6 | G4, G5 |
| Tuần 7–8 | G6 |
| Tuần 9 trở đi | Viết bài nếu đủ bằng chứng |

V1.0 đề xuất 3 tuần cho G0–G6; ở đây giãn ra vì thêm khối BTQ và baseline chính thức thường tốn thời gian cài đặt.

## 56. Hướng chính hợp nhất và câu hỏi cho chủ repo

**Hướng chính hợp nhất (có điều kiện).** Bài dự kiến mang luận đề chung của hai tài liệu: *"Beyond Average Distortion"* (tên của V1.0) với nội dung *selection-aware* (của A). Ba trục là clip, item và chiều; chỉ những trục qua ablation mới vào bài.

Tên bài ứng viên: **"Beyond Average Distortion: Selection-Aware Quantization for Out-of-Distribution Vector Retrieval"**. Tên dự phòng (V1.0) nếu chỉ trục chiều đứng được: *"Robust Two-Distribution Geometry for Fixed-Rate Vector Quantization"*.

**Thứ tự ưu tiên hợp nhất:**

1. **G0** (từ V1.0) — không thương lượng.
2. **G1 ∥ G★1:** baseline chính thức (V1.0) song song với kiểm cơ chế rẻ (A).
3. **Chọn hướng chính** theo D-U1, không theo sở thích của tài liệu nào.

Bảng xếp hạng §22 của A và §17 của V1.0 đều là đánh giá định tính. Hai bảng khác nhau chủ yếu vì V1.0 chưa có bằng chứng L1 dương cho trục clip và item. Sau G★1, chấm lại theo dữ liệu.

**Câu hỏi đang chờ chủ repo** (gộp §45 của A với các điểm của V1.0):

1. Duyệt G0 + G1 ∥ G★1 (~65–130 session-h tuần 1) không?
2. Cho phép sửa `qvs/methods.py` (nghịch đảo Σ_x có sàn trong iso_geomean, §49.3) và thêm `clip_scale` vào `qvs/core.py` (mặc định giữ hành vi cũ, có test) không?
3. Đặt module mới ở đâu? A đề xuất `experiments/selection_aware/`; V1.0 đề xuất `experiments/vector_search/qvs/{decision,geometry,packing}.py` cùng `master/`. **Khuyến nghị:** thư viện dùng chung ở `qvs/` (geometry, packing, decision theo V1.0; propensity, sigma_boundary, rcclip theo A), runner và kết quả ở `experiments/vector_search/master/` (theo V1.0), để mọi thẻ dùng chung một chỗ.
4. Có đóng C sau khi thu E2/E4 và chạy V1-X43/X44 không?
5. Về sau: duyệt LAION/CLIP (V1-X40) và benchmark QPS (V1-X37) không?

**Tài liệu tham khảo bổ sung từ V1.0** (đã kiểm lại khi hợp nhất):

- arXiv:2606.11780 — Okajima & Yoshida, *What Limits Does Quantization Place on Dense Top-k Retrieval? A Theoretical Study* (06/2026). Đã xác minh qua arXiv API. Chứng minh Bd = Ω(k ln N) cho truy hồi top-k hoàn hảo; ngưỡng B* = O(ln ln N). Đây là giới hạn *khả biểu diễn*, khác với thống kê sai số tại biên của A. Trùng lặp thấp, nhưng phải trích.
- "Low-bit decisions", trang nghiên cứu trên web (astrmira.com) — **[chưa xác minh]**, không phải bài bình duyệt. V1.0 đánh dấu rủi ro trùng cao với P1 (margin + residual tương quan). Có thể là phiên bản web của arXiv:2609.09854 hoặc bài liên quan; phải đọc toàn văn trong G0.
- ScaNN, bản PMLR: proceedings.mlr.press/v119/guo20h.html.
- Thư viện RaBitQ chính thức: github.com/VectorDB-NTU/RaBitQ-Library (theo V1.0; chưa kiểm lại).

## Phụ lục V1.0 — Tài liệu gốc

Các trang tiếp theo là bản gốc nguyên văn của **Research Master Plan V1.0 — "Quantization Beyond Average Distortion"** (30 trang), như người dùng cung cấp, không chỉnh sửa. Số trang ở chân của phụ lục là số trang gốc của tài liệu đó.
