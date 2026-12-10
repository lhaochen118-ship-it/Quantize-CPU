# PHẦN V — NEURIPS STRATEGY

## 34. Primary Research Direction

> **Hợp nhất:** hướng chính được chọn theo quyết định D-U1 sau G1 ∥ G★1 (§55–56), không chọn trước.

**P★ — "Quantize for the Boundary, Not the Average: Selection-Aware Quantization for Vector Retrieval"** (tên làm việc).

**Luận đề một câu:** recall của truy hồi lượng tử hoá được quyết định bởi sai số *tại biên top-k* và sự phụ thuộc của sai số vào điểm số, không phải bởi MSE. Hệ quả là ba thay đổi đơn giản: clip theo recall, cấp bit theo propensity của item, và biến đổi theo query. Ba thay đổi này cộng lại cho lợi ích lớn trên query lệch phân phối.

**Vì sao đây là lựa chọn tốt nhất hiện có:**

1. Nó xuất phát từ bằng chứng thật của chính repo (F5), không phải từ giả định.
2. Nó có cơ chế nhân quả được kiểm bằng can thiệp, đúng chuẩn "Insight → Method → Evidence".
3. Hai thành phần đã tự đứng được ở L1 với hiệu ứng lớn: RC-Clip làm recall ×1.9, BTQ-item thắng đều + 1 bit.
4. Chi phí rất phù hợp CPU: không cần huấn luyện, chỉ mã hoá và chấm điểm.
5. Hạ tầng repo (`qvs`, kernel E2, dataset public) dùng lại được gần như nguyên vẹn.

**Điểm yếu thật:**

- Bằng chứng mạnh hiện chỉ ở L1 tổng hợp.
- Novelty của từng mảnh là "M": hiện tượng đã có, ý tưởng hot/cold đã có.
- Đóng góp nằm ở *chuỗi nhân quả + quy tắc thiết kế + dự đoán đúng các thất bại đã biết*. Loại đóng góp này phải được viết rất cẩn thận mới thuyết phục được reviewer.

**Mốc thời gian.** NeurIPS 2027 chưa công bố hạn. Theo nhịp các năm trước (2026: 4–6/5), dự kiến khoảng giữa tháng 5/2027 [chưa xác minh]. Từ 10/12/2026 còn khoảng 22 tuần. Kế hoạch §29 dùng 8 tuần cho thực nghiệm, để lại 6–8 tuần cho viết bài, kiểm tra và dự phòng.

## 35. Backup Directions

| Backup | Kích hoạt khi | Bài | Venue hợp lý |
|---|---|---|---|
| B1 — B thu hẹp (joint Σ_q/Σ_x cho rotation quantizer, OOD) | P★ thất bại ở G★1 | Thực nghiệm + hệ thống, lý thuyết dẫn lại | VLDB / SIGMOD / NeurIPS D&B |
| B2 — BTQ-item riêng | Coupling yếu nhưng X3.1 thắng | Cấp phát theo item + giải thích thất bại IVF-TQ ở d lớn | NeurIPS / ICLR |
| B3 — c_Q analysis (C) | Luôn (đóng C) | Phân tích 2 bit: clip / feedback / Lloyd | Workshop / TMLR |
| B4 — GPTQ < RTN theory | X5.4 xác nhận hiện tượng | Lý thuyết + thực nghiệm nhỏ | Workshop → ICLR |
| B5 — σ∂ cho phép chọn trong LLM | X5.1 có ρ ≥ 0.8 | Thí nghiệm tổng quát hoá → bài riêng nếu mạnh | Workshop |

## 36. NeurIPS Paper Blueprint

**Tiêu đề ứng viên.**

1. *Quantize for the Boundary: Selection Coupling, Not MSE, Governs Recall in Quantized Vector Search*
2. *Selection-Aware Rate Allocation for Out-of-Distribution Vector Retrieval*

**Abstract (khung, số liệu để trống cho tới khi có L3).**

> Vector quantizers for nearest-neighbor search are designed and analysed through the mean squared error of inner-product estimates. We show that this proxy fails to rank quantizers at the bit rates that matter. Across [N] datasets, MSE ranks [7] quantizers with Spearman correlation as low as [ρ]. Using controlled permutation interventions, we decompose recall loss into error *level*, error *shape* and *selection coupling*, the dependence of the error on the score itself, and find that coupling accounts for [X]% of the loss. The dominant source of coupling is the clipping step that MSE-optimal scalar quantizers apply, which shrinks exactly the high-scoring items. A first-order boundary analysis predicts recall from a single statistic, the residual error standard deviation at the top-k threshold, with rank correlation [ρ∂]. These insights yield three training-free modifications: recall-optimal clipping, item-level bit allocation from an analytic selection propensity, and a query-aware transform. Together they save [Δb] bits per dimension at equal recall on out-of-distribution benchmarks. The analysis also predicts when item-level allocation fails, explaining a previously reported negative result in high dimensions.

**Cấu trúc (9 trang + phụ lục).**

| Mục | Nội dung | Trang |
|---|---|---|
| 1. Introduction | Hình 1: MSE và recall trên T2I ở 1 bit (Spearman 0.18), cùng một ví dụ "MSE thấp hơn, recall thấp hơn". Ba đóng góp | 1.25 |
| 2. Background & related work | Rotation quantizer, score-aware loss (ScaNN/QAQ), OOD (LeanVec, Matrix, WUSH), decision-level analysis (2609.09854), hot/cold (IVF-TQ) | 1 |
| 3. Where recall is lost | Phân rã hoán vị (C1). Hình 2: r_gauss / r_perm / r_act trên 4 dataset | 1.5 |
| 4. The boundary law | Dẫn xuất §18.2, Mệnh đề 1, kiểm thực nghiệm (C2). Hình 3: recall dự đoán so với quan sát | 1.25 |
| 5. Selection-aware quantization | RC-Clip (C3), BTQ-item (C4), kết hợp với joint basis. Algorithm 1 và 3 | 1.5 |
| 6. Experiments | SOTA ở cùng bit, ablation A1–A8, QPS, d lớn, theo query | 2 |
| 7. Beyond retrieval (ngắn) | LM head top-1 flip (C6), nếu X5.1 qua | 0.25 |
| 8. Limitations | Giả định Gaussian query; d lớn; overhead layout; chưa có cận chặt | 0.25 |
| Phụ lục | Chứng minh, chi tiết baseline, tất cả bảng, mã, âm tính (dither, Jensen) | — |

**Hình bắt buộc.**

1. Scatter MSE–recall và σ∂–recall cạnh nhau.
2. Thanh phân rã ba thành phần.
3. Recall theo κ, kèm đường MSE theo κ, để thấy hai đường ngược chiều nhau.
4. Bản đồ lợi ích BTQ-item theo (d, hạng hiệu dụng) kèm dự đoán log(AM/GM).
5. Recall–bit Pareto so với SOTA.
6. Recall–QPS.

## 37. Contribution Statement (dạng sẽ viết trong bài, điều kiện hoá)

1. **Chẩn đoán:** phương pháp can thiệp hoán vị tách tổn thất recall thành mức / hình dạng / coupling. Áp dụng cho [N] dataset và [7+] quantizer, nó cho thấy coupling chiếm phần lớn tổn thất ở 1–3 bit. *Chỉ claim nếu X2.2 qua.*
2. **Định luật biên:** một dẫn xuất bậc nhất và kiểm chứng rằng σ∂ dự đoán thứ hạng recall tốt hơn MSE và mse_top. *Chỉ claim nếu X2.3 qua; không gọi là định lý.*
3. **Cơ chế clip:** bằng chứng rằng clip tối ưu MSE gây co ngót điểm cao, và một quy tắc chọn clip theo recall áp dụng cho mọi quantizer vô hướng. *Chỉ claim nếu X2.1 qua; nêu rõ cả kết quả trên RaBitQ chính thức (X2.4).*
4. **BTQ-item:** cấp phát bit theo item với propensity giải tích. Kèm một dự đoán lý thuyết về khi nào nó thất bại, giải thích kết quả âm của IVF-TQ. *Chỉ claim nếu X3.1 và X3.14 qua.*
5. **Bằng chứng toàn diện** trên CPU: [N] dataset, SOTA chính thức, QPS; mã và kết quả công khai.

## 38. Simulated Reviewer Reports

### Reviewer 1 — Chuyên gia quantization (Score 5, Confidence 4)

> *Strengths:* clear diagnosis; the permutation intervention is neat; the clipping result is practically useful.
> *Weaknesses:* (W1) The phenomenon that MSE does not predict recall is known (2609.09854, ScaNN). (W2) RC-Clip is a one-parameter tweak; RaBitQ-style estimators do not clip at all, so the gain may only apply to the authors' own scalar quantizer. (W3) Item-level allocation was already tried in IVF-TQ.
> *Questions:* Does RC-Clip improve the official Extended RaBitQ? What is the overhead of tiered layouts in FastScan kernels?

**Giảm thiểu.**

- W1: định vị rõ ở §2 rằng đóng góp là *nguyên nhân + đại lượng dự đoán + quy tắc thiết kế*, không phải hiện tượng. Trích dẫn đầy đủ.
- W2: X2.4/X2.14/X2.15 là bắt buộc. Nếu E-RaBitQ không có clip, đo coupling của nó bằng X2.2 và báo cáo trung thực ("E-RaBitQ already has low coupling, which explains its strong recall").
- W3: X3.3 tái hiện thất bại IVF-TQ, rồi cho thấy π giải tích khắc phục được.

### Reviewer 2 — Lý thuyết (Score 4, Confidence 4)

> The "boundary law" is a first-order heuristic with an unexplained −0.07 bias. Proposition 1 is trivial. No guarantee on recall is given. The allocation result is standard reverse water-filling under a proxy.

**Giảm thiểu.**

- (a) Không gọi là định lý. Gọi là "first-order boundary analysis" kèm kiểm chứng.
- (b) Giải thích chệch bằng X1.10/X2.5. Nếu bản hiệu chỉnh theo query đưa MAE < 0.03, báo cáo nó.
- (c) Nếu kịp, chứng minh Mệnh đề 2 một cách chặt chẽ và nhờ kiểm tra độc lập. Nếu không, bỏ Mệnh đề 2.
- (d) Nói rõ waterfilling là chuẩn; phần mới là *trọng số* w_j suy ra từ phân tích biên.

### Reviewer 3 — Hiệu năng / hệ thống (Score 5, Confidence 3)

> Training-free and CPU-friendly, good. But mixed-bit layouts complicate SIMD scanning, and the paper reports no QPS. The propensity needs Σ_q, which may not be available at index build time.

**Giảm thiểu.** X4.2/X4.3/X4.8 với layout theo khối tầng. X3.5 cho thấy 100–1k query là đủ để ước lượng Σ_q. Nêu chế độ "không có log": Σ_q = I, q̄ = 0, khi đó BTQ-item suy biến thành cấp phát theo chuẩn, và lý thuyết dự đoán lợi ích bằng 0 trên dữ liệu chuẩn đơn vị.

### Reviewer 4 — Phương pháp luận (Score 6, Confidence 4)

> Good statistical practice (paired bootstrap, Holm). Concern: κ and tier fractions are tuned. Are they tuned on test queries?

**Giảm thiểu.** Mọi lựa chọn được làm trên query học; tập confirm được giữ lại và đóng băng (§23); A9 báo cáo khoảng cách oracle.

### Reviewer 5 — Hoài nghi về novelty (Score 3, Confidence 5)

> Score-aware quantization (ScaNN 2020), query-aware loss (QAQ 2023), geomean preconditioning (Matrix, WUSH), hot/cold bit allocation (IVF-TQ), decision-level analysis (2609.09854). What is left?

**Giảm thiểu.** Bảng novelty §21 đưa vào bài gần như nguyên văn. Lập luận cốt lõi: không bài nào chỉ ra *nguồn* của coupling (clip), cũng không bài nào cho *đại lượng* dự đoán recall xuyên quantizer, và không có quy tắc thiết kế nào suy ra từ đó mà *dự đoán đúng các thất bại đã công bố* (IVF-TQ ở d lớn; whitening VQ-bench kém identity). Nếu X3.14 không xác nhận dự đoán d lớn, điểm của reviewer này nhiều khả năng đúng, và bài nên chuyển venue.

### Area Chair (tổng hợp)

> Borderline. The paper is valuable if (i) the diagnosis holds broadly, (ii) the gains survive against official SOTA, and (iii) the predictive claims are tested on failure regimes. Without (ii), this is an analysis paper.

**Kế hoạch hành động:** ba điều kiện này trùng đúng với các cổng G★1–G★3. Đây là xác nhận rằng thứ tự thí nghiệm đúng.

## 39. Weakness and Mitigation Strategy

| Điểm yếu | Mức nghiêm trọng | Giảm thiểu | Thí nghiệm |
|---|---|---|---|
| L1 tổng hợp chưa chắc chuyển sang dữ liệu thật | Cao | Cổng G★1 rẻ, chạy trước mọi thứ | X2-core |
| Novelty từng mảnh trung bình | Cao | Viết bài quanh chuỗi nhân quả + dự đoán thất bại | X3.14, X1.7 |
| SOTA chính thức không dùng clip | Cao | Đo coupling của chúng; định vị RC-Clip là "cho quantizer vô hướng có clip" (TurboQuant-MSE, SAQ, LVQ) | X2.4, X2.14, X2.15 |
| Gaussian query | Trung bình | X1.9 (hỗn hợp), dữ liệu thật | X1.9, X3.2 |
| Chệch định luật σ∂ | Trung bình | Hiệu chỉnh theo query | X1.10, X2.5 |
| Overhead layout | Trung bình | Đo thực tế | X4.3 |
| Chỉ 1 seed ở L1 | Thấp | X6.1 | X6.1 |
| Thời gian (22 tuần) | Trung bình | Song song 50 phiên; đường găng 5–6 tuần | §29 |

## 40. Submission Readiness Checklist

- [ ] Mọi claim trong `claim_sheet.md` có thí nghiệm, mức bằng chứng và đường dẫn đến kết quả thô
- [ ] Tập confirm được đóng băng trước khi chạy L3; có commit hash ghi lại
- [ ] ≥ 4 dataset (≥ 2 OOD, ≥ 2 ID), ≥ 3 seed, CI 95% bootstrap theo query
- [ ] SOTA chính thức: RaBitQ/E-RaBitQ, SAQ, TurboQuant (hoặc ghi rõ reimpl.), ScaNN, LeanVec-OOD (hoặc ghi rõ not available)
- [ ] Ngân sách bit có tính overhead trong mọi bảng
- [ ] QPS và độ trễ trên cùng phần cứng, ghi rõ CPU
- [ ] Ablation A1–A10
- [ ] Kết quả âm (dither, Jensen, κ* = 1 nếu có) nằm trong phụ lục
- [ ] Tra cứu prior art lặp lại 2 tuần trước hạn (`state/watch_queries.md`)
- [ ] Không có claim "định lý" nào chưa có chứng minh đầy đủ được kiểm độc lập
- [ ] Checklist NeurIPS (reproducibility, compute, licenses của dataset)
- [ ] Mã + kết quả phát hành (dataset public Kaggle + repo), ẩn danh cho phản biện
- [ ] Không có tên mô hình AI trong repo/bài (theo quy tắc repo)
