# PHẦN II — SCIENTIFIC DISCOVERY

## 9. Fundamental Problem Analysis

**Bài toán gốc.** Hệ truy hồi lượng tử hoá không cần tái tạo vector. Nó cần trả về **cùng tập top-k** như khi tính chính xác. Gọi s_j = ⟨q, x_j⟩, ŝ_j = s_j + e_j, và τ_k(q) là điểm số thứ k. Recall@k là xác suất các item thật sự trong top-k vẫn còn trong top-k ước lượng. Đây là **một bài toán quyết định trên thống kê thứ tự**, không phải bài toán xấp xỉ hàm.

**Proxy mà cả lĩnh vực đang tối ưu.** RaBitQ, Extended RaBitQ, TurboQuant, SAQ, EZPQ và `joint_qaware` của repo đều tối ưu (hoặc chặn) E_{q,x}[e²], tức sai số tích vô hướng trung bình trên mọi cặp (q, x). Proxy này bỏ qua ba điều:

1. **Trọng số theo vị trí.** Chỉ sai số của các item gần ngưỡng τ_k mới quyết định recall. Trên T2I, các item đó chiếm khoảng 10⁻⁴ số cặp, và sai số trên chúng lớn hơn trung bình 1.7–17× (F6).
2. **Cấu trúc phụ thuộc.** Khi e_j tương quan âm với s_j (các vector có điểm cao bị co lại), cùng một mức MSE gây tổn thất recall lớn hơn nhiều so với sai số độc lập.
3. **Tính rời rạc của quyết định.** Có những thay đổi làm tăng MSE nhưng không làm hoán đổi item nào qua ngưỡng, và ngược lại.

**Câu hỏi khoa học trung tâm.** *Đại lượng thống kê nào của sai số lượng tử hoá quyết định recall, và nếu tối ưu trực tiếp đại lượng đó thay vì MSE thì bộ mã hoá thay đổi thế nào?*

**Câu hỏi này có còn giá trị ở cuối 2026 không?** Có:

- Văn liệu đã chỉ ra hiện tượng (MSE/tương quan hạng ≠ quyết định: 2609.09854, 2609.00364, 2610.23931).
- Văn liệu đã có cận flip phân bố-tự do (2609.09854, Định lý 1).
- Chưa có bài nào: (a) tách nguyên nhân bằng can thiệp có đối chứng, (b) đưa ra một đại lượng *dự đoán được recall* trên nhiều quantizer, (c) suy ra từ đó một quy tắc thiết kế bộ mã hoá như chọn clip, cấp phát bit theo item, hay chọn biến đổi.

## 10. Important Unresolved Questions

| ID | Câu hỏi | Vì sao quan trọng | Có thể trả lời trên CPU? |
|---|---|---|---|
| Q1 | Phần nào của tổn thất recall do *mức* sai số, phần nào do *phụ thuộc sai số–điểm số*? | Quyết định nên tối ưu gì | Có (L1–L3) |
| Q2 | Có một đại lượng scalar (σ∂) dự đoán recall@k xuyên quantizer, mức bit, dataset không? | Cho phép chọn thiết kế mà không phải chạy hết | Có |
| Q3 | Clip "tối ưu MSE" có tối ưu cho recall không? | Mọi quantizer vô hướng đều có tham số clip | Có — mô phỏng đã bác bỏ (§12) |
| Q4 | Nên cấp bit cho item theo xác suất được chọn của nó, và xác suất đó có tính giải tích được từ (q̄, Σ_q) không? | Thay đổi bản chất cấp phát (từ chiều sang item) | Có |
| Q5 | Vì sao cấp phát theo tần suất truy vấn thất bại ở IVF-TQ (2605.17415, App. M) và ở d = 768? | Giải được thì bỏ được cản trở chính | Có |
| Q6 | Với query lệch phân phối, biến đổi theo chiều (joint basis) và điều chỉnh theo item có cộng dồn hay thay thế nhau? | Định vị B so với P★ | Có |
| Q7 | Định luật σ∂ có chuyển sang top-1 của LM head / top-k attention không? | Tính tổng quát cho NeurIPS | Có, với mô hình ≤ 1.7B |
| Q8 | Vì sao GPTQ (méo dạng layer thấp hơn) lại cho PPL kém hơn RTN ở 4 bit (F11)? | Cùng họ "proxy ≠ mục tiêu" | Có (thí nghiệm nhỏ) |
| Q9 | Hao hụt c_Q của lưới vô hướng ở 2 bit có giới hạn dưới nào khi bị ràng buộc phần cứng (LUT 4 mức)? | Đóng hướng C | Có |
| Q10 | Hubness ảnh hưởng thế nào đến phân bố π_j và đến lợi ích cấp phát theo item? | Cơ chế cho Q5 | Có |
| Q11 | Recall theo từng query (tail recall) có cải thiện đều hay chỉ ở trung vị? | Robustness/công bằng | Có |
| Q12 | Lượng tử hoá đọc query-aware (đối ngẫu: lượng tử hoá query thay vì database) có cùng định luật không? | Đối xứng lý thuyết | Có |

## 11. Research Gaps

| Gap | Mô tả | Bằng chứng gap còn mở | Mức tin |
|---|---|---|---|
| G★1 | Chưa có lý thuyết định lượng nào nối thống kê sai số *tại ngưỡng top-k* với recall@k, đối chiếu xuyên quantizer | Ba lượt tìm kiếm không thấy. 2609.09854 cho cận flip từng cặp và điểm "close-call risk" (r = 0.97 với flip), nhưng không có dự đoán recall@k xuyên phương pháp | Trung bình |
| G★2 | Chưa có bài nào chỉ ra **co ngót do clip** là cơ chế gây tổn thất recall và đề xuất clip theo recall | Agent tra cứu: NOT FOUND. TurboQuant nói MSE-quantizer làm chệch tích vô hướng (hệ số 2/π) nhưng không bàn về clip | Trung bình |
| G★3 | Cấp phát bit theo item với **propensity giải tích** (không cần log query) | IVF-TQ dùng bộ đếm và thất bại; recommender dùng tần suất truy cập. Không tìm thấy dạng giải tích | Trung bình |
| G4 | Cấp phát bit theo Σ_q và Σ_x cho rotation quantizer với query OOD | Không tìm thấy (B gốc) | Trung bình-cao |
| G5 | Lý thuyết cho hiện tượng GPTQ < RTN | Chỉ có thực nghiệm | Trung bình |
| G6 | Phân rã ba thành phần của c_Q | Không tìm thấy | Trung bình |
| G7 | Quantization nhận biết hubness | Không tìm thấy | Thấp (ít bằng chứng rằng nó quan trọng) |

## 12. First-Principles Insights

Đây là phần mới của tài liệu. Mọi số liệu đều từ mô phỏng chạy trong phiên này. Mã nguồn và kết quả nằm ở `research_plan/sims/`. Dữ liệu tổng hợp: n = 100 000, d = 64, phổ luỹ thừa, cơ sở query trộn cơ sở dữ liệu với cơ sở ngẫu nhiên (OOD), chuẩn vector log-normal, có lệch trung bình. Đây là bằng chứng **Level 1**, chưa phải dữ liệu thật.

### 12.1 Insight I1 — Phân rã tổn thất recall bằng hoán vị [PE]

**Thiết kế can thiệp.** Với mỗi quantizer và mức bit, đo recall@10 trong ba điều kiện:

- **r_gauss:** thay e_j bằng nhiễu Gaussian độc lập có cùng MSE. Chỉ còn *mức* sai số.
- **r_perm:** hoán vị ngẫu nhiên các e_j giữa các item trong cùng một query. Giữ nguyên *hình dạng* phân phối, phá *phụ thuộc* vào s_j.
- **r_act:** sai số thật.

Hiệu r_gauss − r_perm đo ảnh hưởng của hình dạng. Hiệu r_perm − r_act đo ảnh hưởng của coupling.

| B (bit/chiều) | Phương pháp | r_gauss | r_perm | r_act | corr(s, e) |
|---|---|---|---|---|---|
| 3 | rand | 0.813 | 0.810 | **0.322** | âm, mạnh |
| 3 | joint_qaware | 0.926 | 0.929 | **0.595** | âm |
| 3 | iso_geomean | 0.806 | 0.811 | **0.647** | âm, yếu nhất |
| 1 | rand | — | — | 0.019 | |
| 1 | iso_identity (MSE cao nhất 0.206) | — | — | 0.223 | |

**Kết luận.**

- r_gauss ≈ r_perm ở mọi phương pháp: hình dạng phân phối sai số gần như không quan trọng.
- Toàn bộ khoảng cách giữa "recall nếu chỉ có mức sai số" và recall thật nằm ở **coupling**. Coupling cũng *đảo thứ tự xếp hạng phương pháp*: theo r_gauss, joint_qaware tốt nhất; theo r_act, iso_geomean tốt nhất.
- Điều này khớp với dữ liệu thật của repo, nơi iso_geomean thắng ở 1 bit dù MSE cao hơn (F2, F5).

### 12.2 Insight I2 — Định luật biên σ∂ [TP + PE]

**Phát biểu.** Gọi s là điểm số thật, e là sai số. Hồi quy cục bộ e theo s quanh τ_k: e ≈ α + β(s − τ_k) + ε. Đặt σ∂² = Var[ε | s ≈ τ_k]. Thành phần α không đổi thứ hạng. Thành phần β nhân thang điểm với (1 + β) nên chia σ∂ cho |1 + β|. Khi đó, tới bậc nhất:

  recall@k(quantizer) ≈ R_hom(σ∂ / (1 + β)),

với R_hom(σ) là recall khi sai số là Gaussian độc lập có độ lệch chuẩn σ trên cùng tập (q, X).

**Kiểm định 1 — nhiễu tổng hợp có điều khiển** (`sim3b`): v(s) = σ²·exp(cs)/E[exp(cs)], nên MSE cố định trong khi coupling c thay đổi.

| c | quan sát | dự đoán từ σ∂ | dự đoán từ MSE |
|---|---|---|---|
| −1 | 0.958 | 0.959 | 0.745 |
| −0.5 | 0.903 | 0.899 | 0.745 |
| 0 | 0.748 | 0.745 | 0.745 |
| +0.5 | 0.502 | 0.450 | 0.745 |
| +1 | 0.313 | 0.236 | 0.745 |

Định luật đúng tới ±0.005 khi coupling làm giảm phương sai ở biên. Nó lệch tới 0.08 khi phương sai ở biên lớn, vì khi đó các số hạng bậc cao không còn bỏ qua được.

**Kiểm định 2 — quantizer thật** (`sim1b`): 13 cấu hình × 4 mức bit = 52 điểm.

| Chỉ số | Dự đoán từ σ∂ | Dự đoán từ MSE |
|---|---|---|
| Spearman với recall thật (toàn bộ) | **0.986** | 0.674 |
| Spearman ở B = 1 / 2 / 3 / 4 | 0.80 / 0.93 / 0.95 / 0.98 | 0.38 / 0.12 / **−0.37 / −0.57** |
| Sai số tuyệt đối trung bình | 0.068 | 0.237 |
| Chệch trung bình | **−0.067** (dự đoán thấp hơn có hệ thống) | +0.2 |

**Diễn giải trung thực.**

- σ∂ xếp hạng các cấu hình gần hoàn hảo.
- Ở 3–4 bit, MSE xếp hạng *ngược*: cấu hình có MSE thấp hơn lại có recall thấp hơn.
- Giá trị tuyệt đối của dự đoán σ∂ bị chệch thấp khoảng 0.07, nên định luật bậc nhất chưa đủ làm công cụ tiên đoán tuyệt đối. Ứng viên giải thích (cần kiểm): σ∂ được ước lượng trên cửa sổ hữu hạn quanh τ, và phương sai có điều kiện không đồng nhất giữa các query.
- Claim hợp lệ hiện tại: "σ∂ là chỉ báo xếp hạng tốt hơn MSE rất nhiều" [PE]. Claim "σ∂ là định luật định lượng" vẫn chỉ là [TP].

### 12.3 Insight I3 — Coupling chủ yếu do clip, không do nhiễu lượng tử [PE, phát hiện bất ngờ]

**Thiết kế** (`sim1b`, phần b): với `rand` (xoay Haar + lượng tử vô hướng), nhân phạm vi clip với κ ∈ {1, 1.5, 2, 3} lần phạm vi tối ưu MSE (bảng Gaussian của repo). So sánh có và không có dither trừ tại cùng κ.

| B | κ = 1 (MSE-opt) | κ = 1.5 | κ = 2 | κ = 3 | MSE ở κ = 2 so với κ = 1 |
|---|---|---|---|---|---|
| 2 | 0.165 | 0.269 | 0.346 | **0.349** | 2.4× |
| 3 | 0.322 | 0.505 | **0.622** | 0.609 | 2.2× |
| 4 | 0.440 | 0.681 | **0.792** | 0.764 | 2.0× |

*(recall@10, không dither; một seed. Tại B = 1, clip chỉ đổi thang đo nên recall không đổi.)*

Chênh lệch có dither và không dither tại cùng κ không vượt quá 0.035 ở B ≥ 2, theo cả hai chiều. Ở B = 1, dither nâng recall từ 0.019 lên 0.025–0.056, nhưng mức tuyệt đối vẫn rất thấp.

**Kết luận.**

1. **Clip tối ưu MSE là clip sai cho recall.** Mở rộng clip 1.5–2× làm MSE tăng 2–2.4× nhưng recall@10 tăng **gần gấp đôi** (3 bit: 0.32 → 0.62; 4 bit: 0.44 → 0.79).
2. Cơ chế: clip cắt các toạ độ lớn. Toạ độ lớn tập trung ở các vector có chuẩn lớn hoặc nằm theo hướng query, tức đúng các item có điểm cao. Clip vì thế *co* các điểm cao về phía trung bình, tạo corr(s, e) < 0. Đây chính là coupling của I1.
3. **Dither trừ không giúp** [RF ở Level 1] cho giả thuyết "phá phụ thuộc nhiễu lượng tử giúp recall". Phần coupling do nhiễu làm tròn là nhỏ; phần do clip chiếm ưu thế.
4. Hệ quả cho dữ liệu thật [RH, cần kiểm ngay]: mọi phương pháp trong E1 dùng bảng clip Gaussian tối ưu MSE. Recall E1 của *mọi* phương pháp có thể tăng đáng kể chỉ nhờ đổi clip, và **thứ hạng phương pháp có thể đổi**. Đây là kiểm định rẻ nhất, mạnh nhất (X2.1, §25).
5. Liên hệ văn liệu: RaBitQ và TurboQuant-prod dùng bộ ước lượng không chệch. Điều này có thể là lý do thật khiến chúng tốt về recall, chứ không phải nhờ MSE thấp. Cần kiểm trực tiếp với RaBitQ chính thức (X2.4).

### 12.4 Insight I4 — Cấp phát bit theo item [PE có confound]

**Thiết kế** (`sim5`): 100k item. Mỗi item nhận b ∈ {1, …, 6} bit/chiều, cùng phép xoay, với ràng buộc trung bình bit cố định. Item được xếp theo π_j (giải tích, thực nghiệm từ 20k query học, theo chuẩn, hoặc ngẫu nhiên). Phần đầu danh sách nhận nhiều bit hơn.

| Ngân sách trung bình | Đều | Tốt nhất theo π (giải tích / thực nghiệm / chuẩn) | Ngẫu nhiên (cùng phân bổ) |
|---|---|---|---|
| 2 bit | 0.363 | **0.585–0.594** (20% item ở 6 bit, còn lại 1 bit) | 0.27–0.32 |
| 3 bit | 0.448 | **0.593** (25% ở 6 bit, 75% ở 2 bit) | 0.36–0.42 |

**Cấp phát theo item thắng lượng tử đều ở cùng ngân sách, và 2 bit theo item vượt 3 bit đều** (0.59 so với 0.45).

**Confound.** Trên dữ liệu này, chuẩn vector phân phối log-normal, và sắp theo chuẩn cho kết quả gần như bằng π. Lợi ích có thể chỉ là "cho vector chuẩn lớn nhiều bit hơn", một ý đã có trong NEQ (về vai trò của chuẩn) và trong cấp phát theo chuẩn của MIPS.

Kết quả kiểm định phân biệt ở §12.4b.

### 12.5 Insight I5 — Các kiểm định lý thuyết [TP được kiểm số]

- **T1 (fidelity, preconditioner đẳng hướng):** cận (Σ√μ_i)² = 77.594 đạt đúng tại G = geomean. Nhiễu loạn quanh G cho tối thiểu 81.05; identity cho 119.89; whitening cho 137.78. **Đúng, nhưng là kết quả đã biết.**
- **T2 (Hadamard, rate cao):** tỉ số Π a_i s_i / (det Σ_x det Σ_q) bằng 1.000000 với cơ sở chung, và ≥ 1 với cả 2000 ma trận A ngẫu nhiên. **Đúng, đã biết.**
- **T3 (phỏng đoán Jensen) [RF]:** phỏng đoán là đồng nhất hoá phương sai sai số theo item sẽ giảm dương tính giả khi MSE trung bình cố định. Thực đo: dương tính giả giảm từ 11 186 (đồng nhất) xuống 5 329 (log-normal sd = 2), tức **ngược với dự đoán**. Hàm Φ̄(g/σ) chỉ lồi theo σ khi g > √3σ với mọi item. Kiểm lại bằng recall (`sim3`) cho thấy dị phương sai *độc lập với điểm số* chỉ là hiệu ứng bậc hai, đổi dấu theo chế độ: ở σ = 0.4, log-normal(1.0) cho 0.156 so với đồng nhất 0.429. Phần quyết định vẫn là coupling (σ = 0.15: phương sai tăng theo s cho 0.492, giảm theo s cho 0.899, so với 0.743 khi đồng nhất).

### 12.4b Kiểm định phân biệt: dữ liệu chuẩn đơn vị (`sim5b`)

**Thiết kế `sim5b`:** giống sim5, nhưng mọi vector được trừ trung bình rồi chuẩn hoá về chuẩn 1. Lệch query cũng tăng (overlap = 0.1, a_q = 2.0). Vì chuẩn bằng nhau, phân bổ theo chuẩn trở thành gần như ngẫu nhiên. Nếu lợi ích của I4 chỉ đến từ chuẩn, π giải tích sẽ không còn thắng.

| Ngân sách | Đều | π giải tích | π thực nghiệm (2k query học) | Theo chuẩn | Ngẫu nhiên |
|---|---|---|---|---|---|
| 2 bit (1/6 bit, 20% item ở 6 bit) | 0.364 | **0.759** | **0.824** | 0.232 | 0.234 |
| 2 bit (1/4 bit, 33%) | 0.364 | 0.671 | 0.692 | 0.324 | 0.311 |
| 3 bit (2/6 bit, 25%) | 0.575 | **0.804** | **0.844** | 0.444 | 0.441 |
| 3 bit (2/5 bit, 33%) | 0.575 | 0.768 | 0.785 | 0.493 | 0.475 |

**Kết luận [PE, Level 1]:**

- **Confound đã được loại bỏ.** Khi chuẩn đồng nhất, π giải tích vẫn nâng recall@10 từ 0.36 lên 0.76 ở 2 bit. Phân bổ theo chuẩn tụt xuống bằng ngẫu nhiên.
- **2 bit theo item (0.76) vượt 3 bit đều (0.575).**
- Ở đây π thực nghiệm nhỉnh hơn π giải tích (0.82 so với 0.76). Cần lưu ý: π thực nghiệm được tính trên query học *cùng phân phối* với query test, và đây là chế độ thuận lợi cho nó. IVF-TQ cho thấy nó thất bại khi log nhỏ hoặc phân phối trôi (H7, X3.3).
- **Giới hạn lớn:** query tổng hợp gần Gaussian, đúng với giả định của π giải tích. Lợi ích trên dữ liệu thật có thể nhỏ hơn nhiều, nhất là ở d lớn (IVF-TQ: d = 768 thất bại). Đây là lý do X3.1 phải chạy trên T2I (d = 200) **và** DBpedia (d = 1536).

### 12.6 Tổng hợp: một khung thống nhất

Chuỗi các phát hiện trên cho một bức tranh nhất quán:

  **MSE → (I1: hình dạng không quan trọng) → coupling quyết định → (I3: coupling chủ yếu do clip co ngót điểm cao) → (I2: σ∂ đo đúng thứ cần đo) → (I4: đặt bit vào item có xác suất nằm gần biên).**

Khung này dẫn tới phương pháp BTQ (§17) với ba nút điều khiển: clip theo recall, cấp bit theo item, biến đổi theo chiều (đã có).

## 13. Research Idea Bank (≥ 30 ý tưởng)

Ký hiệu: **N** = mức novelty ước lượng sau tra cứu (H cao, M trung bình, L thấp). **C** = chi phí CPU (S < 5 CPU-h, M 5–50, L > 50). **★** = ứng viên đột phá được phân tích sâu ở §15.

| # | Tên | Ý chính | Nhãn | N | C |
|---|---|---|---|---|---|
| I-01 ★ | Định luật σ∂ | Recall@k dự đoán từ σ của phần dư sai số tại τ_k | [TP/PE] | M–H | S |
| I-02 ★ | Recall-optimal clip | Chọn clip cực đại hoá recall (hoặc cực tiểu σ∂), không phải MSE | [PE] | H (NOT FOUND) | S |
| I-03 ★ | BTQ-item | Cấp bit theo item bằng propensity giải tích π_j | [PE] | M (IVF-TQ gần) | M |
| I-04 | Phân rã hoán vị level/shape/coupling | Công cụ chẩn đoán chuẩn cho mọi quantizer | [PE] | M | S |
| I-05 | Clip theo vector (per-vector range) | Đặt phạm vi clip theo max|y_j| hoặc theo quantile của từng vector | [RH] | L–M (RaBitQ dùng thang theo vector) | S |
| I-06 | Bộ ước lượng không chệch có điều kiện theo điểm | Hiệu chỉnh E[ŝ | s] = s bằng hệ số hồi quy β đo trên tập học | [RH] | M | S |
| I-07 ★ | Rerank budget theo σ∂ | Chọn số ứng viên rerank k' = f(σ∂) để đạt recall mục tiêu | [RH] | M | S |
| I-08 | Hubness-aware quantization | Item hub nhận bit nhiều hơn; liên hệ π_j với hubness | [RH] | H (không tìm thấy), giá trị chưa rõ | M |
| I-09 | Propensity cho IVF | π_j tính theo cụm, cấp bit theo cụm thay vì theo item | [RH] | M | M |
| I-10 | π_j khi query không Gaussian | Hỗn hợp Gaussian / ước lượng mật độ trên log query | [RH] | M | S |
| I-11 | BTQ cho KV cache | Key có π_j cao (attention mass lớn) nhận nhiều bit; giải tích từ Σ_q | [RH] | L (ZipCache/MiKV) | M |
| I-12 | σ∂ cho LM head top-1 | Dự đoán flip rate của token theo σ tại biên logit | [RH] | L–M (2611.27155) | M |
| I-13 | σ∂ cho MoE routing | Router top-k trên logit lượng tử | [RH] | L (DREAM-MoE) | M |
| I-14 | Lý thuyết GPTQ < RTN | Error feedback làm tăng coupling sai số–activation ngoài phân phối calib | [RH] | M–H | M |
| I-15 | c_Q decomposition | Đóng hướng C: clip/feedback/Lloyd ở 2 bit | [PE] | M | S |
| I-16 | Clip theo recall cho LLM | Áp clip "tail-preserving" cho weight; xem PPL/flip | [RH] | L–M | M |
| I-17 | Joint Σ_q/Σ_x allocation (B gốc) | Giữ như thành phần | [VF 1 dataset] | M | M |
| I-18 | BTQ + joint basis cộng dồn | Biến đổi theo chiều + bit theo item | [RH] | M | M |
| I-19 | Mã độ dài thay đổi thực tế | Lưu trữ theo khối bit, SIMD theo tầng | [SI] | L | M |
| I-20 | GPTQ/Babai cho database dưới Σ_q | Mã hoá tuần tự với error feedback theo Hessian Σ_q | [RH] | M (chuyển giao) | M |
| I-21 | EVT cho τ_k | Mô hình đuôi Gumbel/GPD để ước lượng mật độ tại biên → hệ số định luật | [TP] | M | S |
| I-22 | Recall-aware training-free calibration | Tìm κ, ngân sách tầng bằng tìm kiếm trên tập học nhỏ | [RH] | M | S |
| I-23 | Định luật σ∂ cho graph ANN | Lỗi điều hướng ≈ flip tại biên beam | [RH] | M (2609.09854 có replay) | M |
| I-24 | Robustness theo query | Recall vùng đuôi (p10) dưới BTQ | [RH] | L | S |
| I-25 | Lượng tử hoá query (đối ngẫu) | σ∂ khi query bị lượng tử | [RH] | L | S |
| I-26 | Dither trừ cho recall | Phá coupling do nhiễu | **[RF L1]** | — | — |
| I-27 | Jensen homogenization | Đồng nhất phương sai | **[RF L1]** | — | — |
| I-28 | Bures/fidelity framing | Diễn giải hình học của preconditioner | [TP] | L | S |
| I-29 | Học κ theo khối chiều | Clip khác nhau cho chiều "query-quan trọng" | [RH] | M | S |
| I-30 | Bộ mã hai tầng (residual) cho item π cao | Item π cao lưu thêm residual 4 bit | [RH] | L–M | M |
| I-31 | Ngưỡng tự thích nghi | Bit theo item thay đổi theo thời gian khi phân phối query trôi | [SI] | M | M |
| I-32 | σ∂ như loss khả vi | Huấn luyện ASH/PQ với loss σ∂ (cần gradient; CPU khả thi ở quy mô nhỏ) | [SI] | M | L |
| I-33 | Phân tích lỗi E1 thật | Đo corr(s,e), σ∂, clip fraction trên T2I thật | [RH] | — (chẩn đoán) | S |
| I-34 | Định luật cho recall@k với k thay đổi | σ∂ phụ thuộc k thế nào | [TP] | M | S |
| I-35 | Lợi ích theo hubness/intrinsic dim | Khi nào BTQ thất bại (d lớn, π phẳng) | [RH] | M | S |
| I-36 | Hiệu chỉnh β cho từng query | Rerank theo ŝ/(1+β̂) | [RH] | L | S |
| I-37 | Chọn phương pháp không cần chạy | Dùng σ∂ trên 1% tập để chọn quantizer | [RH] | M | S |
| I-38 | Clip theo recall cho TurboQuant/E-RaBitQ chính thức | Đo xem họ đã gần tối ưu chưa | [RH] | M | S |

## 14. Hypothesis Bank (≥ 30 giả thuyết kiểm chứng được)

Mỗi giả thuyết có tiêu chí bác bỏ (F). "Dataset thật" = T2I, DBpedia-1536, MSMARCO-384 (khi tạo xong), cùng một bộ OOD bổ sung (§28).

| ID | Giả thuyết | F (bác bỏ nếu…) | Thí nghiệm |
|---|---|---|---|
| H★1 | Trên T2I thật, r_perm − r_act ≥ 0.05 ở 2–3 bit cho ≥ 4/7 phương pháp | < 0.02 cho đa số | X2.2 |
| H★2 | Spearman(σ∂, recall) ≥ 0.9 và lớn hơn Spearman(MSE) ≥ 0.2 trên mỗi dataset thật | < 0.8 hoặc không hơn MSE | X2.3 |
| H★3 | Mở rộng clip (κ ∈ [1.5, 2.5]) tăng recall@10 ≥ 0.05 ở 3 bit cho `rand` trên T2I | Tăng < 0.02 | X2.1 |
| H★4 | κ* tối ưu recall > 1 trên mọi dataset thật, mọi mức bit ≥ 2 | κ* ≈ 1 trên ≥ 1 dataset | X2.1 |
| H★5 | BTQ-item với π giải tích ở 2 bit trung bình ≥ lượng tử đều 3 bit trên ≥ 2 dataset thật | Thua đều 2.5 bit | X3.1 |
| H★6 | Trên dữ liệu chuẩn đơn vị, π giải tích > sắp theo chuẩn ≥ 0.03 recall | Bằng nhau trong CI | X1.5 (sim5b: **qua ở L1**, 0.76 so với 0.23), X3.2 |
| H7 | π giải tích ≥ π thực nghiệm từ 5k query khi log nhỏ (khắc phục thất bại IVF-TQ) | Thực nghiệm thắng ≥ 0.02 | X3.3 |
| H8 | BTQ-item và joint basis cộng dồn (lợi ích tổng ≥ 80% tổng các lợi ích riêng) | Lợi ích tổng ≤ lợi ích lớn hơn | X3.4 |
| H9 | Dự đoán σ∂ khớp recall tuyệt đối trong ±0.05 sau hiệu chỉnh EVT | Sai > 0.1 | X2.5 |
| H10 | Recall-optimal clip giữ lợi ích với RaBitQ/E-RaBitQ chính thức | RaBitQ đã tối ưu (lợi < 0.01) | X2.4 |
| H11 | Lợi ích BTQ giảm khi d tăng nếu π phẳng (đo bằng entropy của π) | Không tương quan | X3.6 |
| H12 | Hub (k-occurrence cao) trùng π cao với Jaccard ≥ 0.5 | Jaccard < 0.2 | X3.7 |
| H13 | σ∂ chọn đúng phương pháp tốt nhất trong ≥ 80% cặp (dataset, bit) dùng 1% dữ liệu | < 60% | X2.6 |
| H14 | Recall p10 theo query tăng ít nhất bằng trung bình dưới BTQ | p10 giảm | X4.4 |
| H15 | Rerank budget k' từ σ∂ đạt recall mục tiêu 0.95 với k' nhỏ hơn quy tắc cố định ≥ 20% | Không nhỏ hơn | X4.5 |
| H16 | Trên ID (DBpedia), lợi ích clip vẫn có nhưng nhỏ hơn OOD | Lớn hơn OOD | X2.1 |
| H17 | corr(s, e) trên dữ liệu thật âm và tỉ lệ với clip fraction của các item top | Không tương quan | X2.2 |
| H18 | LM head top-1: flip rate dự đoán bởi σ∂ (Spearman ≥ 0.8 qua cấu hình) | < 0.6 | X5.1 |
| H19 | Clip tail-preserving cho weight giảm flip top-1 ở cùng PPL | Không giảm | X5.2 |
| H20 | KV cache: BTQ cho key theo attention propensity ≥ ZipCache ở cùng bit | Thua | X5.3 |
| H21 | GPTQ < RTN ở b4 trên Qwen3-0.6B lặp lại với 3 seed calib | Không lặp lại (khác biệt trong CI) | X5.4 |
| H22 | Nếu H21 đúng: hiệu ứng biến mất khi calib trùng miền đánh giá | Không biến mất | X5.5 |
| H23 | c_Q ở 2 bit: clip + Lloyd giải thích ≥ 80% hao hụt; feedback ≤ 10% | Feedback > 30% | X5.6 |
| H24 | Lợi ích recall-clip chuyển sang IVF + quantizer (end-to-end QPS-recall) | QPS-recall không đổi | X4.2 |
| H25 | Chi phí lưu trữ biến thiên bit (offset/tier) ≤ 3% ngân sách | > 10% | X4.3 |
| H26 | σ∂ hoạt động với k ∈ {1, 10, 100} (Spearman ≥ 0.85 mỗi k) | Gãy ở k = 1 hoặc 100 | X2.7 |
| H27 | Lượng tử hoá query cũng tuân định luật σ∂ | Spearman < 0.7 | X2.8 |
| H28 | iso_geomean thắng ở 1 bit do coupling thấp hơn, không do MSE | Hiệu ứng mất khi chuẩn hoá coupling | X2.2 |
| H29 | Trên query ID, joint_qaware không thua pca_recon (H3 gốc của repo) | Thua ≥ 0.01 | E2 đang chạy |
| H30 | Hiệu chỉnh β theo query (ŝ/(1+β̂)) cải thiện recall ≥ 0.01 | Không | X2.9 |
| H31 | π giải tích chịu được lệch query (ước lượng Σ_q từ 1k query) | Recall giảm > 0.03 so với Σ_q từ 20k | X3.5 |
| H32 | Phân rã hoán vị có cùng kết luận ở k = 100 | Đảo kết luận | X2.2 |

## 15. Breakthrough Research Directions (phân tích sâu 8 ứng viên)

Mỗi ứng viên được trình bày theo 16 trường yêu cầu. Để gọn, trường 9 (thí nghiệm) trỏ tới §25.

### BC1 — Selection-Aware Rate–Distortion: định luật σ∂ + recall-optimal clip

1. **Tên:** Selection-aware quantization: σ∂ law and recall-optimal clipping.
2. **Vấn đề:** Proxy MSE xếp hạng sai các quantizer ở bit thấp và bit trung bình.
3. **Động lực:** F5 (dữ liệu thật); I1–I3 (mô phỏng).
4. **Insight:** Recall phụ thuộc vào σ của sai số tại biên top-k. Clip tối ưu MSE làm tăng σ∂ do co ngót các điểm cao.
5. **Giả thuyết:** H★1–H★4, H9, H13.
6. **Novelty:** Hiện tượng MSE ≠ quyết định đã có. Phần mới là đại lượng dự đoán xuyên quantizer, cơ chế clip được kiểm bằng can thiệp (mới ở L1), và quy tắc thiết kế suy ra từ đó (NOT FOUND sau 3 lượt tra cứu). Rủi ro: 2609.09854 đã có "close-call risk"; cần đọc toàn văn để phân biệt.
7. **Toán:** §18.1–18.3.
8. **Cơ chế:** Clip → co ngót các toạ độ lớn → corr(s, e) < 0 → σ∂ tăng → các item gần biên vượt ngưỡng nhiều hơn.
9. **Thí nghiệm:** X2.1–X2.9.
10. **Kỳ vọng:** Recall@10 ở 3 bit trên T2I tăng 0.05–0.25 nhờ chỉ đổi clip [RH]. Spearman(σ∂) ≥ 0.9.
11. **Thất bại có thể:** Dữ liệu thật có chuẩn đồng đều nên clip ít khi kích hoạt; RaBitQ chính thức không dùng clip.
12. **Bác bỏ:** H★3 sai trên T2I và DBpedia; H★2 < 0.8.
13. **Chi phí:** ~10–20 CPU-h.
14. **Tiềm năng NeurIPS:** Cao *nếu* định luật đứng trên ≥ 4 dataset và chuyển sang được LLM (X5.1). Nếu chỉ đứng trên ANN, đây là bài tốt ở SIGMOD/VLDB hoặc NeurIPS poster.
15. **Tiếp tục nếu:** X2.1 và X2.3 qua trên T2I và DBpedia.
16. **Dừng nếu:** cả hai thất bại → chuyển BC3/B1.

### BC2 — BTQ-item: cấp phát bit theo propensity giải tích

1. **Tên:** Boundary-Targeted Quantization, item level.
2. **Vấn đề:** Bit được chia đều cho mọi item, dù đa số item không bao giờ gần biên top-k.
3. **Động lực:** sim5: 2 bit theo item > 3 bit đều.
4. **Insight:** Xác suất item j vào top-k với query Gaussian là π_j ≈ Φ̄((τ − q̄ᵀx_j)/√(x_jᵀΣ_q x_j)). Phân bổ bit tối ưu tăng theo π_j(1 − π_j)-trọng số (§18.4).
5. **Giả thuyết:** H★5, H★6, H7, H8, H11, H31.
6. **Novelty:** IVF-TQ (2605.17415, App. M) đã thử hot/cold bằng bộ đếm và thất bại khi không có oracle. Mới: propensity giải tích không cần log, công thức phân bổ tối ưu, và giải thích thất bại của IVF-TQ.
7. **Toán:** §18.4.
8. **Cơ chế:** Giảm σ∂ tại biên trực tiếp, vì item gần biên được nhiều bit.
9. **Thí nghiệm:** X1.5, X3.1–X3.7.
10. **Kỳ vọng:** Tiết kiệm 0.5–1 bit/chiều ở cùng recall [RH].
11. **Thất bại:** Confound chuẩn (sim5); π phẳng khi d lớn (IVF-TQ ở d = 768); Gaussian query sai.
12. **Bác bỏ:** H★6 sai (π không hơn chuẩn) **và** H★5 sai.
13. **Chi phí:** 20–40 CPU-h.
14. **Tiềm năng:** Trung bình–cao; mạnh nhất khi kết hợp với BC1.
15. **Tiếp tục:** sim5b cho lợi ích ≥ 0.03 so với chuẩn; X3.1 qua.
16. **Dừng:** π giải tích ≤ chuẩn trên dữ liệu thật → thu về "norm-aware allocation" (đã biết) và hạ cấp.

### BC3 — B thu hẹp: cấp phát Σ_q/Σ_x cho rotation quantizer với query OOD (backup B1)

Đã có bằng chứng thật trên T2I (F1). Novelty: không tìm thấy bài trùng ở dạng cấp phát. Lý thuyết đã biết. Venue phù hợp: VLDB/SIGMOD, hoặc NeurIPS ở mức Weak Accept nếu có ≥ 4 dataset và QPS. Thành phần này được giữ trong BTQ như "nút chiều".

### BC4 — Lý thuyết đảo chiều GPTQ < RTN (backup B3)

- **Insight:** Error feedback tối ưu sai số trên phân phối activation calib. Khi đánh giá ngoài miền, các sai số "bù chéo" của GPTQ có thể tăng coupling với hướng activation mới.
- **Kiểm định:** X5.4, X5.5.
- **Novelty:** Lý thuyết còn mở.
- **Rủi ro:** Hiện tượng chỉ có 1 seed (F11) và có thể là nhiễu.

### BC5 — Phân rã c_Q ở 2 bit (backup B2)

Có dữ liệu Level 2–3. Đủ cho một analysis paper hoặc workshop. Chi phí còn lại ≤ 20 CPU-h.

### BC6 — Định luật σ∂ cho các phép chọn trong LLM

LM head top-1, top-k attention, MoE routing. Văn liệu có phần lớn ý tưởng (VSRAQ, DAR, 2611.27155). Giá trị nằm ở *tính thống nhất*: cùng một đại lượng σ∂ dự đoán cả recall ANN lẫn flip token. Khuyến nghị: dùng làm thí nghiệm tổng quát hoá cho BC1, không làm bài riêng.

### BC7 — GPTQ/Babai cho database dưới Σ_q (backup B4)

Mã hoá vector database tuần tự theo toạ độ với error feedback theo ma trận Σ_q (Hessian của MSE kỳ vọng). Là chuyển giao trực tiếp, nhưng có thể kết hợp với BC1 bằng cách thay Hessian bằng trọng số biên. Novelty: M. Chi phí: M.

### BC8 — Hubness-aware quantization

Hub là item xuất hiện trong top-k của nhiều query. Giả thuyết: π cao ↔ hub. Nếu H12 đúng, BC8 là trường hợp riêng của BC2; nếu sai, BC8 là một tín hiệu bổ sung. Rủi ro: hubness ít đúng với query OOD. Tiềm năng thấp khi đứng riêng.
