# PHẦN IV — EXPERIMENTAL MASTER PLAN

## 23. Experimental Strategy

> **Hợp nhất:** protocol chuẩn hiện là §53 (lấy theo V1.0, chặt hơn). Mục này giữ lại làm bối cảnh.

**Nguyên tắc.**

1. **Cổng rẻ trước, đắt sau.** Mỗi tầng chỉ mở khi tầng trước qua tiêu chí.
2. **Đóng băng giao thức trước khi xem kết quả xác nhận.** Tách dev (query test của E1) khỏi confirm (10k query giữ lại, seed hoán vị khác). Lý do: `docs/04_experimental_protocol.md`.
3. **Mọi so sánh ở cùng ngân sách bit**, tính cả overhead: float theo vector, tier id, ma trận A. Quy ước ở §26.
4. **Thống kê theo hmm_experience/02:**
   - bootstrap cặp theo query, 10 000 mẫu, cho Δrecall;
   - ≥ 3 seed (xoay, chọn tập con);
   - W/T/L theo CI 95%;
   - Holm cho nhiều so sánh;
   - meta-analysis DerSimonian–Laird xuyên dataset cho claim tổng quát.
5. **Báo cáo cả âm tính** vào `negative_findings/` và `state/negative_results.md`.

**Thang 5 mức (Level 1–5).**

| Level | Nội dung | Dữ liệu | Nơi chạy | Ngân sách |
|---|---|---|---|---|
| L1 | Toy / tổng hợp: kiểm cơ chế | Gaussian, d = 64, n = 100k | Container (≤ 10 phút/việc) | **Đã làm phần lớn** |
| L2 | Dữ liệu thật nhỏ: tập con 100k, 1k query | T2I, DBpedia, MSMARCO | Kaggle 1 phiên/dataset | ~6–10 CPU-h |
| L3 | Dữ liệu thật đầy đủ (1M), nhiều seed | + ≥ 2 OOD và ≥ 2 ID bổ sung | Kaggle 10–20 phiên song song | ~60–120 CPU-h |
| L4 | So với SOTA chính thức, end-to-end với IVF/graph, QPS | RaBitQ/E-RaBitQ chính thức, SAQ chính thức, TurboQuant | Kaggle | ~60–100 CPU-h |
| L5 | Tổng quát hoá: LLM top-1, KV top-k, d lớn | Qwen3-0.6B/1.7B, Llama-3.2-1B | Kaggle | ~40–80 CPU-h |

## 24. Experiment Inventory (66 thí nghiệm)

Cột "Ưu tiên": P0 (cổng quyết định, chạy trong 48 h), P1 (cốt lõi bài), P2 (củng cố), P3 (tuỳ chọn).

### X1 — Level 1 (tổng hợp)

| ID | Câu hỏi | Trạng thái | Ưu tiên |
|---|---|---|---|
| X1.1 | Phân rã level/shape/coupling | **Xong** (sim1) | — |
| X1.2 | Định luật σ∂ với nhiễu có điều khiển | **Xong** (sim3b) | — |
| X1.3 | σ∂ trên quantizer thật + dither/clip | **Xong** (sim1b) | — |
| X1.4 | BTQ-item với chuẩn log-normal | **Xong** (sim5) | — |
| X1.5 | BTQ-item với chuẩn đơn vị | **Xong** (sim5b) | — |
| X1.6 | Kiểm lý thuyết T1, T2, T3 | **Xong** (sim4) | — |
| X1.7 | κ* theo mức OOD (overlap 0 → 1) và theo k | Chưa | P1 |
| X1.8 | Lợi ích BTQ-item theo d ∈ {64, 256, 768} và hạng hiệu dụng của Σ_q | Chưa | P0 |
| X1.9 | π giải tích khi query là hỗn hợp Gaussian / đuôi nặng | Chưa | P1 |
| X1.10 | Nguồn chệch −0.07 của σ∂: theo query, đuôi nặng, cửa sổ | Chưa | P1 |
| X1.11 | w_j (mật độ biên) so với π_j (xác suất đuôi) | Chưa | P2 |
| X1.12 | Cấp phát liên tục (waterfilling) so với tầng rời rạc {1, 2, 6} | Chưa | P2 |
| X1.13 | BTQ-item + RC-Clip cộng dồn? | Chưa | P1 |
| X1.14 | Mệnh đề 2: kiểm số hằng c ở chế độ nhiễu nhỏ | Chưa | P3 |
| X1.15 | Ảnh hưởng của k ∈ {1, 10, 100} lên phân rã | Chưa | P2 |

### X2 — Level 2–3, chẩn đoán và RC-Clip trên dữ liệu thật

| ID | Câu hỏi | Ưu tiên |
|---|---|---|
| X2.1 | **RC-Clip trên T2I/DBpedia/MSMARCO**: κ ∈ {1, 1.25, 1.5, 2, 2.5, 3} × 7 phương pháp × B ∈ {1, 2, 3, 4} | **P0** |
| X2.2 | **Phân rã hoán vị trên dữ liệu thật** (r_gauss, r_perm, r_act, corr(s, e)) | **P0** |
| X2.3 | **σ∂ so với MSE** như chỉ báo xếp hạng trên dữ liệu thật | **P0** |
| X2.4 | RC-Clip cho RaBitQ / E-RaBitQ chính thức (thư viện C++ hoặc bản Python tham chiếu) | P1 |
| X2.5 | Hiệu chỉnh σ∂ theo query: sai số tuyệt đối của dự đoán recall | P1 |
| X2.6 | σ∂-Select: chọn quantizer từ 1% dữ liệu | P1 |
| X2.7 | σ∂ với k ∈ {1, 10, 100} | P2 |
| X2.8 | Lượng tử hoá query (đối ngẫu) | P3 |
| X2.9 | β-debias theo query | P2 |
| X2.10 | PV-Clip so với RC-Clip toàn cục | P1 |
| X2.11 | κ* chuyển giao giữa dataset (κ học trên T2I áp cho LAION) | P2 |
| X2.12 | Độ nhạy κ* theo số query học (100, 1k, 10k) | P1 |
| X2.13 | Clip fraction của item top so với item ngẫu nhiên | P1 |
| X2.14 | RC-Clip với TurboQuant-MSE và TurboQuant-prod | P2 |
| X2.15 | RC-Clip với SAQ chính thức | P2 |

### X3 — BTQ-item trên dữ liệu thật

| ID | Câu hỏi | Ưu tiên |
|---|---|---|
| X3.1 | **BTQ-item (giải tích) ở B ∈ {1.5, 2, 3} so với đều** | **P0** (T2I), P1 (khác) |
| X3.2 | π giải tích / w_j / thực nghiệm / chuẩn / ngẫu nhiên / hubness | P1 |
| X3.3 | Log nhỏ: π thực nghiệm từ 1k/5k/20k query so với giải tích (tái hiện thất bại IVF-TQ) | P1 |
| X3.4 | BTQ-full: joint basis + RC-Clip + BTQ-item, kiểm tính cộng dồn | P1 |
| X3.5 | Σ_q từ 100/1k/20k query; shrinkage | P1 |
| X3.6 | Lợi ích so với log(AM/GM) của ν, xuyên dataset | P1 |
| X3.7 | Hub so với π cao (Jaccard) | P2 |
| X3.8 | Phân bổ tầng: {1, 2, 6}, {2, 4}, {1, 3, 8}; số tầng | P2 |
| X3.9 | Trôi phân phối query: Σ_q học từ nửa đầu, test nửa sau theo chủ đề | P2 |
| X3.10 | BTQ-cluster (IVF) | P2 |
| X3.11 | Two-stage residual BTQ | P3 |
| X3.12 | Hybrid π (M6) theo kích thước log | P2 |
| X3.13 | BTQ-item với ID query (DBpedia): lợi ích có còn khi P_q ≈ P_x? | P1 |
| X3.14 | d lớn (DBpedia 1536): lặp điều kiện thất bại IVF-TQ | **P0** |

### X4 — SOTA, end-to-end, hiệu năng

| ID | Câu hỏi | Ưu tiên |
|---|---|---|
| X4.1 | So với RaBitQ, E-RaBitQ, SAQ, TurboQuant, LeanVec-OOD/Sphering chính thức ở cùng bit | P1 |
| X4.2 | IVF + quantizer: đường cong recall–QPS (faiss IVF + kernel tự viết) | P1 |
| X4.3 | Overhead lưu trữ thực tế của tầng bit | P1 |
| X4.4 | Recall theo query: p10, p50, p90 | P1 |
| X4.5 | σ∂-Rerank: k' tối thiểu cho recall 0.95 | P2 |
| X4.6 | Thời gian mã hoá (encode) và huấn luyện | P1 |
| X4.7 | Graph ANN (HNSW với khoảng cách lượng tử) | P3 |
| X4.8 | Bộ nhớ đỉnh, độ trễ p99 | P2 |
| X4.9 | Dataset OOD bổ sung: LAION (CLIP text → image), WebVid | P1 |
| X4.10 | Dataset ID bổ sung: Deep1M / GIST1M | P2 |

### X5 — Tổng quát hoá và các hướng phụ

| ID | Câu hỏi | Ưu tiên |
|---|---|---|
| X5.1 | LM head top-1 flip: σ∂ dự đoán flip qua cấu hình RTN/GPTQ/clip | P2 |
| X5.2 | Head-RCClip: flip top-1 ở cùng PPL | P2 |
| X5.3 | KV-BTQ so với ZipCache/MiKV (proxy top-k attention, CPU, seq ≤ 2k) | P3 |
| X5.4 | GPTQ < RTN: 3 seed calib, Qwen3-0.6B b4 | P1 (rẻ) |
| X5.5 | Calib trong miền so với ngoài miền | P2 |
| X5.6 | Hoàn tất c_Q (E4 hướng C) | P1 (đang chạy) |
| X5.7 | MoE routing flip (mô hình MoE nhỏ, nếu có bản CPU-khả thi) | P3 |
| X5.8 | σ∂ cho attention top-k thưa | P3 |
| X5.9 | Σ_q-GPTQ database coding (BC7) | P3 |
| X5.10 | E2 hướng B gốc: DBpedia (H3), MSMARCO (H2) | P0 (đang chạy, chỉ thu) |

### X6 — Tái lập và kiểm soát

| ID | Câu hỏi | Ưu tiên |
|---|---|---|
| X6.1 | Tái lập sim1–sim5b với 3 seed | P1 |
| X6.2 | Tái lập E1 T2I với mã gốc (kiểm tính tất định) | P1 |
| X6.3 | Kiểm rò rỉ: π giải tích dùng Σ_q từ query *học*, không chạm query test | P0 (rà mã) |
| X6.4 | Kiểm công bằng bit (đếm overhead) | P0 (rà mã) |
| X6.5 | Phát hành mã và dữ liệu kết quả (public dataset) | P2 |

Tổng: 15 (X1) + 15 (X2) + 14 (X3) + 10 (X4) + 10 (X5) + 5 (X6) = **69 thí nghiệm** (6 đã xong).

## 25. Detailed Experiment Specifications

Mỗi thẻ dưới đây là đặc tả để Agent thực thi trực tiếp. Mọi đường dẫn là tương đối với gốc repo trên nhánh `cpu-research`. Thư mục làm việc đề xuất: `experiments/selection_aware/` (mới, xem §41).

### Thẻ X2.1 — RC-Clip trên dữ liệu thật [P0]

| Trường | Nội dung |
|---|---|
| Câu hỏi | Clip tối ưu MSE có làm giảm recall trên dữ liệu thật không? κ* là bao nhiêu? |
| Giả thuyết | H★3, H★4, H16 |
| Động lực | sim1b: κ = 2 cho recall 3 bit gấp 1.9× so với κ = 1 |
| Điều kiện tiên quyết | Dataset public T2I, DBpedia (đã có). MSMARCO (cần thu và tạo theo MANIFEST) |
| Toán | §18.3 |
| Dữ liệu | Dev: tập con 200k item + 1k query test (L2). Sau đó 1M + 10k query (L3) |
| Mô hình | `qvs.Encoder` với tham số clip mới (thêm `clip_scale` κ vào `Encoder.__init__`; mặc định 1.0 giữ hành vi cũ) |
| Baseline | κ = 1 (hiện trạng repo) |
| Phương pháp | 7 phương pháp × κ ∈ {1, 1.25, 1.5, 2, 2.5, 3} × B ∈ {1, 2, 3, 4} × seed {0, 1, 2} |
| IV / DV / Control | IV: κ, B, phương pháp. DV: recall@10, recall@100, r10_rerank100, MSE, mse_top, σ̂∂, corr(s, e), clip fraction. Control: cùng phép xoay theo seed, cùng GT |
| Metric | Δrecall@10(κ*) − recall@10(κ = 1), CI 95% bootstrap theo query |
| Siêu tham số | κ trên lưới. κ* chọn trên **query học** (1k), báo cáo trên **query test** |
| Seed | 3 |
| Triển khai | (1) thêm `clip_scale` vào `qvs/core.py`, kèm test: κ = 1 cho kết quả trùng bit với code cũ. (2) runner mới `experiments/selection_aware/run_x21.py`, ghi JSON lines theo schema của E1 cộng thêm cột kappa, sigma_b, corr_se, clipfrac_top. (3) đóng gói bằng `kaggle/build.py` |
| Lệnh (mẫu) | `python build.py '{"data":"t2i","B":3,"kappas":[1,1.25,1.5,2,2.5,3],"methods":[...],"seeds":[0,1,2],"sub":200000}' run.py` rồi push qua `kaggle_ops.orchestrate` |
| CPU / RAM / thời gian | T2I 200k: ~0.5 CPU-h mỗi B. 1M: ~2–3 CPU-h mỗi B (ước lượng; đo lại ở L2) |
| Song song | 1 phiên/(dataset, B): 3 × 4 = 12 phiên |
| Output | `results/x21_<data>_b<B>.jsonl` |
| Thành công | Δrecall@10 ≥ 0.05 ở B = 3 cho `rand` trên ≥ 2/3 dataset, CI không chứa 0 |
| Thất bại | Δ < 0.02 trên mọi dataset |
| Bác bỏ | κ* = 1 trên ≥ 2 dataset → I3 không chuyển sang dữ liệu thật |
| Phân tích | Bảng Δ theo (dataset, B, phương pháp). Hồi quy Δ theo clipfrac_top và corr_se. Vẽ recall–κ |
| Dừng sớm | Nếu L2 trên T2I cho Δ < 0.01 ở mọi B, dừng L3 và ghi âm tính |
| Quyết định | Qua → X2.4, X3.4. Thất bại → BC1 hạ cấp; giữ BC2 nếu X3.1 qua |

### Thẻ X2.2 — Phân rã hoán vị trên dữ liệu thật [P0]

| Trường | Nội dung |
|---|---|
| Câu hỏi | Trên dữ liệu thật, coupling có chiếm phần lớn tổn thất recall như ở L1 không? |
| Giả thuyết | H★1, H17, H28, H32 |
| Dữ liệu | T2I, DBpedia: 200k item, 1k query |
| Phương pháp | Với mỗi (phương pháp, B) của E1: tính E = Ŝ − S trên ma trận 1k × 200k; r_gauss (nhiễu i.i.d. cùng MSE), r_perm (hoán vị cột trong từng hàng), r_act |
| DV | Ba recall, corr(s, e) toàn cục và tại top-100 |
| Thống kê | Bootstrap theo query cho (r_perm − r_act) |
| CPU / RAM | Ma trận 1k × 200k float32 = 0.8 GB; 28 cấu hình × 3 phép tính: ~1 CPU-h |
| Thành công | r_perm − r_act ≥ 0.05 cho ≥ 4/7 phương pháp ở B ∈ {2, 3} |
| Bác bỏ | r_perm ≈ r_act (\|Δ\| < 0.02) cho đa số → coupling không quan trọng trên dữ liệu thật; P★ mất trụ C1 |
| Quyết định | Bác bỏ → chuyển trọng tâm sang BC2 hoặc B1 |

### Thẻ X2.3 — σ∂ so với MSE trên dữ liệu thật [P0]

| Trường | Nội dung |
|---|---|
| Câu hỏi | σ∂ có xếp hạng các cấu hình tốt hơn MSE không? |
| Giả thuyết | H★2, H13 |
| Dữ liệu | Toàn bộ cấu hình của X2.1 (7 × 6 × 4 = 168 cấu hình mỗi dataset) |
| Phương pháp | Algorithm 2 với w ∈ {k/2, k, 2k}. R_hom được tính bằng nhiễu i.i.d. trên cùng (q, X), lưới σ dày (30 điểm) |
| DV | Spearman và Kendall giữa (−σ̃, −MSE, −mse_top, close-call risk của 2609.09854 nếu tái hiện được) và recall@10; MAE của dự đoán tuyệt đối |
| Thống kê | CI bootstrap theo cấu hình; kiểm Steiger cho chênh lệch hai tương quan phụ thuộc |
| Thành công | ρ(σ̃) ≥ 0.9 và ρ(σ̃) − ρ(MSE) ≥ 0.2 trên mỗi dataset; ρ(σ̃) không thua close-call risk |
| Bác bỏ | ρ(σ̃) < 0.8 hoặc không hơn mse_top |
| Lưu ý | So sánh với **mse_top** là bắt buộc, vì đó là baseline mạnh và tự nhiên nhất mà reviewer sẽ đòi |

### Thẻ X3.1 — BTQ-item trên dữ liệu thật [P0 cho T2I]

| Trường | Nội dung |
|---|---|
| Câu hỏi | Cấp bit theo propensity giải tích có thắng lượng tử đều trên dữ liệu thật không? |
| Giả thuyết | H★5, H★6, H7 |
| Dữ liệu | T2I (L2: 200k; L3: 1M), sau đó DBpedia (X3.14), MSMARCO |
| Baseline | Đều B; đều B + 0.5; đều B + 1; phân bổ theo chuẩn; ngẫu nhiên; π thực nghiệm (5k, 20k query học); IVF-TQ-style hot/cold 6/2 theo bộ đếm |
| Phương pháp | Algorithm 3. Quantizer nền: `iso_identity` và `rand` (cùng phép xoay mọi tầng), có và không có RC-Clip |
| Ngân sách | B ∈ {1.5, 2, 3}. Tính overhead tier id = 0 (layout theo khối) và kiểm bằng X4.3 |
| DV | recall@10/100, r10_rerank100, recall p10 theo query |
| Seed | 3 |
| CPU | Mã hoá 6 mức bit × 1M × 200: ~1 CPU-h; chấm điểm 10k query: ~1 CPU-h |
| Thành công | BTQ-item ở B = 2 ≥ đều B = 2.5, CI không chứa 0, trên T2I |
| Thất bại | ≤ đều B = 2 + 0.01 |
| Bác bỏ H★6 | π giải tích không hơn chuẩn trong CI |
| Quyết định | Qua → X3.4, X3.14, X4.1. Thất bại trên T2I → BC2 dừng; P★ thu về BC1 |

### Thẻ X3.14 / X1.8 — Chế độ d lớn [P0]

| Trường | Nội dung |
|---|---|
| Câu hỏi | Lợi ích của BTQ-item có sụp đổ ở d lớn như IVF-TQ báo cáo không? |
| Dự đoán | Lợi ích ∝ log(AM/GM) của ν. DBpedia-1536 (ID) có ν phẳng hơn T2I |
| L1 (X1.8) | Tổng hợp d ∈ {64, 256, 768}, hạng hiệu dụng Σ_q ∈ {8, 32, d} → bản đồ lợi ích |
| L3 (X3.14) | DBpedia 890k × 1536 |
| Thành công | Dự đoán log(AM/GM) xếp hạng đúng lợi ích (Spearman ≥ 0.8 qua cấu hình L1 + dataset thật) |
| Ý nghĩa | Thành công ở đây biến một thất bại đã công bố (IVF-TQ) thành một **dự đoán đúng của lý thuyết**. Đây là loại bằng chứng reviewer đánh giá cao |

### Thẻ X5.4 — GPTQ < RTN lặp lại? [P1, rẻ]

| Trường | Nội dung |
|---|---|
| Câu hỏi | F11 có phải nhiễu của một seed không? |
| Thiết lập | Qwen3-0.6B, b4 g128, 3 seed calib (128 mẫu C4), đánh giá WikiText-2 và C4 (`cq.py` đã có) |
| Thống kê | Bootstrap theo chunk đánh giá |
| Thành công (hiện tượng thật) | GPTQ − RTN > 0 với CI không chứa 0 trên ≥ 2/3 seed và trên WikiText-2 |
| CPU | ~3 CPU-h |
| Quyết định | Thật → X5.5 và BC4. Không thật → ghi [RF], đóng BC4 |

### Thẻ X2.4 / X4.1 — SOTA chính thức [P1]

| Trường | Nội dung |
|---|---|
| Baseline bắt buộc | RaBitQ (1 bit + estimator), Extended RaBitQ (2–8 bit), SAQ (mã chính thức), TurboQuant (MSE và prod), LeanVec-OOD / LeanVec-Sphering (Intel SVS, có thể chỉ có bản nhị phân; nếu không cài được, ghi rõ), ScaNN anisotropic (faiss hoặc scann CPU) |
| Cách so | Cùng bit/chiều, đã tính overhead. Đánh giá recall@10 trước và sau rerank, và QPS tại recall 0.9 / 0.95 |
| Rủi ro | Cài đặt thư viện C++ trên Kaggle CPU (cần internet; đã có tiền lệ `pip faiss-cpu`). Nếu không build được, dùng bản Python tham chiếu và ghi rõ là "reimplementation" |
| Thành công | BTQ-full ≥ SOTA tốt nhất ở cùng bit trên ≥ 3/4 dataset OOD; không thua > 0.01 trên ID |

## 26. Baseline Reproduction Plan

**Bước 1 — tái lập nội bộ (X6.2).** Chạy lại E1 T2I với seed 0 bằng mã gốc. recall@10 phải trùng `e1b_t2i.json` tới 10⁻⁴. Nếu không trùng, dừng mọi việc và tìm nguồn bất định (BLAS, thứ tự luồng).

**Bước 2 — baseline ngoài:**

| Baseline | Nguồn | Kiểm tính đúng |
|---|---|---|
| RaBitQ / E-RaBitQ | Mã chính thức của tác giả (GitHub, gắn theo paper 2405.12497 / 2409.09913) | Tái lập một điểm trong bảng của paper (ví dụ recall trên SIFT/GIST với rerank) trong ±0.01 |
| SAQ | Mã chính thức (2509.12086) | Như trên |
| TurboQuant | Mã tham chiếu nếu có; nếu không, tự cài theo thuật toán trong paper, và **ghi rõ "reimpl."** | Kiểm MSE so với công thức lý thuyết của paper |
| ScaNN anisotropic | Thư viện scann (CPU) | Tái lập trên GloVe-100 |
| LeanVec-OOD | Intel SVS | Nếu không cài được: ghi "not available", không dùng bản tự cài như bằng chứng |
| IVF-TQ hot/cold | Tự cài theo App. M của 2605.17415 | Tái hiện hiện tượng "hot set từ warmup bỏ sót ~30%" trên một dataset |

**Quy ước ngân sách bit** (bắt buộc ghi vào mọi bảng): bit/chiều hiệu dụng = (bit mã + float theo vector × 32 + tier id + phần chia sẻ của ma trận A và bảng LUT) / d. Phần ma trận A chia cho n nên gần 0 với n = 1M; vẫn phải ghi.

## 27. Ablation and Falsification Plan

| Ablation | Bỏ gì | Câu hỏi |
|---|---|---|
| A1 | RC-Clip (κ = 1) | Bao nhiêu lợi ích của BTQ-full đến từ clip? |
| A2 | BTQ-item (đều) | Bao nhiêu từ cấp phát theo item? |
| A3 | Joint basis (xoay ngẫu nhiên) | Bao nhiêu từ nút chiều? |
| A4 | π giải tích → chuẩn | Có phải chỉ là chuẩn? |
| A5 | π giải tích → ngẫu nhiên (cùng phân bổ tầng) | Có phải chỉ là trộn tầng? |
| A6 | w_j → π_j | Dạng propensity có quan trọng? |
| A7 | Σ_q → I (chỉ dùng q̄) | Hiệp phương sai query có cần không? |
| A8 | q̄ → 0 (chỉ Σ_q) | Trung bình query có cần không? |
| A9 | κ* chọn trên test (oracle) so với chọn trên học | Mức lạc quan của việc chọn κ |
| A10 | Số tầng 2 so với 3 | Độ phức tạp có cần? |

**Thí nghiệm có thể bác bỏ toàn bộ hướng** (đặt trước, không đổi sau khi xem kết quả):

1. X2.2 cho r_perm ≈ r_act trên T2I **và** DBpedia → C1 sai.
2. X2.3 cho ρ(σ̃) ≤ ρ(mse_top) → C2 không có giá trị thêm.
3. X2.1 cho κ* = 1 → C3 sai.
4. X3.1 cho π giải tích ≤ chuẩn → C4 sai.

**Nếu ≥ 3/4 bị bác bỏ → dừng P★, chuyển B1.**

## 28. Robustness and Generalization Plan

| Trục | Phạm vi | Dataset / thiết lập |
|---|---|---|
| OOD ↔ ID | OOD: T2I (text → image), LAION (CLIP text → image), MSMARCO (query → passage). ID: DBpedia-1536, Deep1M hoặc GIST1M | Thêm ít nhất 1 OOD ngoài T2I (LAION hoặc WebVid) — HANDOFF đánh dấu LAION là việc đắt, cần chủ repo duyệt |
| Số chiều | 96 (Deep) – 200 (T2I) – 384 (MSMARCO) – 1536 (DBpedia) | Kiểm lý thuyết d lớn |
| k | 1, 10, 100 | X2.7 |
| Mức bit | 1, 1.5, 2, 3, 4 | |
| Kích thước log query | 100 → 100k | X2.12, X3.3, X3.5 |
| Trôi phân phối | Học từ một nửa chủ đề, test nửa kia | X3.9 |
| Theo query | p10 / p50 / p90 recall | X4.4 |
| Chế độ cực trị | B = 1; d = 1536; query hoàn toàn ngẫu nhiên (Σ_q = I) — chế độ BTQ phải không thắng | Kiểm chứng rằng lý thuyết dự đoán đúng *khi nào không có lợi ích* |

## 29. CPU Resource Allocation

> **Hợp nhất:** ngân sách và cổng hiện hành ở §55. Đơn vị "CPU-h" trong Phần IV được hiểu là *session-h* (1 phiên Kaggle 4 vCPU trong 1 giờ).

Tài nguyên: ~10 tài khoản × 5 phiên = **50 phiên song song tối đa**, mỗi phiên 4 vCPU (2 nhân thật), 30 GB, ≤ 12 h. Quy tắc từ `quy_tac_toi_uu/03–05`: song song bằng process, không bằng luồng BLAS; đặt `OMP_NUM_THREADS = 2`; phiên nên chạy 1–6 h để giảm rủi ro hỏng giữa chừng.

| Giai đoạn | Thí nghiệm | Phiên | CPU-h ước lượng | Thời gian tường |
|---|---|---|---|---|
| G★1 (48 h) | X2.1-L2, X2.2, X2.3 (T2I, DBpedia), X3.1-L2 (T2I), X1.8, X5.4, X6.3/6.4 | ~14 | 10–20 | 1 ngày |
| G★2 (tuần 1–2) | X2.1-L3, X3.1-L3, X3.2–3.5, X3.13–14, X2.5, X2.10, X2.12 | ~30 | 60–100 | 3–5 ngày |
| G★3 (tuần 3–5) | X4.1–4.6, X4.9, X2.4, X2.14–15 | ~40 | 80–120 | 1–2 tuần |
| G★4 (tuần 6–8) | X5.1–5.3, X5.5, X6.1, X1 còn lại | ~20 | 40–80 | 1 tuần |
| Dự phòng | Chạy lại, lỗi | — | 30% của tổng | — |
| **Tổng** | | | **~250–400 CPU-h** | **~8 tuần** |

Container của Agent chỉ dùng cho: viết mã, test đơn vị, L1 ≤ 10 phút, gộp kết quả, phân tích thống kê, vẽ hình.

## 30. Parallel Execution Strategy

- **Song song theo (dataset × B × seed).** Mỗi phiên làm một ô, ghi JSONL riêng, gộp ở container. Đây là mẫu E2 đã dùng (`qvs-e2-dbp-b*`).
- **Trong một phiên:** chia query thành 2 khối và chạy 2 process (`kaggle_ops.par.pmap`), mỗi process 1 luồng BLAS. Mã hoá database chạy một lần rồi lưu `.npy` vào `/kaggle/working`.
- **Tái sử dụng:** mã hoá theo (dataset, phương pháp, B, κ, seed) là bước đắt nhất; X2.1, X2.2, X2.3 dùng chung một lượt mã hoá. Hợp nhất ba thí nghiệm này vào một runner `run_x2core.py` để tiết kiệm ~3×.
- **Dataset trung gian:** lưu mã đã encode và ma trận điểm số của tập con dev thành dataset Kaggle public (`publish_dataset.py`), để các phiên sau đọc thay vì tính lại.
- **Lập lịch:** `kaggle_ops.plan` (LPT, gom theo tài khoản), `kaggle_ops.orchestrate --wave`. Tuân theo cổng API 1.5 s.

## 31. Experiment Dependency Graph

```
X6.3, X6.4 (rà mã: rò rỉ, công bằng bit)
   │
   ├──► X2-core (X2.1 + X2.2 + X2.3) on T2I, DBpedia  ──► G★1 decision
   │         │                                            │
   │         ├──► X2.5, X2.10, X2.12, X2.13               │
   │         └──► X2.4, X2.14, X2.15 (official SOTA clip) │
   │                                                      │
   ├──► X1.8 ──► X3.14 (large d)                          │
   ├──► X3.1-L2 (T2I) ──► X3.1-L3 ──► X3.2..X3.5, X3.13   │
   │                          └──► X3.4 (BTQ-full) ◄──────┘
   │                                   │
   │                                   ├──► X4.1 (SOTA), X4.2 (QPS), X4.3, X4.4
   │                                   └──► X4.9 (LAION/WebVid)
   │
   ├──► X5.10 (collect E2, independent)
   ├──► X5.4 ──► X5.5 (BC4)
   └──► X5.6 (C closing, independent)
                                         X5.1, X5.2 (LLM generalisation) after G★2
```

**Đường găng:** X6.3/6.4 → X2-core → X3.1 → X3.4 → X4.1/X4.2 → viết bài. Độ dài ~5–6 tuần nếu không có sự cố.

## 32. Research Decision Tree

> **Hợp nhất:** cây này chạy sau cổng G0 và song song với G1 (baseline chính thức). Cây quyết định hợp nhất ở §55.

```
G★1 (after 48h):
 ├─ X2.2 coupling real (≥0.05) AND X2.1 κ*>1 (Δ≥0.05)
 │     → P★ confirmed core. Go G★2 full.
 ├─ coupling real BUT κ*≈1
 │     → coupling from another source (e.g., rotation, per-vector scale).
 │       Investigate with X2.13; keep C1, C2; drop C3; P★ = σ∂ + BTQ-item
 ├─ coupling weak (<0.02) BUT X3.1 BTQ-item wins
 │     → Pivot to BC2-only paper (item allocation with analytic propensity,
 │       explains IVF-TQ failure). Venue: NeurIPS if X3.14 confirms theory; else VLDB.
 └─ everything fails
       → B1 (narrowed B, DB venue) + BC5 (C analysis report). Record all negatives.

G★2 (week 2):
 ├─ BTQ-full ≥ uniform+1 bit on ≥2 OOD datasets → G★3 (SOTA, QPS)
 ├─ gain only on OOD, none on ID → claim scoped to OOD (honest), still fine
 └─ gain disappears at L3 (1M) vs L2 (200k) → investigate n-dependence (τ density);
                                               if unexplained, downgrade.

G★3 (week 5):
 ├─ beats official RaBitQ/E-RaBitQ/SAQ at equal bits on ≥3/4 OOD → NeurIPS main track
 ├─ ties SOTA but RC-Clip improves SOTA itself → reframe: "a plug-in for any quantizer"
 └─ loses to SOTA → paper becomes analysis (C1–C3) + method as diagnostic; workshop/TMLR
```

## 33. Success, Failure and Pivot Criteria

| Mức | Tiêu chí |
|---|---|
| **Thành công NeurIPS main** | (a) C1–C3 đứng trên ≥ 4 dataset (≥ 2 OOD, ≥ 2 ID), meta-analysis CI không chứa 0. (b) BTQ-full tiết kiệm ≥ 0.75 bit/chiều ở cùng recall@10, hoặc tăng recall ≥ 0.05 ở cùng bit, so với SOTA chính thức tốt nhất trên OOD. (c) σ∂ dự đoán thứ hạng ≥ 0.9. (d) Một dự đoán định lượng *không hiển nhiên* đúng: điều kiện d lớn (X3.14) hoặc κ* theo mức OOD (X1.7) |
| **Thành công một phần** | (a) và (c) đúng, (b) chỉ so với baseline nội bộ → analysis paper mạnh (NeurIPS poster khả dĩ, hoặc TMLR) |
| **Thất bại** | Cả bốn thí nghiệm bác bỏ của §27 đều bác bỏ |
| **Pivot** | Theo §32 |
| **Kill hoàn toàn P★** | Sau G★2 mà BTQ-full không vượt đều + 0.5 bit trên bất kỳ dataset thật nào |
