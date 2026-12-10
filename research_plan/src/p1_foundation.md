# PHẦN I — RESEARCH FOUNDATION

## 1. Executive Summary

**Bối cảnh.** Repo `Quantize-CPU` (nhánh `cpu-research`) nhắm NeurIPS 2027 với ràng buộc **chỉ dùng CPU**: container 4 vCPU/15 GB và phiên CPU Kaggle (4 vCPU, ~30 GB RAM, ≤ 12 h, 5 phiên/tài khoản, ~10 tài khoản có token theo HANDOFF_WORK §3). Ngày 10/12/2026 có ba hướng: **B** (chính) — biến đổi và cấp phát bit theo Σ_q và Σ_x cho quantizer dựa trên phép xoay (RaBitQ/TurboQuant/SAQ) trong truy hồi vector; **C** (phụ) — từ Tiered Waterfilling (đã bị bác bỏ) sang phân rã hao hụt lưới lượng tử c_Q của GPTQ; **A** — đã dừng vì mất novelty.

**Đánh giá độc lập của tài liệu này.**

- Hướng B có tín hiệu thực nghiệm thật ([VF] E1 T2I: +5–9 điểm recall@10 ở 2–4 bit), nhưng **lõi lý thuyết dự kiến làm đóng góp chính đã bị chiếm phần lớn**: preconditioner G = Σ_x⁻¹ # Σ_q xuất hiện tường minh trong Matrix (arXiv:2611.40712) và ngầm định là phép biến đổi tối ưu của WUSH (arXiv:2512.00956, ICML 2026) / WUSH-KV (arXiv:2609.38121); đẳng thức min tr(GΣ_x)tr(G⁻¹Σ_q) = (tr|Σ_x^{1/2}Σ_q^{1/2}|)² là công thức biến phân Alberti (fidelity) cổ điển. "Joint basis + waterfilling" là mã hoá biến đổi kinh điển dưới méo dạng có trọng số (Huang–Schultheiss; WaterSIC/HRQMM-II cho bài toán đối ngẫu trọng số–activation). Còn lại: cấp phát bit kết hợp Σ_q/Σ_x cho quantizer dựa trên phép xoay với query OOD (không tìm thấy bài trùng) — đủ cho một bài hệ thống/DB, **chưa đủ** cho Strong Accept NeurIPS.
- Hướng C cho một phân tích có giá trị (hao hụt ~1.1 bit ở 2 bit; phân rã clip/feedback/Lloyd — không tìm thấy bài làm đúng phân rã này) nhưng nhiều khả năng chỉ là analysis paper/workshop. Bất thường "GPTQ b4 tệ hơn RTN b4" có tín hiệu độc lập trong văn liệu (2611.27155, 2611.00486) và còn mở về lý thuyết.
- **Phát hiện chính của tài liệu** (đọc lại dữ liệu thô E1 của repo): trung bình MSE tích vô hướng — mục tiêu mà RaBitQ, SAQ, EZPQ, TurboQuant và chính `joint_qaware` tối ưu — **không dự đoán được recall ở bit thấp**: ở 1 bit trên T2I, tương quan hạng Spearman giữa (−MSE) và recall@10 qua 7 phương pháp chỉ **0.18** (2 bit: 0.89; 3–4 bit: 1.00) [VF, `repo:experiments/vector_search/results/e1b_t2i.json`]. `pca_qaware` có MSE thấp hơn `rand` 30% nhưng recall thấp hơn 26% [VF].

**Đóng góp khoa học đề xuất (hướng chủ đạo P★ — "Selection-Aware Quantization").**

1. *Cơ chế:* tách tổn thất recall thành ba phần bằng can thiệp có đối chứng: (a) **mức** sai số (MSE), (b) **hình dạng** phân phối sai số, (c) **ghép sai số–điểm số** (selection coupling). Trên dữ liệu tổng hợp lệch phân phối, (c) chiếm gần như toàn bộ: recall 3 bit của `rand` là 0.81 nếu sai số được hoán vị giữa các item nhưng chỉ 0.32 khi giữ nguyên [PE, `sim:sim1.json`].
2. *Định luật biên:* recall@k ≈ R_hom(σ∂), với σ∂ là độ lệch chuẩn phần dư sai số **tại ngưỡng top-k** sau khi bỏ thành phần đơn điệu. Xếp hạng 52 cấu hình quantizer bằng σ∂ đạt Spearman 0.99, so với 0.67 khi dùng MSE; dự đoán tuyệt đối bị chệch thấp khoảng 0.07 [TP + PE, `sim:sim3b.json`, `sim:sim1b.json`].
3. *Phương pháp BTQ:* (i) **phân bổ bit theo item** theo xác suất được chọn π_j, tính giải tích từ (q̄, Σ_q) mà không cần huấn luyện; (ii) bộ ước lượng không ghép (per-vector scale, dither trừ, không cắt đuôi); (iii) biến đổi theo khối query-aware của repo làm thành phần chiều. Mô phỏng: 2 bit trung bình phân bổ theo item vượt lượng tử đều 3 bit, kể cả khi chuẩn vector đồng nhất (0.76 so với 0.575) [PE, `sim:sim5b.json`]. Thêm vào đó, **clip theo recall** (nới clip 1.5–2×) nâng recall ~2× ở 3–4 bit [PE, `sim:sim1b.json`].
4. *Tổng quát hoá (thứ cấp):* cùng khung áp dụng cho lựa chọn top-1 của LM head, top-k attention và routing MoE; văn liệu đã có phần của ý này cho LLM (VSRAQ, DAR, 2611.27155) nên chỉ dùng làm thí nghiệm tổng quát hoá, không làm claim chính.

**Quyết định đề xuất cho người dùng (cần xác nhận):** (1) chuyển trọng tâm B sang P★, giữ `joint_qaware` làm thành phần; (2) đóng C bằng một báo cáo phân tích ngắn sau khi thu E2/E4 đang chạy; (3) chạy cổng quyết định G★1 (≈ 6–10 CPU-giờ Kaggle) trong 48 giờ tới — nếu định luật σ∂ không đứng trên ≥ 2 dataset thật, quay về B thu hẹp (B1).

## 2. Repository Analysis

### 2.1 Phạm vi đã đọc

Đã đọc toàn bộ: `CLAUDE.md`, `README.md`, `HANDOFF_WORK.md`, `HANDOFF_RESEARCH.md`, `DATASETS.md`, `docs/` (00, 01, 01b, 03 deep dive, 04, 05, 06), `state/` (STATUS, decision_log, gaps, watch_queries; thư mục hypotheses/experiments/papers **rỗng**), `positive_findings/`, `negative_findings/`, `experience_good/`, `experience_faults/`, `quy_tac_toi_uu/` (00–06), `kaggle_ops/` (README, config), `templates/`, `hmm_experience/` (README, 02 phương pháp; 01 vận hành và `src/` chỉ đọc mục lục và phần được trích — đây là bài học vận hành từ dự án khác, không chứa kết quả khoa học của dự án này). Mã nguồn đọc trực tiếp: `experiments/vector_search/qvs/core.py`, `methods.py`, `run_e1*.py`, `kaggle/runner_tail.py`, `kaggle/build.py`, `kaggle/MANIFEST.md`; `experiments/direction_c/cq.py` (cấu trúc + docstring), `report.md`, `HANDOFF_C.md`. Kết quả thô đọc trực tiếp: `e1_t2i.json` (60 dòng), `e1b_t2i.json` (56 dòng).

**Không có trong nhánh** (nên không thể kiểm): dữ liệu thô hướng C (`results/` nằm ở container cũ), output E2 DBpedia/MSMARCO (đang chạy lúc bàn giao), ba báo cáo tài liệu nằm ngoài repo.

### 2.2 Kiến trúc mã

| Thành phần | Vai trò | Nhận xét chất lượng |
|---|---|---|
| `qvs/core.py` | `Encoder` (biến đổi khả nghịch A, xoay ngẫu nhiên trong khối cùng bit, lượng tử vô hướng midrise có clip Gaussian tối ưu theo bảng, ước lượng ⟨q,x⟩ = ⟨q,μ⟩ + ⟨A⁻ᵀq, ŷ⟩), `allocate_bits` (tham lam, chính xác khi δ lồi), `topk_ip`, `recall_at` | Sạch, có test. **Lưu ý khoa học:** clip là theo σ toàn cục của từng chiều, không theo vector → sinh ghép sai số–điểm số cho vector chuẩn lớn (xem §12). `isotropic=True` dùng thêm 1 float/vector |
| `qvs/methods.py` | `rand`, `pca_recon` (≈SAQ tự cài), `pca_qaware`, `iso_identity/whiten/geomean`, `joint_qaware`, `leanvec_ood` (Frank–Wolfe trên Fantope) | `rand` **không phải** RaBitQ thật (RaBitQ dùng mã nhị phân + bộ ước lượng không chệch có hệ số hiệu chỉnh); cần baseline chính thức |
| `run_e1*.py`, `kaggle/runner_tail.py` | E1/E2: MSE trên 1000×20000 cặp, MSE trên top-10 thật, recall@10/100, rerank top-100 | Đúng; recall qua faiss IndexFlatIP |
| `direction_c/cq.py` | GPTQ fp64 (khớp IST-DASLab 1e-10), RTN, phổ SIC/KLT, R_crit, Tiered GPTQ, E4 (MSE-clip, LUT Lloyd, feedback-aware), PPL | Chất lượng cao, 17 test |
| `kaggle_ops/` | plan/orchestrate/par/publish_dataset | Port từ HMM, **chưa chạy thật** sau port |

### 2.3 Tài nguyên tính toán và dữ liệu

| Tài nguyên | Chi tiết | Nguồn |
|---|---|---|
| Kaggle CPU | 4 vCPU (2 core + HT), ~30 GB RAM, ≤ 12 h, 5 phiên/tài khoản; ~140 GFLOPS fp32 với 2 luồng | HANDOFF_RESEARCH §1, quy_tac 05 |
| Tài khoản | 10 tài khoản có tên trong HANDOFF_WORK §3 (B: 6, C: 4) → tối đa 50 phiên CPU song song | HANDOFF_WORK §3 |
| Container | 4 vCPU, 15 GB, có thể restart; chỉ cho code/test/kiểm ≤ 2 ô (D36) | CLAUDE.md |
| Dataset public | `nhatlong1103/yandex-t2i-1m-subset-gt` (1M×200, OOD), `dbpedia-openai1536-split-gt` (890K×1536, ID), `cq-ptq-tokens`; MSMARCO e5-small 1M×384 **chưa tạo** | HANDOFF_WORK §5 |
| Model LLM chạy CPU | Qwen3-0.6B, Qwen3-1.7B, Llama-3.2-1B (PPL FP khớp công bố) | report.md |

### 2.4 Lỗ hổng quy trình (theo chính chuẩn của repo)

`state/hypotheses/`, `state/experiments/`, `state/papers/` rỗng; chưa có `claim_sheet.md`, `negative_results.md`; 1 seed calibration cho C; mọi E1 là dev (chưa có tập xác nhận giữ lại); SAQ và LeanVec-OOD là bản tự cài; chưa có QPS. §43 quy định cách lấp các lỗ hổng này.

## 3. Current Research Status (10/12/2026)

| Hướng | Trạng thái | Việc đang chạy lúc bàn giao | Đánh giá của tài liệu này |
|---|---|---|---|
| B | E1 qua cổng; E2 DBpedia (H3) và MSMARCO (H2 lần 2) đang chạy | 4 kernel `qvs-e2-dbp-b*`, 5 kernel encode MSMARCO | Giữ hạ tầng; **tái định vị** đóng góp (§8, §21) |
| C | Giả thuyết gốc bác bỏ; pivot c_Q | ~17 kernel E2/E4 + 7 job hàng đợi | Thu số, viết analysis report, trả tài khoản cho P★ |
| A | Dừng | — | Không làm tiếp |

Tiến độ so với kế hoạch B (~80–95 CPU-h): khoảng 20 CPU-h đầu của E2 (HANDOFF_WORK §1).

## 4. Consolidated Research Findings

| # | Phát biểu | Nhãn | Nguồn |
|---|---|---|---|
| F1 | Trên T2I 1M (query OOD), `joint_qaware` đạt recall@10 0.503/0.698/0.821 ở 2/3/4 bit so với `rand` 0.410/0.615/0.767 và `pca_recon` 0.427/0.623/0.762 | [VF] 1 dataset, 2–3 seed, chênh seed ≤ 0.006 | `e1b_t2i.json` |
| F2 | Ở 1 bit, `iso_geomean` tốt nhất (0.257 so với `rand` 0.175); nhưng dùng thêm 1 float32/vector, tức 0.16 bit/chiều với d = 200, **nên chưa phải thắng ở cùng ngân sách** (V1.0 F-B01; §49.1) | [VF] | như trên |
| F3 | Mô hình sai số chéo Σ a_i s_i δ(b_i) khớp MSE đo được: tỉ số 0.97–1.11 (iso_geomean 1 bit: 1.28) | [VF] trên 1 dataset | như trên |
| F4 | Whitening theo E[qqᵀ] (VQ-bench) kém hơn identity ở mọi mức bit trên T2I | [VF] 1 dataset | như trên |
| F5 | **MSE trung bình không dự đoán recall ở bit thấp**: Spearman(−MSE, recall@10) qua 7 phương pháp = 0.18 (1 bit), 0.89 (2), 1.00 (3, 4); `pca_qaware` MSE thấp hơn `rand` 30% nhưng recall thấp hơn 26% ở 1 bit | [VF] (tính lại trong phiên này) | `e1b_t2i.json` |
| F6 | Sai số trên đúng top-10 láng giềng lớn hơn sai số trung bình 1.7–17× | [VF] | như trên |
| F7 | R_crit (5% cột 0 bit) chỉ 0.38–0.48 bit trên 3 LLM → vách 2–3 bit không do waterfilling cắt cột | [PE] (bảng tự sinh; thô không trong nhánh) | `report.md` |
| F8 | Haar rotation giảm méo dạng GPTQ ở 98–100% linear mọi mức bit → không có "đảo chiều rotation" | [PE] | `report.md` |
| F9 | Hao hụt GPTQ-g128 so với Gaussian RD: ~1.1 bit ở 2 bit; MSE-clip gỡ ~0.45 bit, LUT Lloyd ~0.55 bit; tràn biên do feedback ~0.1% | [PE] Qwen3-0.6B | `report.md` E4 |
| F10 | Công thức D_unif dự đoán méo dạng GPTQ theo layer với Spearman 0.96–0.99 | [PE] | `report.md` |
| F11 | Qwen3-0.6B: GPTQ b4 PPL 26.00 > RTN b4 25.69 (1 seed) dù méo dạng layer thấp hơn ~3.4× | [PE] bất thường chưa kiểm | `report.md` E2 |
| F12 | Tiered {0,2,4,8} không thắng 2 bit đều; {0,2,3,4} lợi ≤ 0.06–0.18 bit | [PE] | `report.md` E3 |

## 5. Positive and Negative Results

**Dương tính:** F1, F2, F3 (hướng B); F9 (phân rã gỡ được ~0.55 bit), F10 (dự đoán méo dạng), FP PPL khớp công bố (20.953 / 16.670 / 9.750), GPTQ fp64 khớp tham chiếu 1e-10.

**Âm tính và vì sao (phân tích theo yêu cầu §12 của đề bài):**

| Kết quả âm | Vì sao thất bại | Loại thất bại | Tiết lộ gì |
|---|---|---|---|
| Vách 2–3 bit do R_crit [RF] | Phổ SIC sau GPTQ phẳng hơn giả định; s_min không đủ nhỏ | Bản chất giả thuyết | Vách đến từ **lưới vô hướng fixed-rate và chọn scale** (F9), không từ cấp phát |
| Đảo chiều rotation [RF] | Rotation giảm cả AM/GM lẫn lỗi clip; tầng 0 hiếm khi có ích | Bản chất | "Great Inversion" (2608.25188) không đúng ở chế độ GPTQ per-group INT |
| Tiered {0,2,4,8} [RF] | Khoảng cách tầng lớn → hao hụt rời rạc hoá; AM/GM nhỏ | Bản chất | Lợi ích cấp phát bị chặn bởi ½log₂AM/GM ≈ 0.03–0.19 bit |
| Feedback-aware scale [RF] | Tràn biên chỉ 0.1% phần tử | Giả định sai về độ lớn | Error feedback không phải nguồn hao hụt chính |
| Whitening VQ-bench < identity [VF] | tr(GΣ_x)tr(G⁻¹Σ_q) tăng khi G = Σ_q (cho d·Σμ_i) | Đúng như lý thuyết | Một phản ví dụ rõ cho thực hành "whitening theo query" |
| `pca_qaware` < `rand` ở 1 bit dù MSE thấp hơn [VF] | **Đây là dấu hiệu then chốt:** cấp 0 bit cho 47 chiều và giữ PCA dữ liệu làm sai số dồn vào các vector cực trị theo hướng query | Mục tiêu tối ưu sai | Dẫn tới P★ (§12) |
| GPTQ b4 > RTN b4 PPL [PE] | Chưa rõ: overfit calib C4 / lệch miền / lan truyền | Chưa phân loại | Cùng họ "proxy ≠ mục tiêu" với F5 |
| LeanVec-OOD tự cài quá yếu | Cài đặt giảm chiều không rerank | Implementation | Phải dùng bản chính thức (Intel SVS) |

## 6. Mathematical Insights đã hình thành

1. **Mô hình sai số chéo** (B): E_q Var[⟨q,x⟩ − ⟨q,x̂⟩] ≈ Σ_i a_i s_i δ(b_i), a_i = (A⁻ᵀΣ_qA⁻¹)_ii, s_i = (AΣ_xAᵀ)_ii. [VF trên T2I: F3]
2. **Tối ưu ở rate cao** (đã kiểm số trong phiên này, `sim:sim4_theory.py`): theo bất đẳng thức Hadamard, Π_i a_i s_i ≥ det Σ_x · det Σ_q, đẳng thức khi và chỉ khi A chéo hoá đồng thời → mọi cơ sở chéo hoá đồng thời đều tối ưu ở rate cao, cộng khoảng ½log₂(AM/GM) bit nhờ waterfilling. [TP, kiểm số: tỉ số = 1.000000 cho cơ sở chung, ≥ 8.5·10¹⁰ cho A ngẫu nhiên]. Đây là kết quả kinh điển của mã hoá biến đổi dưới méo dạng có trọng số; **không phải đóng góp mới**.
3. **Preconditioner đẳng hướng** (B): min_{G≻0} tr(GΣ_x)·tr(G⁻¹Σ_q) = (Σ_i √μ_i)² = ‖Σ_x^{1/2}Σ_q^{1/2}‖_*², đạt tại G = Σ_x⁻¹ # Σ_q. [TP, kiểm số khớp tới 10⁻⁶; nhưng **đã có**: công thức Alberti; Matrix 2611.40712; WUSH].
4. **Mô hình c_Q** (C): D_unif ≈ c_Q(R)·Σ s_k·2^{−2R}; c_Q tăng mạnh ở 2 bit (~1.1 bit hao hụt). [PE]
5. **Mới trong phiên này — định luật biên** (§12, §18): với điểm số s_j và sai số e_j, khi bỏ thành phần đơn điệu toàn cục, recall@k chỉ phụ thuộc bậc nhất vào σ∂ = (Var[e | s ≈ τ_k])^{1/2}/(1+β). [TP, kiểm bằng mô phỏng]

## 7. Scientific Landscape (cuối 2026, chỉ phần liên quan CPU)

**Truy hồi vector lượng tử hoá.** Dòng "xoay ngẫu nhiên + lượng tử vô hướng có bảo đảm": RaBitQ (2405.12497), Extended RaBitQ (2409.09913), TurboQuant (2504.19874; ICLR 2026), DASHQuant (2605.13810; Hadamard + dither, không chệch). Dòng "thích nghi dữ liệu": SAQ (2509.12086; PCA + DP cấp phát bit, **giả định query ~ data**), ASH (2606.07870; phép chiếu học), EZPQ (2611.31579; SVD tối ưu cho PQ, MSE), RSLM (2608.30384; Lloyd-Max xoay, hiệu chỉnh chuẩn, EVT chọn scale). Dòng "biết query": ScaNN anisotropic (ICML 2020; query đẳng hướng), QAQ (AAAI 2023; phân phối query thật), LeanVec/LeanVec-OOD (2312.16335), GleanVec/LeanVec-Sphering (2410.22347), VQ-bench whitening (2608.11240), IP-aware quantization (2606.00289; trọng số chéo), Matrix (2611.40712; G = C_x⁻¹#C_q cho đồ thị OOD). Dòng "quyết định, không phải MSE": Rotation paradox (2609.09854; rotation tăng tương quan hạng nhưng tăng flip 51%), Synthetic Twins (2609.00364), STLQ (2610.23931), Block-Sphere VQ (2605.19972), Coordinate heterogeneity (2605.17524), Per-query recall (2611.07579; bảo đảm recall theo query). Lý thuyết: Query-dependent reading (2610.24890; minimax).

**LLM PTQ (phần CPU-khả thi ≤ 1.7B).** WaterSIC (2603.04956; cách giới hạn 0.255 bit), HRQMM I/II (2601.17187, 2605.13768), Ordentlich–Polyanskiy (2410.13780), GPTQ = Babai (2507.18553), random rotation giúp GPTQ bao nhiêu (2611.01669; trung vị 0.04 bit), Scale sensitivity (2609.37416), Great Inversion (2608.25188), Revisiting error feedback (2610.18139), Why PTQ works (2609.11716). Dòng quyết định/flip: Accuracy is not all you need (2407.09141), VSRAQ (2606.05688), DAR (OpenReview, workshop NeurIPS 2026), "First-order theory of decision flips" (workshop NeurIPS 2026), Vulnerability Window (2611.27155; flip ~ Φ(−|m|/σ); GPTQ ít lỗi layer hơn RTN 3–5× nhưng nhiều churn hơn), DPQ (2608.21019), FidelityQ (2610.14934).

**KV cache (cùng cấu trúc toán với MIPS: key = database, query = probe).** OSCAR (2605.17757), WUSH-KV (2609.38121), OptR (2608.02691), Block-GTQ (2606.24033; TurboQuant-MSE K3V2 = 0 điểm AIME), BreadthKV (2610.05685), ZipCache (2405.14256), MiKV (2402.18096), IntactKV, KVSink.

**Lý thuyết cổ điển liên quan.** Lượng tử hoá cho phát hiện (Gupta & Hero, IEEE TIT 2003 [chưa xác minh trực tiếp]; Poor 1988 [chưa xác minh]; Villard & Bianchi 1004.5529), dither trừ (Schuchman 1964; Gray & Stockham 1993 [cổ điển, chưa tra lại]), mã hoá biến đổi (Huang–Schultheiss 1963), lý thuyết giá trị cực trị.

## 8. Prior Art and Novelty Analysis

Kiểm tra trong phiên này: 3 lượt tìm kiếm độc lập qua arXiv API và trang hội nghị (37 arXiv ID của repo đều tồn tại; nhiều bài mới được phát hiện). Bảng dưới cho từng ý tưởng của repo và của tài liệu này. "Không tìm thấy" ≠ chứng minh novelty.

| Ý tưởng | Bài gần nhất | Mức trùng | Kết luận |
|---|---|---|---|
| Preconditioner G = Σ_x⁻¹#Σ_q, cực tiểu tr·tr | Matrix 2611.40712 (Lemma 4.2, tường minh, cho đồ thị); WUSH 2512.00956 / WUSH-KV 2609.38121 (ngầm, cho lượng tử hoá); công thức Alberti | **Mạnh** | Không claim; trích dẫn. Diễn giải fidelity/Bures chưa thấy trong quantization nhưng là quan sát nhỏ |
| Cơ sở chung + waterfilling | LeanVec-Sphering (cơ sở), HRQMM-II/WaterSIC (waterfilling dưới Σ_X), mã hoá biến đổi cổ điển | Mạnh về toán | Không claim định lý; chỉ claim áp dụng cho rotation quantizer + OOD |
| Cấp phát bit theo Σ_q và Σ_x cho RaBitQ/TurboQuant, query OOD | SAQ (chỉ Σ_x), VQ-bench (chỉ Σ_q, không cấp phát), LeanVec-OOD (giảm chiều), IP-aware (chéo) | Một phần | **Còn mở** (không tìm thấy) — đóng góp thực nghiệm |
| Loss theo điểm (score-aware) | ScaNN 2020, QAQ AAAI 2023 | **Mạnh** | Không claim khái niệm |
| MSE ≠ recall (hiện tượng) | 2609.09854, 2609.00364, 2610.23931, Distill-VQ/JPQ | **Mạnh** | Không claim hiện tượng |
| **Phân rã nhân quả level/shape/coupling** bằng đối chứng hoán vị | Không tìm thấy (2609.09854 dùng biên margin & flip bound) | Một phần | **Mở, cần đọc full text 2609.09854 để phân định** |
| **Định luật σ∂ (sai số tại ngưỡng) dự đoán recall** | Flip ~ Φ(−|m|/σ) trong 2611.27155 (LLM reward), 2609.09854 (flip bound); EVT trong RSLM chỉ để chọn scale | Một phần | **Mở ở dạng định lượng cho top-k và quantizer** |
| **Phân bổ bit theo item theo xác suất được chọn** | **IVF-TQ 2605.17415, App. M**: hot/cold 6/2 bit theo bộ đếm truy cập; thất bại khi không có oracle (78.4% so với 89.4%), thua đều 2 bit ở d = 768. Tương tự ở lĩnh vực khác: recommender mixed-precision embedding (2010.11305, MPE 2409.20305), Ntoulas & Cho SIGIR 2007, ZipCache/MiKV | **Mạnh về ý tưởng** | Ý tưởng **không mới**. Mới: propensity *giải tích* từ (q̄, Σ_q), không cần log; công thức phân bổ; giải thích và khắc phục thất bại của IVF-TQ |
| Dither/không chệch giúp recall | DASHQuant (không chệch, MSE), RaBitQ, TurboQuant-prod/QJL | Một phần | **Đã bác bỏ ở L1** (`sim1b`): dither không giúp ở B ≥ 2. Không claim |
| **Co ngót do clip là cơ chế gây tổn thất recall; clip theo recall** | TurboQuant ghi nhận MSE-quantizer làm chệch tích vô hướng (hệ số 2/π); RSLM dùng EVT để chọn scale (theo MSE) | Một phần | **NOT FOUND** ở dạng cơ chế + quy tắc thiết kế. Cần bằng chứng trên dữ liệu thật (X2.1) |
| GPTQ/Babai cho database dưới Σ_q | GPTQ=Babai, WaterSIC (bài toán đối ngẫu) | Chuyển giao | Mới về áp dụng, gia tăng về phương pháp |
| Phân rã 2 bit: clip / feedback / Lloyd (C) | 2507.18553, 2609.37416, Qift 2606.02823, FidelityQ, GSQ | Thành phần | Phân rã ba phần **chưa thấy** |
| Lý thuyết GPTQ < RTN | 2410.14570, 2611.27155, 2611.00486 (thực nghiệm) | Một phần | **Lý thuyết còn mở** |
| Tên/khái niệm "boundary-aware quantization" | arXiv:2607.01478 (Kiselev): hình học biên quyết định dưới lượng tử hoá, chỉ cho classifier nhỏ | Trùng **tên**, khác bài toán | Phải trích dẫn và phân biệt; cân nhắc đổi tên phương pháp nếu dễ nhầm |
| Khung "phép chọn" thống nhất (retrieval/attention/LM head/MoE) | VSRAQ, DREAM-MoE, DAR, Decision flips theory, 2608.11212 | Một phần mỗi mảng | Khung thống nhất chưa thấy; rủi ro bị xem là "ghép" |

**Hệ quả chiến lược:** đóng góp lý thuyết dự kiến của B (định lý thống nhất + trung bình hình học) **không còn đủ làm trụ chính**. Trụ mới phải là một *insight nhân quả có dự đoán định lượng* (§12) cộng *một phương pháp suy ra từ nó* (§17) — đúng chuẩn "Insight → Method → Evidence" trong `docs/00_overview.md` §1.
