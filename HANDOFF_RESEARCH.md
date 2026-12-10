# HANDOFF NGHIÊN CỨU — Quantization CPU-only cho NeurIPS (cập nhật 10/12/2026, ~10:30 UTC)

> Tài liệu này gom **toàn bộ giả thuyết, suy luận, hướng phát triển, findings và thí nghiệm (cả positive lẫn negative)** của đợt làm việc ngày 10/12/2026 cho ba hướng A, B, C. Đọc cùng [`HANDOFF_WORK.md`](HANDOFF_WORK.md) (job đang chạy, tài khoản, dataset, bước tiếp theo).
> Code và kết quả thô của đợt này nằm trong [`experiments/`](experiments/).
> Tài liệu cũ hơn của repo (handoff V9.0, `docs/`, `state/`) vẫn là bối cảnh nền; tài liệu này **thay thế** phần "chưa chọn hướng" trong `README.md` và `state/STATUS.md`.

---

## 0. Tóm tắt một trang

| Hướng | Nội dung | Trạng thái 10/12 | Kết luận hiện tại |
|---|---|---|---|
| **B (chính)** | Phép biến đổi + cấp phát bit **theo cả phân phối query (Σ_q) và dữ liệu (Σ_x)** cho vector quantizer dựa trên phép xoay (RaBitQ / TurboQuant / E-RaBitQ) trong ANN | **Đang chạy E2** (DBpedia OpenAI-1536 cùng phân phối; MSMARCO lệch phân phối đang encode) | **Positive.** Cổng E1 trên Text-to-Image 1M đã qua: +5 đến +9 điểm recall@10 so với xoay ngẫu nhiên ở 2–4 bit, công thức sai số khớp 0.97–1.10 |
| **C (phụ, đã pivot)** | Ban đầu: Tiered Waterfilling / R_crit giải thích vách 2–3 bit. Sau pivot: **c_Q — hao hụt vận hành của lưới lượng tử fixed-rate** trong GPTQ | **Đang chạy E4/E2** trên 4 tài khoản Kaggle | Giả thuyết gốc **negative** (R_crit < 1 bit, Tiered lợi ≤ 0.06–0.18 bit, không có đảo chiều rotation). Góc c_Q đang thu số |
| **A (đã dừng)** | GPTQ = Babai mở rộng sang PTQ nhiều layer (QEP) | **Dừng** theo quyết định của Long (08:45 UTC) | **Negative về novelty**: mọi ý chính đã có bài 2026. Không chạy thí nghiệm nào |

Ba báo cáo gốc (Claude Docs, có thể đọc bằng Docs connector):
- Chọn đề tài: https://claude.ai/artifact/CqvavwyP74RB7faVkeqfDu
- Kế hoạch thí nghiệm hướng B: https://claude.ai/artifact/DWDC9DfTaqiN3s1Km4vkhN
- Kiểm tra novelty A/B/C: https://claude.ai/artifact/Cgo8txBpTy186AsoXmi1d8

---

## 1. Bối cảnh và ràng buộc

- **Mục tiêu:** tìm và thực hiện một đề tài Quantization AI đang "trending", đủ cho NeurIPS 2027 (hạn thường giữa tháng 5/2027, cần kiểm tra lại), **chỉ dùng CPU** (không GPU).
- **Tài nguyên:** cloud container 4 vCPU / 15 GB và nhiều tài khoản Kaggle (CPU session 4 vCPU = 2 core + HT, 32 GB RAM, ~140 GFLOPS fp32 với 2 thread, chậm hơn cloud ~3 lần; tối đa 5 batch CPU session đồng thời mỗi tài khoản).
- **Nguyên tắc của Long:** code tối ưu và chính xác (có unit test, đối chiếu số công bố); kết quả/dataset tái sử dụng được thì đưa lên **Kaggle dataset public** trên tài khoản `nhatlong1103` (dự phòng `yuan1103`); **không bao giờ lưu token** vào repo, file hay memory; hỏi trước khi sửa code repo hoặc mở PR (ngoại lệ: nhánh handoff này Long yêu cầu trực tiếp).

### 1.1 Quá trình chọn đề tài (báo cáo chọn đề tài)

Năm ứng viên được so sánh:

| # | Đề tài | Độ nóng | Khoảng trống | CPU-h | Hợp NeurIPS |
|---|---|---|---|---|---|
| 1 | Biến đổi thích nghi theo dữ liệu cho VQ dựa trên phép xoay (RaBitQ, TurboQuant, DASHQuant) trong ANN | Cao | Rõ | 50–200 | Tốt |
| 2 | Mở rộng GPTQ = Babai (lattice) sang PTQ nhiều layer | Cao | Rõ, khó | 100–300 | Tốt nếu có định lý mạnh |
| 3 | Lượng tử đồng thời embedder + vector index cho retrieval | Rất cao | Hẹp dần | 50–150 | Trung bình |
| 4 | Phân bổ bit bit-lẻ với Hadamard thật (Q-Palette + DASHQuant) | Trung bình | Hẹp | < 50 | Trung bình |
| 5 | Benchmark llama.cpp trên CPU edge | Trung bình | Nhỏ | 50–100 | Yếu |

Lý do chọn #1: CPU là môi trường triển khai thật của vector search; chủ đề đang nóng (TurboQuant ICLR 2026, DASHQuant NeurIPS 2026, tranh cãi tái lập RaBitQ/TurboQuant); có chỗ cho cả định lý lẫn thí nghiệm. #2 là dự phòng.

Ký hiệu A/B/C trong project (khác số thứ tự ở trên):
- **A** = đề tài #2 (GPTQ = Babai nhiều layer).
- **B** = đề tài #1 (vector search) — **hướng chính Long chọn ngày 10/12**.
- **C** = PTQ theo từng layer, kiểm chứng lý thuyết **Tiered Waterfilling** đã có trong repo (`docs/03_deep_dives/A_tiered_waterfilling.md`).

Long cho chạy song song cả ba hướng trên các tài khoản Kaggle của teammates (họ đã đồng ý).

---

## 2. Hướng B (CHÍNH): phép biến đổi query-aware cho vector quantizer dựa trên phép xoay

### 2.1 Câu hỏi nghiên cứu

RaBitQ, E-RaBitQ, TurboQuant, DASHQuant đều dùng **phép xoay ngẫu nhiên không phụ thuộc dữ liệu** trước khi lượng tử hoá, để có bộ ước lượng tích vô hướng không chệch và có cận sai số. Embedding thật (OpenAI, E5, CLIP…) rất bất đẳng hướng, và trong nhiều ứng dụng **query lệch phân phối so với dữ liệu** (text→image, query ngắn → passage dài). Câu hỏi: nên biến đổi và cấp phát bit thế nào khi biết cả Σ_x (dữ liệu) và Σ_q (query), mà vẫn giữ được phần ngẫu nhiên đảm bảo tính không chệch / cận?

### 2.2 Suy luận lý thuyết (đã kiểm bằng số, chưa chứng minh chặt trong bài)

1. **Mô hình sai số.** Với phép biến đổi T (trực giao), b_i bit cho toạ độ i, a_i = (TΣ_qTᵀ)_ii, s_i = (TΣ_xTᵀ)_ii:

   E_q Var[⟨q,x⟩ − ⟨q,x⟩^] ≈ c · Σ_i a_i · s_i · 2^(−2 b_i)

   → khi cố định T, cấp phát bit tối ưu là **reverse waterfilling trên tích μ_i = a_i·s_i** (cùng lý thuyết waterfilling repo đã dùng cho Tiered Waterfilling).
2. **Suy biến về SAQ.** Khi Σ_q ∝ Σ_x, lời giải là PCA dữ liệu + cấp phát theo s_i, tức đúng SAQ. Đây là kiểm tra tính đúng tự nhiên (giả thuyết H3).
3. **Cơ sở chung.** Cơ sở làm cho cả hai ma trận chéo hoá đồng thời: W = Uᵀ Σ_q^{1/2}, U = vector riêng của Σ_q^{1/2} Σ_x Σ_q^{1/2} (chính là cơ sở của LeanVec-Sphering); khi đó μ_i = eig(Σ_q^{1/2} Σ_x Σ_q^{1/2}).
4. **Preconditioner tối ưu cho quantizer sai số đẳng hướng (iso_*)** — do thread novelty đề xuất, thread B kiểm lại: với quantizer có sai số gần đẳng hướng sau random rotation, sai số kỳ vọng ∝ tr(GΣ_x)·tr(G⁻¹Σ_q), G = TᵀT. Phép xoay trực giao (kiểu OSCAR) không đổi được đại lượng này. Cực tiểu:

   min_{G≻0} tr(GΣ_x)·tr(G⁻¹Σ_q) = (Σ_i √μ_i)², đạt tại **G = Σ_x⁻¹ # Σ_q (trung bình hình học)**, tức "nửa whitening" c_i² = √(a_i/s_i) trong cơ sở chung.

   So sánh: whitening của VQ-bench cho d·Σμ_i; identity cho trΣ_x·trΣ_q; theo Cauchy–Schwarz cả hai ≥ (Σ√μ_i)². Kiểm số ở d=32: geometric 6071, whitening 15916, identity 17539; nhiễu quanh nghiệm không cho giá trị thấp hơn.
5. **Giữ xoay ngẫu nhiên trong khối** có μ_i gần nhau để giữ tính tập trung (concentration) mà cận sai số RaBitQ cần → né phản biện "codebook học được làm mất cận" (giả thuyết H4).

### 2.3 Giả thuyết preregister (từ kế hoạch B)

| Mã | Giả thuyết | Dự đoán | Bác bỏ khi | Trạng thái |
|---|---|---|---|---|
| H1 | Công thức c·Σ a_i s_i 2^(−2b_i) dự đoán đúng sai số | R² ≥ 0.9 qua mọi dataset, 1–4 bit | R² < 0.7 | **Ủng hộ trên T2I**: tỉ số đo/dự đoán 0.97–1.10 (trừ iso_geomean 1 bit: 1.28). Chưa có dataset thứ 2 |
| H2 | Query lệch phân phối: phương pháp query-aware thắng SAQ và E-RaBitQ | recall@10 ≥ +3 điểm ở 1–2 bit, ≥ +1 điểm ở 3–4 bit | Chênh < 1 điểm mọi mức bit | **Ủng hộ trên T2I** (+7.6/+7.5/+5.9 điểm so với SAQ-like ở 2/3/4 bit; +8.2 so với rand ở 1 bit với iso_geomean). Chờ MSMARCO |
| H3 | Query cùng phân phối: suy biến về SAQ | chênh ±0.5 điểm | thua SAQ > 1 điểm | **Chưa có số** — đang chạy E2 DBpedia OpenAI-1536 |
| H4 | Giữ xoay ngẫu nhiên trong khối thì cận vẫn đúng; bỏ đi (kiểu ASH) thì không | tỉ lệ vượt cận ≤ δ; biến đổi học hoàn toàn > 2δ | cả hai giữ hoặc cả hai vượt | **Chưa chạy** (E3 trong kế hoạch) |
| H5 | Chỉ cần ít query mẫu để ước lượng Σ_q | 10k query đạt ≥ 90% mức lợi của 100k; ≥ 70% khi query test lệch query huấn luyện | cần ≥ 100k, hoặc mất hết lợi | **Chưa chạy** (E4 trong kế hoạch) |

H2 là giả thuyết quyết định: nếu sai, bài chỉ còn phần phân tích (H1, H4), không đủ cho NeurIPS.

### 2.4 Các phương pháp đã cài (code `experiments/vector_search/qvs/`)

Tất cả dùng **cùng một quantizer/estimator** (`core.Encoder`: lượng tử vô hướng có clip Gaussian tối ưu theo bảng, ước lượng tích vô hướng có hiệu chỉnh offset mean), chỉ khác phép biến đổi và cấp phát bit:

| Tên | Ý nghĩa | Tương ứng |
|---|---|---|
| `rand` | Xoay ngẫu nhiên toàn cục, bit đều | ≈ RaBitQ / TurboQuant |
| `pca_recon` | PCA dữ liệu + xoay ngẫu nhiên trong khối + waterfilling theo phương sai dữ liệu | ≈ SAQ (bản **tự cài**, chưa phải code gốc) |
| `pca_qaware` | PCA dữ liệu nhưng cấp phát bit theo a_i·s_i | ablation |
| `iso_identity` | Không biến đổi, sai số đẳng hướng (lưu thêm 1 float32 norm/vector) | baseline |
| `iso_whiten` | Whitening theo E[qqᵀ] của VQ-bench | VQ-bench 2608.11240 App. A.3 |
| `iso_geomean` | Preconditioner trung bình hình học G = Σ_x⁻¹ # Σ_q | **đề xuất lý thuyết (1 bit)** |
| `joint_qaware` | Cơ sở chung (LeanVec-Sphering) + waterfilling bit trên μ_i + xoay ngẫu nhiên trong khối | **đề xuất chính (2–4 bit)** |
| LeanVec-OOD (tự cài) | Frank-Wolfe trên Fantope, giảm chiều không rerank | quá yếu, **chưa dùng để kết luận** |

### 2.5 E1 / E1b — Yandex Text-to-Image 1M (query lệch phân phối) — **POSITIVE**

Thiết lập: 1M vector base, 200 chiều; 10K query test; Σ_q ước lượng từ 100K learn query tách riêng. Recall@10 so với top-10 chính xác theo tích vô hướng, quét phẳng (không IVF). Trung bình 2–3 seed, chênh giữa seed ≤ 0.006. Kết quả: `experiments/vector_search/results/e1_t2i.json`, `e1b_t2i.json`, `E1_ket_qua_T2I.md`.

**Recall@10:**

| Bit/chiều | rand (≈RaBitQ) | pca_recon (≈SAQ) | pca_qaware | iso_identity | iso_whiten (VQ-bench) | iso_geomean | joint_qaware |
|---|---|---|---|---|---|---|---|
| 1 | 0.175 | 0.171 | 0.130 | 0.190 | 0.143 | **0.257** | 0.202 |
| 2 | 0.410 | 0.427 | 0.409 | 0.418 | 0.385 | 0.488 | **0.503** |
| 3 | 0.615 | 0.623 | 0.633 | 0.618 | 0.598 | 0.673 | **0.698** |
| 4 | 0.767 | 0.762 | 0.779 | 0.768 | 0.756 | 0.800 | **0.821** |

**Recall@10 sau rerank top-100 (E1b):**

| Bit | rand | pca_recon | iso_whiten | iso_geomean | joint_qaware |
|---|---|---|---|---|---|
| 1 | 0.520 | 0.520 | 0.475 | **0.690** | 0.601 |
| 2 | 0.869 | 0.884 | 0.860 | 0.941 | **0.949** |
| 3 | 0.980 | 0.977 | 0.982 | 0.995 | **0.997** |

Findings:
- **Positive:** joint_qaware tốt nhất ở 2–4 bit (+5 đến +9 điểm so với rand, +6 đến +8 so với SAQ-like). iso_geomean tốt nhất ở 1 bit (0.257 vs 0.175). → H2 ủng hộ trên dataset đầu.
- **Positive (lý thuyết khớp):** tỉ số MSE đo / dự đoán 0.97–1.10 cho mọi phương pháp (trừ iso_geomean 1 bit 1.28). → H1 ủng hộ.
- **Negative có ích:** whitening đầy đủ của VQ-bench **kém hơn cả không làm gì** (iso_whiten < iso_identity ở mọi mức bit), đúng như lý thuyết dự đoán. Đây là luận điểm khác biệt mạnh so với VQ-bench.
- **Negative:** pca_qaware (chỉ đổi cấp phát, giữ PCA dữ liệu) **không** đủ; ở 1 bit còn tệ hơn rand (0.130). → phải đổi cả cơ sở, không chỉ đổi bit.
- **Quan sát mở:** sai số trên đúng top-10 láng giềng lớn hơn sai số trung bình 2–17 lần (mse_top/mse: 1 bit ~10–17×, 4 bit ~1.7–2.9×), do clip. joint_qaware có tỉ lệ này cao nhất → gợi ý cải tiến: tối ưu sai số trên vùng tích vô hướng lớn (đuôi), không chỉ trung bình.
- **Hạn chế:** mới 1 dataset; SAQ là bản tự cài; chưa đo QPS; iso_* tốn thêm 1 float32/vector (joint_qaware và pca_* thì không) — phải ghi rõ khi so bit-budget.

### 2.6 E2 — đang chạy (xem `HANDOFF_WORK.md`)

- **DBpedia OpenAI-1536** (cùng phân phối, kiểm H3): 890K base, 100K learn query, 10K test query, GT. 4 kernel Kaggle `qvs-e2-dbp-b1..b4` (mỗi kernel 1 mức bit, 7 phương pháp × 2 seed). Dự kiến xong ~11:00 UTC 10/12.
- **MSMARCO passage** encode bằng `intfloat/e5-small-v2` (384 chiều; prefix "query: "/"passage: ", mean pooling, L2 norm): 510K query xong; 1M passage đang encode trên 5 tài khoản (dự kiến ~11:00 UTC). Sau đó ghép, chia query test 10K / learn 100K (seed 2026), tính GT top-100 IP, upload public, chạy E2 (kiểm H2 trên dataset lệch thứ hai).

### 2.7 Định vị novelty và công trình gần nhất (đã đọc full text)

| Bài | Đã làm | Chưa làm / khác biệt của ta |
|---|---|---|
| **SAQ** 2509.12086 (SIGMOD 2026) | PCA dữ liệu, xoay ngẫu nhiên theo đoạn, DP cấp phát bit | **Giả định query ~ data** (chú thích 3) → khoảng trống OOD là thật |
| **ASH** 2606.07870 (CIKM 2026) | Phép chiếu trực chuẩn học từ dữ liệu + lượng tử vô hướng | In-distribution; không nêu không chệch / cận. Ý "thay xoay ngẫu nhiên bằng xoay học" **đã bị chiếm** |
| **LeanVec-OOD** 2312.16335 (ICLR 2025) | Dùng cả Σ_q và Σ_x để giảm chiều cho query OOD | Giảm chiều + LVQ; không cấp phát bit tối ưu, không cận cho estimator dựa trên xoay → baseline bắt buộc |
| **LeanVec-Sphering** 2410.22347 | W = Σ_q^{1/2} rồi PCA của Wx = cơ sở chung | Không random rotation, không cận → ta dùng lại cơ sở, đóng góp là bit allocation + cận + preconditioner |
| **VQ-bench** 2608.11240 (Pinecone, 8/2026) App. A.3 | Whitening theo E[qqᵀ] ghép trước mọi rounder, tự nhận "new" | Không chứng minh tối ưu, không cấp phát bit; **ta chứng minh và đo được whitening kém hơn identity** |
| **EZPQ** 2611.31579 (11/2026) | SVD là preconditioning tối ưu cho PQ + waterfilling, thắng E-RaBitQ/TurboQuant về MSE | Chỉ in-distribution, chỉ MSE tái tạo |
| **IP-aware quantization** 2606.00289 (NeurIPS 2026) | Mục tiêu Σ λ_i Var(ŵ_i), λ_i = E[x_i²] phía query | Không xoay, không cấp phát bit giữa chiều |
| **OSCAR** 2605.17757 (KV cache) | Xoay theo eigenbasis QᵀQ + Hadamard | Chỉ trực giao → không đổi được tr(GΣ_x)tr(G⁻¹Σ_q) |
| Khác cần trích | RaBitQ 2405.12497, E-RaBitQ 2409.09913, TurboQuant 2504.19874, DASHQuant 2605.13810, Coordinate heterogeneity 2605.17524, OptR 2608.02691, MRQ 2411.06158, Rotation paradox 2609.09854, Per-query recall 2611.07579, **Query-dependent reading 2610.24890 (Amazon, cần đọc để trích phần lý thuyết)**, RSLM 2608.30384 | |

**Góc đóng góp hiện tại (sau khi novelty hẹp lại):**
1. Định lý thống nhất: RaBitQ, SAQ, VQ-bench whitening, LeanVec-Sphering là các trường hợp riêng của bài toán min tr(GΣ_x)tr(G⁻¹Σ_q) + waterfilling trên μ_i; nghiệm tối ưu là trung bình hình học (iso) / cơ sở chung + waterfilling (theo khối).
2. Cấp phát bit tối ưu cho estimator dựa trên xoay khi query OOD, có cận sai số (giữ xoay ngẫu nhiên trong khối).
3. Thực nghiệm: thắng rõ ở OOD, suy biến về SAQ ở in-distribution (cần E2 xác nhận).

Long đã chấp nhận góc query-aware này (10/12). Một decision card trước đó ("tiếp tục khi LeanVec-OOD đã dùng Σ_q?") đã được **rút lại** sau khi E1 qua cổng.

### 2.8 Rủi ro hướng B

| Rủi ro | Dấu hiệu | Xử lý |
|---|---|---|
| Bài khác đã làm cấp phát bit query-aware cho RaBitQ | Tìm thấy bài 2026 mới | Đổi trọng tâm sang định lý + cận (H1, H4) |
| Lợi ích nhỏ ở dataset lệch thứ hai | E2 MSMARCO chênh < 1 điểm | Xem lại; có thể do e5 query/passage gần nhau hơn T2I |
| Thua SAQ gốc | So code SAQ gốc | Cài lại chặt, báo cả hai |
| Chi phí nhân T lúc query làm giảm QPS | QPS < SAQ ở cùng recall | T có cấu trúc (khối, Givens, Hadamard × đường chéo) |
| Reviewer thấy giống bài database | Thiếu lý thuyết | Định lý làm đóng góp chính; thêm KV cache nếu còn giờ |
| Tranh cãi tái lập RaBitQ/TurboQuant | Số khác paper | Công bố cấu hình, script, báo cả hai cách đo |

---

## 3. Hướng C (PHỤ): từ Tiered Waterfilling sang hao hụt lưới lượng tử c_Q

### 3.1 Giả thuyết gốc (Tiered Waterfilling, `docs/03_deep_dives/A_tiered_waterfilling.md`)

- Với GPTQ, mỗi cột k có "phổ SIC" s_k = d_k·σ_k², d_k = 1/U_kk² (U = chol(H_d⁻¹)), σ_k² = mean_i W_ik². Cấp phát bit tối ưu theo waterfilling trên s_k, có thể cấp **0 bit (tầng 0)** cho cột yếu.
- **R_crit** = mức bit mà dưới đó một phần cột bị cấp 0 bit → dự đoán vị trí "vách" PPL ở 2–3 bit.
- Tầng phần cứng {0,2,4,8} / {0,2,3,4} + hoán vị channel miễn phí → lợi thực tế.
- Hệ quả 3: **đảo chiều rotation** — dưới R_crit rotation có hại, trên thì có lợi.
- **Cổng dừng định trước:** nếu R_crit < 1 bit thì lý thuyết vách không đứng.

### 3.2 E1 — phổ từng layer (3 model, non-sequential) — **NEGATIVE cho giả thuyết gốc**

Model: Qwen3-0.6B (196 linear), Qwen3-1.7B (196), Llama-3.2-1B (112, qua mirror `unsloth/Llama-3.2-1B`). Calib C4 128×2048, GPTQ g128, có/không Haar rotation.

| Model | R_crit q05 (median, none → haar) | ½log2 AM/GM SIC (none → haar) | GPTQ-g128 loss vs Gaussian lý tưởng b2/b3/b4 (none) | Rotation giúp (% linear) b2/b3/b4 |
|---|---|---|---|---|
| Qwen3-0.6B | 0.48 → 0.32 bit | 0.08 → 0.05 | 1.10 / 0.84 / 0.74 bit | 98 / 100 / 100 |
| Qwen3-1.7B | 0.42 → 0.30 | 0.19 → 0.04 | 1.16 / 0.92 / 0.81 | 99 / 100 / 100 |
| Llama-3.2-1B | 0.38 → 0.27 | 0.13 → 0.03 | 1.11 / 0.85 / 0.74 | 100 / 100 / 100 |

Findings:
- **Negative:** R_crit (5% cột bị 0 bit) chỉ **0.38–0.48 bit**, dưới ngưỡng dừng 1 bit → vách 2–3 bit **không** do waterfilling cắt cột.
- **Negative:** khoảng AM/GM (lợi tối đa của cấp phát bit giữa cột) chỉ 0.03–0.19 bit.
- **Negative:** **không có đảo chiều rotation**: Haar rotation giảm méo dạng ở 98–100% linear ở mọi mức bit, kể cả 2 bit (median Δ −0.07 đến −0.32 bit).
- **Positive (phát hiện chính, dẫn tới pivot):** hao hụt vận hành của lưới INT fixed-rate (GPTQ-g128 so với giới hạn Gaussian rate-distortion) là **~1.1 bit ở 2 bit**, gấp ~15 lần phần cấp phát. Nguyên nhân chính của vách là **lưới lượng tử (c_Q)**, không phải cấp phát.
- **Positive (dự đoán tốt):** công thức D_unif = n·m·AM·2^(−2b)/tr(WHWᵀ) dự đoán méo dạng GPTQ theo layer với Spearman 0.96–0.99 trên cả 3 model.
- R_crit q05 dự đoán méo dạng kém (Spearman 0.41 Qwen3-0.6B, −0.01 Llama).

### 3.3 E3 — Tiered GPTQ thật (Qwen3-0.6B, per-linear) — **NEGATIVE / lợi nhỏ**

Δ = ½log2(D_tiered / D_uniform cùng bit), âm = tiered tốt hơn; so với time-sharing b2/b3.

| Biến thể | R | median Δ | % linear cải thiện | Δ trên tổng méo |
|---|---|---|---|---|
| tầng {0,2,3,4} | 2.5 | −0.07 bit | 87% | −0.18 bit |
| tầng {0,2,3,4} | 2.14 | −0.01 | 60% | −0.14 |
| tầng {0,2,4,8} | 2.5 | +0.01 | 43% | −0.13 |
| tầng {0,2,4,8} / {2,4,8} | 3.15 | **+0.60 (tệ hơn)** | 3–4% | +0.37 |

- Tầng phần cứng {0,2,4,8} **không thắng** 2 bit đều; ở 3.15 bit tệ hơn rõ.
- {0,2,3,4} lợi tối đa ~0.06–0.18 bit. Không đủ cho một bài.
- down_proj và o_proj dùng tầng 0 nhiều nhất (94 và 80 cột ở R=2.5).

### 3.4 E2 — PPL tuần tự WikiText-2 (ctx 2048) — một phần

| Model | Phương pháp | Bit | Rot | PPL |
|---|---|---|---|---|
| Qwen3-0.6B | FP | 16 | – | **20.953** (khớp số công bố) |
| Qwen3-0.6B | GPTQ g128 | 4 | none | 26.00 |
| Qwen3-0.6B | RTN g128 | 4 | none | **25.69 (RTN tốt hơn GPTQ!)** |
| Qwen3-0.6B | GPTQ g128 | 4 | haar | 22.27 |
| Qwen3-0.6B | GPTQ / RTN | 3 | none | 53.76 / 103.09 |
| Qwen3-0.6B | GPTQ | 3 | haar | 35.02 |
| Qwen3-0.6B | GPTQ | 2 | none / haar | 50763 / 31577 (sụp) |
| Qwen3-0.6B | Tiered {0,2,4,8} | 2.13 | none | 96393 (sụp, tệ hơn GPTQ b2) |
| Qwen3-1.7B | FP | – | – | **16.670** |
| Llama-3.2-1B | FP | – | – | **9.750** (WaterSIC báo 9.76) |

- **Bất thường cần kiểm:** GPTQ b4 (26.0) kém RTN b4 (25.7) trên Qwen3-0.6B dù GPTQ thắng RTN ở 100% linear theo méo dạng từng layer. Giả thuyết: calib C4 lệch WikiText (overfit calib) hoặc lan truyền lỗi tuần tự. Đang kiểm bằng (a) cùng cặp trên Llama-3.2-1B và (b) eval PPL trên C4 (`e2c4-*`).
- Rotation giúp rất mạnh ở 3–4 bit (53.8 → 35.0; 26.0 → 22.3).

### 3.5 Pivot sang c_Q (Long chọn 08:46 UTC) và E4 — đang chạy

Câu hỏi mới: tách ~1.1 bit hao hụt ở 2 bit thành các thành phần: (i) clipping min-max, (ii) tràn biên do error feedback của GPTQ, (iii) giới hạn Lloyd-Max của lưới vô hướng; và đo cái nào gỡ được.

E4 Qwen3-0.6B (bảng dưới: 14 layer đầu; bản tổng hợp 28 layer của thread C cho số gần như y hệt: min-max 1.10, MSE-clip 0.62, LUT 0.55, Lloyd 0.46 ở 2 bit; loss = ½log2(D/D_RD), D_RD = Gaussian RD bit đều), median:

| Rot | b | Lloyd floor | GPTQ min-max | GPTQ MSE-clip | feedback-aware MSE | GPTQ LUT (Lloyd levels) | RTN min-max | clamp % |
|---|---|---|---|---|---|---|---|---|
| none | 2 | 0.46 | 1.08 | 0.62 | 0.65 | **0.54** | 1.67 | 0.12 |
| none | 3 | 0.57 | 0.83 | 0.62 | 0.65 | **0.55** | 1.58 | 0.05 |
| none | 4 | 0.64 | 0.73 | 0.65 | 0.68 | **0.52** | 1.55 | 0.05 |
| haar | 2 | 0.46 | 1.05 | 0.58 | 0.60 | **0.48** | 1.89 | 0.11 |
| haar | 3 | 0.57 | 0.76 | 0.56 | 0.58 | **0.49** | 1.68 | 0.05 |

Findings:
- **Positive:** clipping theo MSE gỡ ~0.45 bit; lưới LUT (mức Lloyd) gỡ ~0.55 bit trong 1.08 bit hao hụt ở 2 bit. Haar + LUT về sát Lloyd floor (0.48 vs 0.46).
- **Negative:** tràn biên do error feedback chỉ 0.1% phần tử; "feedback-aware scale" **không giúp** (còn tệ hơn MSE-clip một chút).
- **Lưu ý:** ở 3–4 bit GPTQ-LUT thấp hơn Lloyd floor Gaussian vì phân phối trọng số không Gaussian (floor là tham chiếu, không phải cận dưới).
- **Novelty c_Q:** 2609.37416 đã nghiên cứu chọn scale cho GPTQ 2–3 bit; QTIP, NestQuant làm lưới không đều/trellis (hướng đông). Chưa thấy bài tách hao hụt theo error feedback. Novelty c_Q **chưa chắc**.
- Đánh giá của thread C: phần chọn scale đã bị 2609.37416 chiếm; góc c_Q nhiều khả năng chỉ đủ cho phân tích / negative result.
- Đang chạy: E4 Qwen3-1.7B và Llama-3.2-1B, E2 PPL với GPTQ-MSE, GPTQ-LUT, Tiered, và đối chứng b4 trên Llama/C4.

### 3.6 Novelty hướng C (đã đọc full text)

- **WaterSIC** 2603.04956 (ICML 2026): waterfilling theo cột, khoảng AM/GM, bất biến rotation, zero hoá "dead column" (Σ_ii < 1e-3·median) — nhưng entropy-coded, rate cao.
- **PolyQ** 2607.14618: tầng {2,3,4,8,16} theo input channel, greedy waterfilling, hoán vị + kernel CPU SIMD/LUT — gần trùng §1.4 Tiered Waterfilling (khác: tiêu chí RTN×E[x²], không error feedback, không tầng 0).
- **Great Inversion** 2608.25188: chứng minh nguyên lý đảo chiều rotation (cấp phát linh hoạt ưa KLT, bit đều ưa làm phẳng).
- **KronQ** 2607.07964 (cấp phát giữa sublayer theo vết Hessian), **WaterKron** 2609.14706, **2611.01669** ("fixed-rate formats need a different theory"; rotated GPTQ cách WaterSIC 0.04 bit), **HRQMM-II** 2605.13768, **2604.19884** (giải thích vách theo cơ chế, chỉ đọc abstract).
- Còn mới trước khi chạy: lý thuyết fixed-rate, R_crit dự đoán vách, tầng 0 GPTQ-aware. **Sau E1 thì R_crit dự đoán vách đã bị bác bỏ bằng số**; chỉ còn "lý thuyết fixed-rate / c_Q".

---

## 4. Hướng A (ĐÃ DỪNG): GPTQ = Babai mở rộng sang PTQ nhiều layer

### 4.1 Giả thuyết ban đầu

GPTQ tương đương Babai nearest plane trên lattice định bởi Hessian (2507.18553, ICLR 2026) nhưng chỉ cho một layer. Mở rộng: cận sai số tích luỹ qua nhiều layer (QEP 2504.09629), chọn hệ số lan truyền α theo layer, dùng LLL/BKZ cục bộ để chọn thứ tự lượng tử có bảo đảm, Babai có ràng buộc hộp ở bit thấp.

### 4.2 Kết quả: NEGATIVE về novelty, không chạy thí nghiệm

| Ý của A | Đã có ở |
|---|---|
| α lan truyền theo layer bằng công thức đóng | CoreQ 2602.05902 (v3 11/2026); λ/tổng quát hoá OPTQ 2609.31560 |
| Cận bù lỗi nhiều layer, phản ví dụ cho định lý QEP | 2610.16020 |
| Feedback dùng metric downstream (Jacobian), cực tiểu trace rotation+feedback = n·det(H)^{1/n} | Revisiting Error Feedback 2610.18139 |
| Babai/Klein ràng buộc hộp, refit scale | OJBKQ (IJCAI 2026), JARQ 2609.38599, MPQ 2610.32127, SchurQuant 2608.15567 (+11.9 điểm zero-shot Qwen3-4B 2-bit) |
| Two-sided / Kronecker | GPTQ-2D 2607.27042, WaterKron 2609.14706 |
| Lý thuyết triệt tiêu lỗi xuyên layer (GAP-07 trong repo) | Why Does PTQ Work? 2609.11716 |
| LLL / đổi thứ tự cho GPTQ | 2611.01669: rotated GPTQ chỉ cách WaterSIC ~0.04 bit trên layer thật → gần như không còn gì để thắng |

Thread novelty đọc độc lập và đồng ý. Long chọn "Dừng A, dồn CPU sang B" (08:45 UTC). 4 tài khoản Kaggle của A chuyển sang B.

---

## 5. Bài học phương pháp (dùng lại cho chat mới)

1. **Kiểm novelty bằng full text trước khi đổ CPU** — trong 1 ngày đã phát hiện ASH, LeanVec-OOD, VQ-bench, PolyQ, WaterSIC… chiếm phần ý tưởng. Tốc độ scoop cuối 2026 rất cao.
2. **Cổng dừng định trước có tác dụng:** hướng C dừng giả thuyết gốc sau ~3–4 giờ Kaggle nhờ ngưỡng R_crit < 1 bit đã ghi trước.
3. **Kiểm code bằng số công bố:** FP PPL Qwen3-0.6B 20.953, Qwen3-1.7B 16.67, Llama-3.2-1B 9.75; GPTQ fp64 khớp IST-DASLab tới 1e-10; công thức sai số vector khớp 0.97–1.10.
4. **Ghi cả kết quả âm**: whitening < identity, pca_qaware < rand ở 1 bit, Tiered {0,2,4,8} thua, GPTQ b4 < RTN b4 — đều là dữ liệu cho bài.
5. **So bit-budget công bằng:** iso_* lưu thêm 1 float32/vector.

## 6. Hướng phát triển tiếp (đề xuất, chưa được Long duyệt trừ khi ghi rõ)

**B (ưu tiên):**
1. Gom E2 DBpedia (kiểm H3: suy biến về SAQ).
2. MSMARCO: ghép, GT, upload public, chạy E2 (kiểm H2 trên dataset lệch thứ hai).
3. So với **code SAQ gốc** và **LeanVec-OOD** chặt (bản tự cài hiện quá yếu).
4. E3 (H4, tỉ lệ vượt cận có/không xoay trong khối), E4 (H5, số query mẫu, train/test query lệch), E5 QPS trong IVF bằng C++ SIMD (Faiss hoặc code SAQ), E6 ablation (kích thước khối, λ, khởi tạo T).
5. Thêm dataset OOD (LAION/WebVid CLIP) và ID (GIST1M, DEEP1M) theo kế hoạch; 5 seed + bootstrap CI.
6. Ý cải tiến từ E1: tối ưu sai số vùng đuôi (top-k) thay vì trung bình; kết hợp iso_geomean (1 bit) với joint_qaware (≥2 bit) thành một họ.
7. Viết định lý: thống nhất RaBitQ / SAQ / whitening / Sphering; nghiệm trung bình hình học; cấp phát bit; cận sai số theo khối. Đọc thêm 2610.24890 để trích.

**C (phụ, theo pivot c_Q):**
1. Gom E4 đủ 3 model và E2 PPL cho GPTQ-MSE / GPTQ-LUT / Tiered.
2. Giải quyết bất thường GPTQ b4 < RTN b4.
3. Kiểm novelty c_Q kỹ hơn (QTIP, NestQuant, 2609.37416, lưới không đều 2 bit) trước khi đầu tư thêm. Nếu không có góc rõ → viết báo cáo kết quả âm và trả tài khoản cho B.

**A:** không làm tiếp.
