# PHẦN VI — AI AGENT EXECUTION HANDBOOK

## 41. Instructions for AI Agents

**Đọc trước khi làm bất cứ việc gì:**

1. `CLAUDE.md` của repo (quy tắc, token, Kaggle, git).
2. `HANDOFF_WORK.md` (việc đang chạy, tài khoản).
3. Tài liệu này: §1, §12, §25, §32.

**Quy tắc bất biến** (từ repo, nhắc lại để tránh vi phạm):

- Token Kaggle chỉ ở `$SP/secrets/accounts.tsv`. Không bao giờ in, log, commit hay dán token. Chạy `grep -rn KGAT_` trước mỗi commit.
- Việc nặng (> 2 ô hoặc > 10 phút) đẩy lên Kaggle, không chạy trên container.
- `git add` từng đường dẫn cụ thể. Không đưa tên mô hình AI vào repo.
- Không tự chấp nhận luật cuộc thi thay người dùng.
- Hỏi chủ repo trước khi sửa mã nền (`qvs/core.py`, `cq.py`) theo cách làm đổi hành vi mặc định. Mọi tham số mới phải có mặc định giữ hành vi cũ, và có test chứng minh điều đó.
- LAION/WebVid và benchmark QPS đắt: cần chủ repo duyệt (HANDOFF_WORK §9).

**Cấu trúc thư mục đề xuất** (tạo mới, không đụng thư mục cũ):

```
experiments/selection_aware/
  README.md               # liên kết tới tài liệu này, trạng thái từng X-id
  sa/                     # thư viện: sigma_boundary.py, propensity.py, btq.py, rcclip.py
  tests/                  # test đơn vị: bất biến affine, κ=1 trùng code cũ, greedy alloc
  run_x2core.py           # X2.1+X2.2+X2.3 dùng chung mã hoá
  run_x31.py              # BTQ-item
  kaggle/                 # build + MANIFEST (không token)
  results/                # JSONL nhỏ; file lớn → dataset Kaggle public
  report.md               # bảng tự sinh từ results/
research_plan/
  Quantization_CPU_NeurIPS_Breakthrough_Research_Master_Plan.pdf
  src/                    # markdown nguồn của tài liệu
  sims/                   # mã + kết quả Level 1 của tài liệu này
state/
  hypotheses/H-*.md       # thẻ giả thuyết (templates/hypothesis_card.md)
  experiments/X-*.md      # thẻ thí nghiệm (templates/experiment_card.md)
  claim_sheet.md, negative_results.md
```

**Tiêu chuẩn mã** (`quy_tac_toi_uu/02`):

- Test trước khi đẩy lên Kaggle.
- Seed cố định, ghi trong mọi dòng JSON.
- Ghi `git rev-parse HEAD` vào output.
- Đọc fbin bằng int64 offset: lỗi tràn int32 đã từng xảy ra.
- `OMP_NUM_THREADS = 2` trong kernel.

## 42. Execution Order

> **Hợp nhất:** thứ tự hiện hành bắt đầu bằng G0 của V1.0 (audit, thu job, tái lập, test mã), xem §55. Bảng dưới vẫn dùng được cho các bước sau G0.

| Bước | Việc | Ai/đâu | Đầu ra | Thời gian |
|---|---|---|---|---|
| 0 | Thu kết quả E2 DBpedia/MSMARCO và E2/E4 hướng C (HANDOFF_WORK §7) | Container | `e2_dbp.json`, report C cập nhật | 0.5 ngày |
| 1 | Rà mã X6.3 (rò rỉ query test) và X6.4 (đếm bit) | Container | Ghi chú trong `state/experiments/` | 2 h |
| 2 | Thêm `clip_scale` vào `Encoder` (mặc định 1.0) + test trùng bit | Container, **hỏi chủ repo** | PR nội bộ / commit trên nhánh làm việc | 2 h |
| 3 | Viết `sa/sigma_boundary.py` (Algorithm 2), `sa/propensity.py`, `sa/btq.py` + test | Container | Test pass | 0.5 ngày |
| 4 | Chạy lại sim1–sim5b với 3 seed (X6.1) trên container (mỗi việc ≤ 10 phút) | Container | `research_plan/sims/*.json` | 1 h |
| 5 | **G★1**: `run_x2core.py` L2 (T2I, DBpedia × B ∈ 1..4) + `run_x31.py` L2 (T2I) + X1.8 + X5.4 | Kaggle ~14 phiên | JSONL | 1 ngày |
| 6 | Phân tích G★1 theo §32; ghi quyết định vào `state/decision_log.md` (D-006) | Container | Quyết định | 2 h |
| 7 | G★2 theo nhánh đã chọn | Kaggle ~30 phiên | | 3–5 ngày |
| 8 | Tạo MSMARCO GT + dataset public (HANDOFF_WORK §8) nếu chưa có | Container + Kaggle | Dataset public | 0.5 ngày |
| 9 | G★3: SOTA chính thức, QPS, LAION (nếu được duyệt) | Kaggle ~40 phiên | | 1–2 tuần |
| 10 | G★4: tổng quát hoá LLM, tái lập | Kaggle ~20 phiên | | 1 tuần |
| 11 | Viết bài theo §36; claim sheet; tra prior art lần cuối | Container | Bản thảo | 4–6 tuần |

## 43. Knowledge Base Update Process

Sau **mỗi** thí nghiệm (kể cả thất bại):

1. **Thẻ thí nghiệm** `state/experiments/X-<id>.md` theo `templates/experiment_card.md`. Điền: kết quả số, CI, commit hash, kernel id, đường dẫn output.
2. **Thẻ giả thuyết** `state/hypotheses/H-<id>.md`. Cập nhật nhãn: [RH] → [PE] → [VF] hoặc [RF]. Ghi thí nghiệm làm thay đổi nhãn.
3. **Kết quả dương** → `positive_findings/research.md`, một dòng: phát biểu, nhãn, nguồn.
4. **Kết quả âm** → `negative_findings/research.md` **và** `state/negative_results.md`. Ghi cả *vì sao thất bại* theo bảng §5: bản chất / cài đặt / giả định / dữ liệu.
5. **Bài học vận hành** (lỗi Kaggle, OOM, thời gian) → `experience_faults/` hoặc `experience_good/` theo định dạng mã A/R/D của repo.
6. **Quyết định** (tiếp tục / dừng / pivot) → `state/decision_log.md` theo `templates/decision_log.md`.
7. **Claim** → `claim_sheet.md`, chỉ khi đã có ≥ [PE] trên ≥ 2 dataset.
8. Cập nhật `HANDOFF_WORK.md` §1 (đang chạy) và §8 (tiếp theo).
9. Cập nhật mục §24 của tài liệu này: đánh dấu trạng thái. Có thể sửa markdown nguồn ở `research_plan/src/` rồi build lại PDF.

## 44. Research Decision Process

**Vòng thích nghi** (lặp sau mỗi cổng):

```
analyze results
  → update evidence labels (H-cards)
  → re-score candidates (§22 table, only criteria affected by evidence)
  → check kill/continue criteria (§15 field 15–16, §33)
  → if a prediction failed: is it implementation (fix, re-run once)
                             or hypothesis (record RF, do not re-run with tweaks)?
  → choose next experiments from §24 by: (expected information gain) / (CPU-h)
  → write decision D-xxx with rationale, then execute
```

**Luật chống tự lừa dối:**

1. **Không đổi metric hay giao thức** sau khi đã xem kết quả, trừ khi phát hiện lỗi. Nếu đổi, ghi lý do và chạy lại *mọi* phương pháp.
2. **Không chạy lại một thí nghiệm âm tính với tham số khác** chỉ để lật kết quả. Một lần sửa lỗi cài đặt là được phép, kèm ghi chép.
3. **Báo cáo mọi cấu hình đã thử**, kể cả những cấu hình không vào bài (phụ lục).
4. **Phân biệt dev/confirm.** Tập confirm chỉ được chạm một lần cho mỗi claim.
5. **Novelty:** trước khi đưa claim vào bài, chạy lại truy vấn trong `state/watch_queries.md` và thêm các truy vấn mới: "recall-optimal clipping", "selection propensity bit allocation", "boundary error quantization recall", "clipping shrinkage inner product".

**Ai quyết định:** các cổng G★1–G★3 và mọi việc tốn > 50 CPU-h hoặc dùng LAION/QPS đều cần chủ repo xác nhận. Agent chuẩn bị bằng chứng và đề xuất; chủ repo chọn.

## 45. Agent Handoff Protocol

Khi kết thúc phiên hoặc chuyển giao:

1. **Trạng thái job:** bảng (kernel id, tài khoản — chỉ tên, X-id, trạng thái, lệnh tải output) trong `HANDOFF_WORK.md` §1. Không ghi token.
2. **Kết quả mới:** đường dẫn file + tóm tắt một dòng + nhãn bằng chứng.
3. **Quyết định đang chờ chủ repo:** danh sách câu hỏi đóng (có/không, chọn A/B).
4. **Việc tiếp theo:** ≤ 5 việc theo thứ tự ưu tiên, mỗi việc có X-id.
5. **Rủi ro đã biết:** lỗi chưa sửa, giả định chưa kiểm.
6. **Commit và push** lên nhánh làm việc. Kiểm `grep -rn KGAT_` trước. Ghi commit hash vào HANDOFF.

**Câu hỏi đang chờ chủ repo từ tài liệu này:**

1. Có chuyển trọng tâm B sang P★ (Selection-Aware) không?
2. Có đóng C sau khi thu E2/E4 không?
3. Có cho phép thêm tham số `clip_scale` vào `qvs/core.py` (mặc định giữ hành vi cũ) không?
4. Có duyệt ~10–20 CPU-h cho G★1 ngay không?
5. Về sau: có duyệt LAION/WebVid và benchmark QPS không?

## 46. References

Mọi arXiv ID dưới đây đã được xác minh *tồn tại* qua arXiv API hoặc trang arXiv trong phiên này (10/12/2026), trừ khi ghi khác. Mô tả nội dung dựa trên abstract và, ở những chỗ ghi chú, trên đọc toàn văn một phần. Mục ghi **[chưa xác minh]** chỉ thấy trong danh sách tìm kiếm hoặc là tài liệu cổ điển chưa tra lại.

### Truy hồi vector lượng tử hoá

| ID | Tên ngắn | Vai trò trong tài liệu |
|---|---|---|
| arXiv:2405.12497 | RaBitQ (SIGMOD 2024) | Baseline; bộ ước lượng không chệch |
| arXiv:2409.09913 | Extended RaBitQ | Baseline nhiều bit |
| arXiv:2504.19874 | TurboQuant (ICLR 2026) | Baseline; MSE-quantizer làm chệch tích vô hướng |
| arXiv:2406.03482 | QJL | Ước lượng không chệch |
| arXiv:2605.13810 | DASHQuant (NeurIPS 2026) | Hadamard + dither, không chệch |
| arXiv:2509.12086 | SAQ | Cấp phát bit theo PCA dữ liệu |
| arXiv:2606.07870 | ASH | Phép chiếu học |
| arXiv:2611.31579 | EZPQ | SVD tối ưu cho PQ |
| arXiv:2608.30384 | RSLM | Lloyd-Max xoay, EVT chọn scale |
| arXiv:2312.16335 | LeanVec / LeanVec-OOD | Giảm chiều query-aware |
| arXiv:2410.22347 | GleanVec (LeanVec-Sphering) | Cơ sở chung Σ_q/Σ_x |
| arXiv:2608.11240 | VQ-bench (whitening) | Whitening theo query; kém identity trên T2I |
| arXiv:2606.00289 | IP-aware quantization | Trọng số chéo |
| arXiv:2611.40712 | Matrix (đồ thị OOD) | G = C_x⁻¹#C_q tường minh |
| arXiv:2512.00956 | WUSH (ICML 2026) | Biến đổi tối ưu dạng geomean (ngầm) |
| arXiv:2609.38121 | WUSH-KV | Như trên cho KV |
| arXiv:1908.10396 | ScaNN anisotropic VQ (ICML 2020) | Loss theo điểm |
| — | Query-Aware Quantization (AAAI 2023, 37(4):4875) **[chưa xác minh trực tiếp]** | Loss theo phân phối query |
| arXiv:2204.00185 | Distill-VQ (và JPQ) | PQ học theo hạng |
| arXiv:2012.11098 | CEOs | Chiếu ngẫu nhiên cho MIPS |
| arXiv:2609.09854 | When Does Low-Bit Quantization Preserve the Decisions of Vector Search? (Xiao & Cao) | Flip bound, close-call risk; **bài gần nhất với C1–C2** |
| arXiv:2609.00364 | Synthetic Twins | MSE ≠ quyết định |
| arXiv:2610.23931 | STLQ | Như trên |
| arXiv:2605.19972 | Block-Sphere VQ | Như trên |
| arXiv:2605.17524 | Coordinate heterogeneity | Dị biệt toạ độ |
| arXiv:2611.07579 | Per-query recall | Bảo đảm recall theo query |
| arXiv:2610.24890 | Query-dependent reading | Minimax |
| arXiv:2605.17415 | IVF-TQ (App. M: FA-IVF-TQ) | **Tiền thân trực tiếp của BTQ-item**; kết quả âm |
| arXiv:1911.04654 | NEQ (AAAI 2020) | Lượng tử hoá chuẩn cho MIPS |
| arXiv:2509.18471 | NVQ | Quantizer không đều theo vector |
| — | Pyramid PQ (Applied Sciences 16(2):853, 2026) | Mã độ dài thay đổi theo méo dạng |
| arXiv:2506.03437 | Quake (OSDI 2025) | Tần suất truy cập theo partition |
| arXiv:2508.15694 | GoVector | Cache node nóng |
| arXiv:2412.01940 | Hub Highway Hypothesis | Hubness trong graph ANN |
| — | Through the Lens of Hubness (SIGMOD 2026) **[chưa xác minh]** | Pruning theo hubness |
| arXiv:2010.11305 | Mixed-Precision Embedding Using a Cache | Tương tự recommender |
| arXiv:2409.20305 | MPE **[chỉ thấy trong kết quả tìm kiếm]** | Như trên |
| arXiv:2308.09395 | SHARK (CIKM 2023) | Như trên |
| DOI 10.1145/1277741.1277776 | Ntoulas & Cho, SIGIR 2007 | Pruning index theo log query |

### LLM PTQ, flip quyết định, KV cache

| ID | Tên ngắn | Vai trò |
|---|---|---|
| arXiv:2603.04956 | WaterSIC (ICML 2026) | Waterfilling theo cột |
| arXiv:2601.17187, arXiv:2605.13768 | High-Rate Quantized MatMul I / II | Lý thuyết rate cao |
| arXiv:2410.13780 | Optimal quantization for matmul (Ordentlich–Polyanskiy) | Lý thuyết |
| arXiv:2507.18553 | GPTQ = Babai | Lý do dừng A |
| arXiv:2611.01669 | Rotated GPTQ ~0.04 bit từ WaterSIC | Lý do dừng A |
| arXiv:2609.37416 | Scale sensitivity GPTQ 2–3 bit | Prior art của C |
| arXiv:2606.02823 | Qift | Lưới 4 mức W2 |
| arXiv:2608.25188 | Great Inversion | Đảo chiều rotation (bác bỏ ở chế độ của repo) |
| arXiv:2610.18139 | Revisiting error feedback | Prior art của C |
| arXiv:2609.11716 | Why PTQ works | Lý thuyết |
| arXiv:2407.09141 | Accuracy is not all you need | Flip ≠ accuracy |
| arXiv:2606.05688 | VSRAQ | PTQ theo margin |
| arXiv:2611.27155 | The Vulnerability Window | Flip ~ Φ(−\|m\|/σ); GPTQ nhiều churn hơn RTN |
| arXiv:2608.21019 | DPQ | Chọn dữ liệu calib theo mục tiêu |
| arXiv:2610.14934 | FidelityQ | Quantizer 4 mức |
| arXiv:2609.36828 | OnPTQ | PTQ |
| arXiv:2608.11212 | Detecting a Route Flip Is Easier Than Knowing Whether to Fix It | MoE routing flip |
| arXiv:2607.01478 | Boundary-Aware Quantization (Kiselev) | Hình học biên quyết định, chỉ classifier nhỏ. **Trùng tên gần với "BTQ": phải trích và phân biệt** |
| arXiv:2611.00486 | GPTQ calib overfitting (Qwen3-1.7B) | Bằng chứng GPTQ < RTN |
| arXiv:2410.14570 | Layer-wise objective ≠ global loss | Như trên |
| — | DAR; "A First-Order Theory of Decision Flips" (workshop NeurIPS 2026, OpenReview) **[chỉ xác minh trang OpenReview qua agent]** | Flip theory |
| arXiv:2606.24033 | Block-GTQ (TurboQuant K3V2 = 0 AIME là kết quả baseline trong đó) | KV |
| arXiv:2605.17757 | OSCAR | KV |
| arXiv:2608.02691 | OptR | KV |
| arXiv:2610.05685 | Spend bytes on breadth | KV |
| arXiv:2405.14256 | ZipCache | KV theo saliency |
| arXiv:2402.18096 | MiKV | KV mixed precision |
| arXiv:2607.18745 | Contraction-gauge preconditioning | Preconditioner |
| arXiv:1004.5529 | Villard & Bianchi | Lượng tử hoá cho phát hiện |

### Cổ điển (chưa tra lại trong phiên này)

- Huang & Schultheiss (1963), block quantization of correlated Gaussian variables — mã hoá biến đổi và cấp phát bit.
- Gupta & Hero (IEEE Trans. Inf. Theory, 2003), high-rate vector quantization for detection.
- Schuchman (1964); Gray & Stockham (1993) — dither trừ.
- Alberti (1983) — công thức biến phân của fidelity: F(ρ, σ) = inf tr(Gρ)·tr(G⁻¹σ).
- Lloyd (1982), Max (1960) — lượng tử hoá vô hướng tối ưu.

### Nguồn trong repo

`repo:HANDOFF_RESEARCH.md`, `repo:HANDOFF_WORK.md`, `repo:docs/*.md`, `repo:experiments/vector_search/results/e1_t2i.json`, `repo:experiments/vector_search/results/e1b_t2i.json`, `repo:experiments/direction_c/report.md`, `repo:experiments/vector_search/qvs/{core,methods}.py`.

### Mô phỏng của tài liệu này

`research_plan/sims/`:

| File | Nội dung |
|---|---|
| `common.py` | Sinh dữ liệu tổng hợp |
| `sim1_mismatch.py` → `sim1.json` | Phân rã |
| `sim1b_boundary_dither.py` → `sim1b.json` | σ∂ trên quantizer thật; clip và dither |
| `sim3_jensen.py` | Dị phương sai |
| `sim3b_boundary.py` → `sim3b.json` | Định luật biên |
| `sim4_theory.py` | T1–T3 |
| `sim5_items.py` → `sim5.json` | BTQ-item |
| `sim5b_unitnorm.py` → `sim5b.json` | Chuẩn đơn vị |

Các file này import `qvs` từ `experiments/vector_search/` của nhánh `cpu-research`. Để chạy lại, đặt biến `QVS_PATH` tới thư mục đó (xem `common.py`).
