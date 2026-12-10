# 100 hướng nghiên cứu, vòng 1 (sau wave 1)

Tài liệu này là danh sách hướng **đã chọn lọc** sau khi tự đánh giá kết quả wave 1 (`w1s`, `w1r`). Mỗi hướng là một hàm đã code trong `experiments/vector_search/sa_runs/dirs_<họ>.py` (đăng ký bằng `@D("A01", ...)`), chạy bằng:

```bash
python -m experiments.vector_search.sa_runs.directions --data t2i --dir A01 --seed 0
```

## Giao thức (không đổi để đẹp số)

- Q_cal = learn[:90k] (moments, propensity); Q_val = learn[90k:91k] (mọi lựa chọn tham số); Q_test = test[:2000] (báo cáo).
- Cột hoặc biến có `LABELLED`/`oracle` dùng nhãn Q_test và **chỉ là cận trên**.
- Dữ liệu: T2I-1M (d=200) đầy đủ; DBpedia-1536 với 300k item (GT tính lại); dữ liệu tổng hợp trong G04–G06.
- Kết quả âm được ghi vào `negative_findings/` như kết quả dương.

## Tiêu chí chọn lọc (vì sao không phải 100 ý ngẫu nhiên)

1. Mỗi hướng kiểm tra **một cơ chế** khác nhau, gắn với một kết quả wave 1 cụ thể (σ∂ ≫ MSE; κ* > 1 ở dbp nhưng không ở T2I/iso; propensity thực nghiệm thắng, giải tích thua).
2. Mỗi hướng có **phép đo quyết định**: thắng/thua được đọc trực tiếp từ hàng JSON, chọn trên Q_val.
3. Đã loại các ý trùng: biến thể chỉ đổi hằng số (gộp vào lưới trong cùng hướng), ý cần GPU, ý cần dữ liệu chưa công khai.
4. Họ H (baseline) và J (phương pháp luận) là bắt buộc để kết quả đứng được ở NeurIPS, dù không tạo phương pháp mới.

## A. Dự báo recall từ σ∂ (lý thuyết hoá phát hiện mạnh nhất của wave 1)

Wave 1: σ∂ dự báo 1−recall với Spearman ≈ 0.985–0.998, MSE chỉ 0.77–0.95. Câu hỏi NeurIPS: σ∂ chỉ là đại lượng tương quan, hay là một **định luật** có thể suy ra recall từng query và ra quyết định?

**Tiêu chí giữ:** Giữ nếu dự báo recall từng query đạt MAE < 0.05 trên Q_test và đường cong z = σ∂/gap trùng nhau giữa phương pháp/dữ liệu; loại nếu chỉ đúng ở mức trung bình.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| A01 | per-query recall predicted from per-query sigma_b (Gaussian noise on all items) |
| A02 | heteroscedastic boundary noise: var(e) linear in score |
| A03 | universal curve: recall vs sigma_b / local score gap (collapse across methods) |
| A04 | one sigma_b predicts recall@1, @10 and @100 |
| A05 | cheap sigma_b proxy (50 queries x 5% items) ranks configurations like full test recall |
| A06 | model-selection regret: pick (method, kappa) per B by sigma_b proxy vs MSE vs val recall |
| A07 | shape of boundary errors: skew / excess kurtosis; Gaussian vs empirical resampling |
| A08 | common-mode error: share of boundary error variance that cannot change the ranking |
| A09 | near-ties: recall loss caused by items within eps of the k-th score (tie-aware recall) |
| A10 | query difficulty: recall per quintile of the local gap, per method |

## B. Clip tối ưu cho recall (RC-Clip mở rộng)

Wave 1: κ* ≈ 1.25–1.5 cho +0.005…+0.012 trên dbp (pca/joint), vô hiệu với iso và B=1; trên T2I κ=2 làm hại. Cần biết κ nên phụ thuộc vào gì (bit, nhóm chiều, item biên) và Lloyd-Max có thay được clip không.

**Tiêu chí giữ:** Giữ nếu thắng κ chung (chọn trên Q_val) với CI 95% > 0 trên ≥ 2 dữ liệu.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| B01 | fine kappa grid for isotropic quantizers at B >= 2 |
| B02 | per-bit-level clip kappa_b (coordinate search on val) |
| B03 | per-dimension-group clip (8 groups by variance rank), coordinate search on val |
| B04 | clip range from the coordinate quantiles of boundary (selected) items vs all items |
| B05 | Lloyd-Max (MSE-optimal non-uniform) levels per dimension |
| B06 | selection-aware Lloyd levels: items weighted by empirical selection propensity |
| B07 | asymmetric clip: uniform levels on [q_lo, q_hi] quantiles per dimension |
| B08 | outlier side channel: keep the m largest /coordinates/ of each vector exact |
| B09 | transfer of kappa*: chosen on one seed / budget, applied to another |
| B10 | clip fitted to the coordinate distribution of selected items (MSE on top-10 items) vs measured kappa* |

## C. Phân bổ bit và cơ sở (basis) cho mục tiêu chọn lọc

Trọng số a·s của joint_qaware là phỏng đoán; kiểm tra số mũ γ, lượng query cần để ước lượng Σ_q, co rút, cơ sở từ item biên, ITQ có trọng số propensity.

**Tiêu chí giữ:** Giữ nếu thay đổi recall ≥ 0.005 với CI > 0, hoặc cho thấy cần ≤ 1k query (giá trị thực tiễn).

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| C01 | allocation weight a^gamma * s: how much should query energy count for recall? |
| C02 | fractional rates: per-dimension level counts L_i (not powers of 2), mixed-radix packing |
| C03 | sample efficiency: Sigma_q from 100 / 1k / 10k / 90k calibration queries |
| C04 | Ledoit-Wolf style shrinkage of Sigma_q when queries are few |
| C05 | no query log: Sigma_q replaced by the item second moment or identity |
| C06 | basis from boundary items: covariance of items that get selected |
| C07 | rotation inside equal-bit blocks: on vs off (joint basis); random full rotation vs identity (uniform bits) |
| C08 | dimension dropping: allow 0-bit dimensions vs force >= 1 bit everywhere |
| C09 | ITQ learned rotation for 1-bit codes (PCA-whitened space) vs random rotation |
| C10 | selection-aware ITQ: Procrustes step weighted by item selection propensity |

## D. Bit theo item (BTQ) thế hệ 2

Wave 1: propensity thực nghiệm (emp_90000) 0.566 vs uniform 0.507 ở 2 bit; propensity giải tích kém hơn uniform. Hướng D tìm propensity rẻ/ổn định hơn và kiểm tra trôi query, item mới, bit liên tục.

**Tiêu chí giữ:** Giữ nếu ≥ 90% lợi ích của emp với chi phí ≤ 10%, hoặc chịu được trôi query.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| D01 | three tiers (lo / mid / hi) at 2 bits per dimension |
| D02 | cluster (IVF-cell) propensity: how often a cell is probed by calibration queries |
| D03 | soft empirical propensity: rank-weighted counts over each query's top-300 |
| D04 | mixture analytic propensity: k-means of queries, one Gaussian per cluster |
| D05 | no query log: propensity from items used as pseudo-queries |
| D06 | Bayesian shrinkage: few empirical counts + analytic prior |
| D07 | query drift: propensity from half of the query clusters, test on queries near the held-out clusters |
| D08 | continuous per-item bits: b_j = clip(round(b0 + gamma*log pi_j), 1, 6) at the same average |
| D09 | exact cache tier: top-f items kept in float32, the rest at 1 bit (same total memory) |
| D10 | online propensity: counts from the first half of the TEST stream, evaluated on the second half |

## E. Bộ ước lượng điểm trên mã

Tách phần lợi ích đến từ ước lượng (hệ số theo vector, độ chính xác query, cận xác suất) khỏi phần đến từ mã.

**Tiêu chí giữ:** Giữ nếu thắng ở cùng số byte (tính cả side-info).

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| E01 | query precision: quantized (4 / 8 bit) mapped queries vs float |
| E02 | isotropic codes + one stored float per vector: unbiased (RaBitQ-style) vs LS vs norm rescaling |
| E03 | per-vector rescaling for non-isotropic codes (one float per vector) |
| E04 | probabilistic error bounds per vector: candidate-set size needed for a recall guarantee |
| E05 | stochastic rounding: two independent 1-bit codes averaged vs one deterministic 2-bit code |
| E06 | ensemble of two 1-bit codes under different random rotations vs one 2-bit code |
| E07 | centering: data mean vs zero vs mean of boundary items |
| E08 | 1-bit thresholds at the per-dimension median (rotated space) instead of the mean |
| E09 | learned per-dimension gains on the codes (ridge fit on calibration boundary pairs) |
| E10 | item-wise score correction by norm decile (fitted on calibration boundary pairs) |

## F. Rerank và đường cong ngân sách

NeurIPS reviewer sẽ hỏi: lợi ích còn không khi có rerank? Đo đường cong recall theo L, rerank thích nghi theo query, Pareto byte/recall.

**Tiêu chí giữ:** Giữ nếu lợi ích còn ≥ 50% sau rerank L=100 hoặc giảm L cần thiết ≥ 2×.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| F01 | rerank depth curves: recall@10 after exact rerank of the top-L, L = 10..400 |
| F02 | adaptive per-query rerank depth from a ground-truth-free difficulty estimate (same mean L) |
| F03 | two-stage codes: 1-bit filter + 3-bit refine on the top-L vs single 3- and 4-bit codes (no float rerank) |
| F04 | residual bit-planes: 1-bit code + 1-bit code of the residual vs a 2-bit code |
| F05 | first-stage objective: kappa chosen by val recall@100 (for reranking) vs by recall@10 |
| F06 | rerank with a 4-bit code instead of float32 (memory-light rerank) |
| F07 | Pareto: bytes touched per query vs recall@10 over (method, B, rerank depth L) |
| F08 | skip the rerank when a ground-truth-free confidence says the code top-10 is already right |
| F09 | multi-k: recall@1 and recall@100 under codes + rerank |
| F10 | cheap rerank with only the leading PCA dimensions of the float vectors |

## G. Tính tổng quát và quy luật co giãn

Kết quả phải đứng vững theo n, d, chuẩn hoá, đuôi nặng, cụm, k, nguồn query và seed.

**Tiêu chí giữ:** Kết luận chỉ được phát biểu cho các điều kiện mà G xác nhận.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| G01 | database size: n = 100k, 300k, full (same queries); do method gaps and clip gains grow with n? |
| G02 | dimension: PCA-truncate data and queries to r dims (new exact problem) |
| G03 | normalisation: cosine problem (unit vectors) vs raw inner product |
| G04 | heavy-tailed coordinates (Student-t, 3 dof) vs Gaussian: clipping and method ranking |
| G05 | clustered data (mixture of 50 Gaussians): methods and item tiers |
| G06 | synthetic sweep for BTQ: query/data overlap x query anisotropy, analytic vs empirical vs uniform |
| G07 | replication grid on the job's dataset (run on MSMARCO when published): methods x B x kappa |
| G08 | kappa* chosen for k = 1 / 10 / 100: does the best clip depend on k? |
| G09 | calibration queries from another file (public queries beyond the test slice) vs learn queries |
| G10 | seed variance: 5 rotation seeds per configuration |

## H. Baseline mạnh ở cùng số bit

PQ/OPQ/ScaNN-like/LVQ/ext-RaBitQ/IVF/SimHash. Không có H, mọi lợi ích ở A–F không đủ cho NeurIPS. Đồng thời ghép ý tưởng chọn lọc (trọng số propensity, metric query) vào PQ.

**Tiêu chí giữ:** Báo cáo trung thực cả khi baseline thắng.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| H01 | PQ (random rotation, 256 centroids / sub-space) vs scalar SA codes at matched bits |
| H02 | OPQ-lite: balanced PCA basis + 4 Procrustes rotations (learned on a sample) |
| H03 | selection-aware PQ: k-means weighted by empirical propensity (selection-weighted distortion) |
| H04 | query-metric PQ: PQ in Sq^{1/2}-whitened coordinates (score distortion E_q<q, r>^2) |
| H05 | ScaNN-like anisotropic PQ (parallel residual penalised, per-sub-space approximation, uncentred) |
| H06 | LVQ (per-vector min/max scalar quantizer after centring) vs SA codes, + rotation |
| H07 | extended-RaBitQ-like multi-bit (per-vector grid search + unbiased rescale) vs iso + fixed clip |
| H08 | IVF residual coding: quantise x - centroid (moments of residuals) vs x itself (exhaustive scoring) |
| H09 | IVF probing x item tiers: recall vs nprobe for uniform 2-bit vs propensity tiers (1/3 bits) |
| H10 | sign random projections (SimHash, m = B*d bits, angle estimator x norms) vs rotated 1-bit codes |

## I. Ghép chồng (stack) và ablation

Các lợi ích có cộng dồn không? Thiết kế giai thừa 2³, κ theo tier, encoder theo tier, Pareto bộ nhớ có tính side-info, cận trên định tuyến oracle (có nhãn).

**Tiêu chí giữ:** Giữ stack nếu thắng thành phần tốt nhất (CI > 0) ở cùng byte.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| I01 | full stack (joint basis + kappa* + empirical item tiers) at 1.5 / 2 / 2.5 / 3 bits vs each single component |
| I02 | stack + low-precision (4-bit iso) rerank of the top-L candidates: honest memory accounting |
| I03 | 2^3 factorial ablation at 2 bits: basis {rand, joint} x kappa {1, kappa*} x tiers {uniform, empirical 1/3} |
| I04 | item tiers + per-vector unbiased rescale (RaBitQ-style factor) inside every tier |
| I05 | kappa per tier: (kappa_lo, kappa_hi) chosen jointly on Q_val vs one kappa for both |
| I06 | basis and scales from propensity-weighted item moments (the items that get selected) + tiers |
| I07 | tier-specific encoders: each tier's basis / scales fitted to the moments of its own items |
| I08 | memory Pareto with side information counted (bytes / vector incl. norms, factors, tier flags) |
| I09 | stack on IVF residuals: residual moments + joint basis + item tiers (exhaustive scoring) |
| I10 | per-query complementarity: oracle routing among methods (upper bound, uses Q_test labels) vs best single |

## J. Phương pháp luận (độ tin cậy của bằng chứng)

Bootstrap item, độ ổn định κ*, power, val nhỏ, cold start, toàn vẹn GT. Quyết định mức độ mạnh của phát biểu trong bài.

**Tiêu chí giữ:** Không có tiêu chí thắng/thua: số liệu dùng để đặt CI và giới hạn phát biểu.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| J01 | item bootstrap: re-draw 50% of the database 5x (exact GT recomputed); spread of method differences |
| J02 | routing from query features: choose joint vs iso per query (logistic on Q_val features) vs best single |
| J03 | kappa* stability: chosen on Q_val for 5 rotation seeds; spread of kappa* and of the test gain |
| J04 | statistical power: per-query paired SD of method differences -> queries needed to detect a gain |
| J05 | cold start: moments fitted on a random half of the items (or 10%) and applied to all items |
| J06 | new items in item tiers: propensity from 80% old items; new 20% get lo / analytic / hi tier |
| J07 | tail behaviour: worst-10% queries (CVaR) and worst decile by exact top-10 gap, per method |
| J08 | kappa chosen with tiny validation sets (50..1000 queries, 30 draws): regret vs the test-best kappa (labelled) |
| J09 | empirical propensity hyper-parameters: kp (top-kp counts) x calibration size, for item tiers |
| J10 | ground-truth integrity: exact top-100 recomputed vs the GT file (set overlap at 10 / 100, ties) |

## Vòng lặp

Người dùng (10/12/2026): sau vòng này, tự đánh giá → nghĩ ≥ 100 hướng mới → chạy hết, lặp thêm 3 lần nữa rồi mới dừng. Mỗi vòng có tài liệu `DIRECTIONS_R<k>.md` riêng và kết quả trong `positive_findings/`, `negative_findings/`.
