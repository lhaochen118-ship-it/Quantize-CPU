# 100 hướng nghiên cứu, vòng 2 (sau vòng 1)

Danh sách **đã chọn lọc** sau khi tự đánh giá kết quả vòng 1 (`d1`, sids 267–430) và wave 1. Mỗi hướng là một hàm trong `experiments/vector_search/sa_runs/dirs_<họ>.py` (họ K–U; bỏ chữ O vì dễ nhầm với số 0), chạy bằng:

```bash
python -m experiments.vector_search.sa_runs.directions --data msm --dir M01 --seed 0
```

## Giao thức (giữ nguyên vòng 1)

- Q_cal = learn[:90k], Q_val = learn[90k:91k] (mọi lựa chọn), Q_test = test[:2000] (chỉ báo cáo).
- Calibration giữa các tier (cập nhật trước wave đầy đủ): vòng 1 cho thấy dấu ngược nhau giữa dataset (I04: item_unbiased cứu tier trên DBpedia nhưng phá tier trên T2I, LS thì ngược lại). Vì vậy mọi nhánh "đã hiệu chuẩn" dùng chế độ `val`: chọn một trong none / tier_ls / item_ls / item_unbiased / affine theo recall@10 trên Q_val, rồi báo cáo trên Q_test. Lựa chọn được ghi vào dòng `diag=cal_choice` (và cột `cal_chosen`). Chế độ `val0` chỉ chọn trong none / tier_ls / affine (không có số thực riêng từng item); các nhánh "cùng bộ nhớ" (Q03, R02) dùng `val0`. S04/S05 so với uniform tốt nhất có cùng quyền chọn calibration.
- Hàng có `oracle=1` dùng nhãn Q_test, chỉ là cận trên hoặc chẩn đoán, không dùng để chọn.
- Dữ liệu: T2I-1M (d=200), DBpedia-1536 (300k item, GT tính lại), **mới:** MSMARCO-e5small-1M (d=384, `nhatlong1103/msmarco-e5small-1m`, GT chính xác) làm bộ dữ liệu thật thứ ba để kiểm tra tái lập.
- Bộ nhớ được tính đủ: mỗi float phụ = 32 bit/item.

## Bằng chứng dẫn tới vòng 2

1. **Lệch thang điểm giữa các tier** là nguyên nhân BTQ thua ở DBpedia (tier ngẫu nhiên 0.52 < uniform 1 bit 0.80); hệ số không chệch theo vector sửa được (I04 dbp: 0.677 → 0.892, uniform 2 bit 0.887). Tuy vậy, tier đã hiệu chỉnh vẫn thua uniform 2 bit cũng có hệ số (0.901), và thua joint uniform (0.948).
2. Ở T2I, tier tăng recall trên mã nhưng làm giảm recall sau rerank.
3. σ∂ là đại lượng dự báo recall gần như hoàn hảo ở mức cấu hình (Spearman ≥ 0.998).

## K. Nguồn gốc, độ tập trung và khả năng chuyển giao của propensity

Vòng 1: tier theo item giúp mạnh ở T2I (đa phương thức) nhưng không giúp ở DBpedia. Giả thuyết: lợi ích do độ tập trung propensity (hubness) và độ ổn định learn→test quyết định.

**Tiêu chí giữ:** Giữ nếu một đại lượng đo được không cần nhãn (Gini, skew N10, Spearman nửa-nửa) xếp hạng đúng lợi ích tier giữa 3 bộ dữ liệu.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| K01 | propensity concentration (Gini, top-1% mass) and transfer: split-half Spearman of learn counts; learn vs test-oracle |
| K02 | coverage curve: share of test top-10 / top-100 neighbours inside the top-f items by each propensity score (oracle diagnostic) |
| K03 | hubness: skewness of N_10 (test queries -> items) vs in-modal N_10 (items as queries); predicts tier gains? |
| K04 | controlled modality gap: queries moved toward the item distribution, q_t = (1-t) q + t x_rand; tier gain vs t |
| K05 | safe BTQ: choose {uniform, tier plans} x {none, calibrated} on Q_val only; report the chosen test recall vs uniform |
| K06 | pseudo-query propensity without a query log: items recoloured to the query mean / covariance (needs Sigma_q only) |
| K07 | learn -> test shift: propensity from test-query half A (queries only, no labels) evaluated on half B vs from learn |
| K08 | who loses under tiers: per-query recall change (tiers+cal vs uniform 2) vs query propensity mass of its true top-10 |
| K09 | propensity from query k-means centroids (m = 100 / 1k / 10k centroids, size-weighted) vs 90k raw queries |
| K10 | hi-tier stability: Jaccard of hi-tier sets from disjoint calibration halves at f = 0.05 / 0.1 / 0.25 / 0.5 |

## L. Gộp (merge) và rerank giữa các tier

Vòng 1: tier tăng recall@10 trên mã nhưng làm giảm recall sau rerank (joint 0.836 so với 0.952 ở T2I), vì láng giềng thật ở tier thấp rơi khỏi danh sách ứng viên.

**Tiêu chí giữ:** Giữ nếu một luật gộp hoặc hiệu chỉnh khôi phục recall sau rerank ≥ mức uniform mà không mất recall trên mã.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| L01 | merge rule x calibration for 1/3 tiers: recall@10 after exact rerank of L = 100 / 200 / 400 vs uniform 2-bit |
| L02 | quota merge: share of the candidate list given to the low tier (0.1 .. 0.9), L = 200, recall after rerank |
| L03 | plan chosen on Q_val for recall AFTER rerank (L = 100) vs for code-only recall: does the choice change? |
| L04 | floor on the low tier: 2/3 and 2/4 tiers (2.5 / 3 bits) vs uniform 3: does a 2-bit floor remove the rerank loss? |
| L05 | rerank depth needed for recall@10 >= 0.9 / 0.95 / 0.99 per configuration (uniform, tiers, calibrated tiers) |
| L06 | low-tier score offset c × (tier noise × ‖q‖) before the score merge, c chosen on Q_val after rerank (L = 100 / 200). *(Thay bản cũ trùng L02.)* |
| L07 | recall@100 of the candidate list (L = 100 / 1000) under tiers vs uniform: is the loss confined to the rerank boundary? |
| L08 | where do missed neighbours live: share of missed true top-10 (after rerank100) in the low tier vs its population share |
| L09 | merge rule under a 3-tier plan 1/2/4 (5% / 85% / 10%): plain score vs calibrated vs z-score, after rerank 100 |
| L10 | k-dependence of the tier effect: recall@1 / @10 / @50 / @100 (codes only and after rerank 200), tiers_cal vs uniform |

## M. Hiệu chỉnh điểm giữa các tier (ưu tiên cao nhất)

Chẩn đoán vòng 1 (DBpedia): tier ngẫu nhiên 1/3 bit (0.52) thua uniform 1 bit (0.80). I04 xác nhận: hệ số không chệch theo vector kéo BTQ từ 0.677 lên 0.892. Lỗi nằm ở thang điểm, không nằm ở propensity.

**Tiêu chí giữ:** Giữ nếu hiệu chỉnh không cần float (tier_ls, tier_unbiased, affine) đạt ≥ 80% lợi ích của item_unbiased; báo cáo cả khi tier đã hiệu chỉnh vẫn thua uniform.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| M01 | random 1/3 tiers (no propensity): does calibration alone close the gap to uniform 2-bit? (isolates calibration) |
| M02 | diagnosis: per-tier score shrinkage (slope / bias of estimated vs exact score on top-100 pairs) per level and kappa |
| M03 | calibrated BTQ (empirical propensity) vs uncalibrated vs uniform, plans 1/2 1/3 1/4 2/3 2/4 |
| M04 | optimistic merge for candidate generation: score + beta * tier noise (UCB) -> recall@100 / rerank |
| M05 | kappa = 2 collapse: does calibration rescue BTQ with clipped codes? |
| M06 | kappa per tier chosen on Q_val WITH calibration (item_unbiased) vs without |
| M07 | calibrated BTQ + exact rerank: does calibration also repair the rerank loss of tiers? |
| M08 | affine calibration from few calibration queries (50 / 200 / 1000 / 5000): sample efficiency |
| M09 | calibrated mixed precision without propensity: random / norm-ranked tiers at 1.5 and 2 bits vs uniform |
| M10 | per-vector unbiased factor for UNIFORM codes (no tiers) across bases: the calibration gain without mixing |

## N. Dùng định luật σ∂ làm công cụ

Wave 1: σ∂ có Spearman 0.998–0.999 với 1−recall trên khoảng 500 cấu hình. N chuyển định luật thành công thức đóng, ước lượng nhiễu không cần GT, ngoại suy số bit, dự báo cho tier và cho rerank.

**Tiêu chí giữ:** Giữ nếu công thức không cần GT có MAE < 0.03 ở mức cấu hình và chọn κ với regret ≤ chọn bằng Q_val.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| N01 | closed-form recall formula Phi((s_j - tau)/(sqrt2 sigma_b)) vs simulation-free actual recall@10, per config and per query |
| N02 | GT-free per-query noise from the code (per-dim error variance x mapped query): vs measured sigma_b, and as recall predictor |
| N03 | bit-budget extrapolation: fit sigma_b(B) = c 2^{-gB} on B = 1, 2; predict sigma_b and recall at B = 3, 4 |
| N04 | tiers in the law: per-item noise + per-tier bias (measured) predicts uncalibrated vs calibrated tier recall |
| N05 | recall after exact rerank of the top-L predicted by the law (tau at rank L) across configs, L = 20 / 50 / 100 |
| N06 | leave-method-out: z = sigma_b / gap -> recall curve fitted on 3 methods predicts the 4th (isotonic fit) |
| N07 | hard-query detection without labels: AUROC for recall@10 < 0.7 from GT-free sigma/gap vs code-score gap vs query norm |
| N08 | per-query adaptive rerank depth from the GT-free formula (smallest L with predicted recall >= t) vs fixed L, same mean L |
| N09 | sample efficiency of the law-based selector: sigma_b from 25 / 50 / 100 / 200 calibration queries (exact top-300 computed) |
| N10 | law-predicted kappa*: kappa minimising the GT-free formula (analytic sigma, code profile) vs val-chosen kappa, regret on test |

## P. Item nào đáng được thêm bit

Propensity bỏ qua việc lỗi mã của item lớn hay nhỏ. P thử điểm = propensity × mức giảm lỗi, propensity gần ranh giới, làm trơn qua đồ thị kNN, cold start (mở rộng J06 bằng kNN + hiệu chỉnh), và trần oracle.

**Tiêu chí giữ:** Giữ nếu một điểm số thắng propensity thô với CI > 0 trên ≥ 2 bộ dữ liệu.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| P01 | error-aware tiers: score = propensity x (1-bit error - 3-bit error) vs propensity alone vs error alone |
| P02 | boundary-aware propensity: counts at ranks 5..50 (near the cut) vs top-100 counts vs top-10 counts |
| P03 | four levels 1/2/3/4 by greedy marginal value (propensity x error reduction per bit) at 2 bits average vs two tiers |
| P04 | graph-smoothed propensity: counts propagated over the item 10-NN graph (helps items never seen by calibration queries) |
| P05 | cold start: 20% of items 'inserted later' (excluded from propensity), scored by their item-kNN neighbours vs by zero |
| P06 | fraction sweep at 2 bits average (lo/hi, f): (1,3,.5) (1,4,.33) (1,5,.25) (1,6,.2) (0,4,.5)* with calibration |
| P07 | hybrid basis per tier: high tier joint_qaware, low tier iso 1-bit (different encoders), calibrated merge |
| P08 | low budgets with calibration: 1.25 / 1.5 bits via (1,2,f) and (1,3,f) vs uniform 1 and joint 1-bit |
| P09 | item norm x propensity (MIPS: large-norm items dominate top lists): score = p * |x|^a, a in {0, 1, 2} |
| P10 | oracle ceiling: tiers from test-query counts (label leak, upper bound) vs learn counts, with calibration |

## Q. Bộ ước lượng nhận biết nhiễu (1–2 float phụ mỗi item)

Hệ số không chệch giúp mã iso. Q hỏi thông tin phụ khác mua được gì, và so sánh công bằng với việc tiêu cùng 32 bit vào mã.

**Tiêu chí giữ:** Giữ nếu thắng phương án tiêu cùng số bit vào mã (Q03) trên ≥ 2 bộ dữ liệu.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| Q01 | optimistic candidate generation: score + beta * |q'| * residual_norm_j / sqrt(d), beta in {-1, 0, .5, 1, 2}; rerank 100 |
| Q02 | item-dependent posterior shrinkage: s = mu_q + (s_hat - mu_q) * rho_j, rho_j = 1 / (1 + c * resid_j^2 / |y_j|^2) |
| Q03 | memory-equal: +1 float per item (unbiased factor) vs the same 32 bits spent on codes (B + 32/d bits per dim, fractional plan) |
| Q04 | per-dimension-group factors: G = 1, 2, 4, 8 unbiased factors per item (G floats) for iso 1-bit and joint 1-bit |
| Q05 | error sketch: m sign bits of <y - f yhat, u_k> (random u_k) + one scale; score += scale * sum_k sign_k <q', u_k> / m |
| Q06 | factor quantised to 2 / 4 / 8 bits (log-uniform grid) vs float32: is a 1-byte calibration enough? |
| Q07 | diagnostic: spread of the unbiased factor across items (CV, quantiles) and its correlation with propensity / norm, per level |
| Q08 | does the factor subsume RC-Clip? kappa sweep with and without the unbiased factor, iso / rand / joint at B = 1, 2 |
| Q09 | k-dependence of the factor's gain: recall@1 / @10 / @100 (codes only), iso 1/2-bit and rand 2-bit |
| Q10 | probabilistic top-k ranking: rank by P(s_j > tau_q) = Phi((s_hat_j - tau_q) / sigma_j) with per-item sigma_j vs by s_hat |

## R. Kênh chính xác hạng thấp theo metric của query

<q,x> = <q−m_q,x> + <m_q,x>; số hạng thứ hai chỉ phụ thuộc item nên lưu chính xác bằng 1 float. Ở dữ liệu đa phương thức, hướng trung bình query (modality gap) là nguồn lỗi chung lớn.

**Tiêu chí giữ:** Giữ nếu kênh m_q thắng việc tiêu 32 bit vào mã (R02) và bù cộng với tier đã hiệu chỉnh (R06/S10).

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| R01 | exact query-mean channel: one float <mq, x - mu> per item + code of the rest, vs codes alone (iso / rand / joint, B = 1, 2) |
| R02 | rank-r exact query-PC channel (r = 1, 2, 4, 8, 16) + coded remainder, vs spending 32r bits on more code bits |
| R03 | what explains propensity? Spearman of empirical propensity with <mq, x>, |x|, x' Sq x, and the analytic propensity |
| R04 | log-free tiers: score = <mq, x> (needs only the mean query) vs empirical / analytic propensity, calibrated merge |
| R05 | share of the boundary score spread explained by the query-mean part: var_j<mq,x_j> / var_j<q,x_j> over each query's top-100 |
| R06 | query-mean channel + calibrated tiers (1/3 at 2 bits) vs tiers alone vs channel alone |
| R07 | centred-query basis: joint basis built from the centred query covariance + exact mean channel vs joint from the second moment |
| R08 | which subspace to keep exact (r = 8 floats): top query PCs vs top item PCs vs random directions |
| R09 | span of 16 query k-means centroids kept exact (16 floats per item) vs the top-16 query PCs |
| R10 | channel + unbiased factor (2 floats per item) vs factor alone vs channel alone, iso 1/2-bit |

## S. Stack v2 và đánh giá đầu-cuối trung thực

Stack vòng 1 (chưa hiệu chỉnh) thua joint uniform ở DBpedia. S ghép basis + κ* + tier + hiệu chỉnh; mọi lựa chọn trên Q_val; có ablation giai thừa, baseline cùng bit (PQ, LVQ, ext-RaBitQ), seed, bootstrap CI và thời gian.

**Tiêu chí giữ:** Giữ nếu stack v2 chọn trên Q_val thắng uniform tốt nhất với CI > 0 trên ≥ 2/3 bộ dữ liệu.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| S01 | stack v2 (joint + kappa* + tiers + calibration), all choices on Q_val, at 1.5 / 2 / 2.5 / 3 bits vs best uniform |
| S02 | 2^4 factorial at 2 bits: basis {rand, joint} x kappa {1, kappa*} x tiers {uniform, 1/3} x calibration {none, item} |
| S03 | matched-bit baselines vs stack v2 at 1 / 2 bits: PQ (rand rot), LVQ (rot), ext-RaBitQ-like, iso + factor |
| S04 | seeds: stack v2 val-chosen config at 2 bits under 3 rotation seeds (spread of test recall and of the chosen config) |
| S05 | paired bootstrap CI (2000 resamples of test queries) of stack v2 minus best uniform, per budget |
| S06 | very low budgets: 1.0 / 1.25 bits: (1,2,.25) tiers + calibration, joint 1-bit + factor, iso 1-bit + factor |
| S07 | timing (numpy, 1 thread equivalent shares): encode time / item and scan time / query of each stack component |
| S08 | per-tier kappa + calibration: (kappa_lo, kappa_hi) grid chosen on Q_val with item_unbiased, joint basis, 1/3 tiers |
| S09 | stack v2 on IVF residuals (1024 lists, exhaustive scoring): tiers + calibration on residual codes |
| S10 | stack v2 + exact query-mean channel (round-2 R01) at 2 bits: does the channel add on top of tiers + calibration? |

## T. Độ bền và khả năng chuyển giao

Tier phụ thuộc log query. T thử drift sang cụm chưa thấy, log nhỏ hoặc đã khử trùng, query ngoài phân phối, query nhiễu, log rẻ (từ mã), và thiệt hại theo nhóm (fairness theo cụm).

**Tiêu chí giữ:** Giữ phương pháp nếu không cụm nào mất recall có ý nghĩa (CI < 0) khi đã hiệu chỉnh; ngược lại ghi vào negative_findings.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| T01 | drift: propensity from half of 16 query clusters; test on test queries of the held-out clusters vs of the seen clusters |
| T02 | small query logs: propensity from 100 / 1k / 10k / 90k calibration queries, calibrated 1/3 tiers |
| T03 | out-of-distribution queries: items used as queries (in-modal) on tiers built from the real query log |
| T04 | query noise: test queries + Gaussian noise (relative 0.1 / 0.3 / 0.5), GT recomputed; tier gain vs noise |
| T05 | calibration under drift: affine calibration fitted on seen-cluster queries vs query-free item_unbiased, on held-out clusters |
| T06 | kappa transfer: kappa* chosen for uniform codes reused inside tiers vs kappa chosen for the tiered system (joint basis) |
| T07 | worst subgroup: test queries whose true top-10 is >= 50% low-tier items; recall uniform vs tiers vs tiers+cal (+ bootstrap CI) |
| T08 | cheap logs: propensity from code-based top-100 (1-bit iso / 4-bit iso codes) instead of exact top-100 |
| T09 | deduplicated log: calibration queries with a near-duplicate (cos > 0.95) earlier in the log removed |
| T10 | per-cluster fairness: recall change (tiers+cal - uniform 2) in each of 16 query clusters; worst cluster and its CI |

## U. Quy luật co giãn

Nêu phạm vi hiệu lực của các hiệu ứng vòng 2 theo n, d, số bit B, k và số query test.

**Tiêu chí giữ:** Báo cáo xu hướng; giữ nhận định chỉ trong phạm vi đã đo.

| ID | Hướng (cơ chế được kiểm tra) |
|---|---|
| U01 | database size: n = 10% / 30% / 100% (exact GT recomputed): calibration gain and calibrated tier gain vs n |
| U02 | dimension: PCA-truncate data and queries to r = 32 / 64 / 128 dims (new exact problem): calibration and tier gains vs d |
| U03 | high rate: B = 1..6 for iso, rand, joint, each with and without the unbiased factor (where do gains vanish?) |
| U04 | recall@k for k = 1 / 10 / 100 / 1000 (exact top-1000 GT for 500 test queries): calibrated tiers vs uniform vs joint |
| U05 | tier gain vs bit budget: calibrated (lo, lo+2, 0.5) tiers at 2 / 3 / 4 / 5 bits vs uniform at the same budget |
| U06 | query-mean channel vs n (10% / 100%) and vs B (1, 2, 3): does the exact channel's gain shrink with rate? |
| U07 | number of test queries: spread of recall@10 differences (tiers_cal - uniform) over random 500 / 1000 / 2000-query subsets |
| U08 | calibration gain vs dimension for iso codes (PCA-truncated r = 32 / 64 / 128 / full) at B = 1, 2 |
| U09 | tier plan vs n at a fixed 1.5 bits: val-chosen among (1,2,.5) / (1,3,.25) / (1,4,1/6) at n = 10% / 100%. *(Bản cũ so các ngân sách bit khác nhau.)* |
| U10 | recall-vs-memory frontier (bits incl. side floats) over {iso, joint} x {uniform B, +factor, tiers+cal, +channel} |

## Vòng lặp

Vòng 2/4. Sau khi có kết quả: tự đánh giá, ghi findings, rồi viết `DIRECTIONS_R3.md`.
