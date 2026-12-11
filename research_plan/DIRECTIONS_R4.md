# 100 hướng nghiên cứu, vòng 4 (vòng cuối của chu trình 4 vòng)

Mỗi hướng là một hàm trong `experiments/vector_search/sa_runs/dirs_<họ>.py`, họ **AA, AB, AC, AD, AE** (mỗi họ 20 hướng, ID `AA01`–`AA20`, …), chạy bằng:

```bash
python -m experiments.vector_search.sa_runs.directions --data deep --dir AA01 --seed 0
```

## Tự đánh giá trước vòng 4 (trung thực)

Nguồn: `RESULTS_R1.md`, `RESULTS_R2.md`, `results_data/r3.json` (vòng 3, seed 0 đủ; V/W/X có thêm seed), `HANDOFF_RESEARCH.md` §6–§9, `LITERATURE_SCAN.md` (2110.08919 đã đọc toàn văn).

**Điều đứng vững.** joint+ (cơ sở joint từ Σ_q và Σ_x, reverse water-filling, clip chọn trên Q_val, gain theo chiều, hệ số 4 bit theo vector) ở **cùng bộ nhớ** thắng AVQ-PQ (ScaNN, cài trung thực) và OPQ trên t2i, msm, hpq ở 1 và 2 bit, chênh 0.01–0.08 (V01, W20). Thắng OPQ trên dbp ở mọi B đã có số.

**Điều chưa đứng vững.**
1. **Deep-1M thua.** AVQ-PQ hơn joint+ ở 1, 2, 4 bit (W20; V01 2 bit 0.570 so với 0.552). Deep là ca "query ≈ item" và d = 96 nhỏ, nơi codebook PQ mạnh.
2. **dbp chưa có so sánh cùng bộ nhớ với AVQ.** V01 dbp: joint dùng nhiều bit hơn 20–38% và AVQ chỉ học trên 100k item; W20 bỏ AVQ vì trần chi phí 64 không gian con.
3. **msm/hpq ở B ≥ 1.5 chỉ có OPQ**, vì AVQ vượt trần chi phí.
4. **Đa seed.** Y, Z mới có seed 0 (seed 1 đang chạy); kết luận chính cần ≥ 3 seed với CI ghép.
5. **Hệ thống.** Chưa có kernel thật; câu chuyện QPS chưa có.
6. **Lý thuyết.** σ∂ xếp hạng tốt, nhưng dự báo mức lệch (Y20, N01).
7. **Novelty.** 2110.08919 không đi trước lõi; đối thủ thật là ScaNN/AVQ và các rotation quantizer (RaBitQ, LeanVec-OOD). Bài phải nói rõ *khi nào* biết query thì thắng (độ lệch query–item) và *vì sao*.

**Luận đề bài sau vòng 4 (giả thuyết cần kiểm):** "Ở cùng số byte, lượng tử vô hướng trong cơ sở biết query (joint+) thắng lượng tử vector biết điểm (AVQ) khi phân phối query lệch khỏi phân phối item; lợi thế tăng theo một đại lượng đo được trước khi mã hoá (độ lệch Σ_q so với Σ_x), và mất đi khi query ≈ item." Các họ dưới đây hoặc xác nhận, hoặc bác bỏ luận đề này.

## Giao thức (giữ nguyên, thêm đa seed)

- Q_cal = learn[:90k], Q_val = learn[90k:91k] (mọi lựa chọn), Q_test = test[:2000] (chỉ báo cáo).
- Bộ nhớ tính đủ: mã + side info theo item (mỗi float 32 bit) + id centroid; codebook và ma trận báo riêng. **Mọi so sánh "cùng bộ nhớ" phải assert `bits_total` bằng nhau** (dùng `contrast_rows` của `dirs_w.py`).
- Dataset: `t2i`, `dbp` (`--nitems 300000`), `msm`, `deep`, `hpq`. Seed: 0 cho mọi hướng; họ AA chạy thêm seed 1–4.
- Ý nghĩa: bootstrap cặp 2000 lần; "thắng" = cận dưới CI95 > 0. Khi có nhiều seed, báo mean ± CI ghép và đếm số seed đổi dấu.
- Ngân sách: một job ≤ 9 giờ trên CPU Kaggle 4 nhân, RAM ≤ 28 GB; job vượt ngân sách phải tự giảm (sample huấn luyện) và ghi một dòng `budget`.

## AA. So sánh quyết định ở cùng byte (ưu tiên 1, 8)

**Tiêu chí giữ:** joint+ ≥ baseline mạnh nhất chọn trên Q_val ở 1 và 2 bit trên ≥ 4/5 dataset; ở 2 bit Δ ≥ 0.02 với cận dưới CI > 0 trên ≥ 3 dataset; không seed nào đổi dấu ở các dataset thắng.
**Thử bác bỏ:** joint+ − best có CI95 ≤ 0 ở ≥ 2/5 dataset tại 2 bit.

| ID | Hướng |
|---|---|
| AA01 | Bảng chính: joint+ vs {AVQ-PQ, OPQ} ở B ∈ {1, 1.5, 2, 3, 4}, cùng `bits_total`, **bỏ trần chi phí AVQ** bằng cách học AVQ trên sample 25k và mã hoá theo khối; chọn T của AVQ trên Q_val khi đủ ngân sách |
| AA02 | AA01 với PQ 4 bit/không gian con (16 centroid, kiểu fast-scan) làm baseline thêm: cùng byte, gấp đôi số không gian con |
| AA03 | RaBitQ và ext-RaBitQ (bit theo chiều 1–4, hệ số theo vector tính vào bộ nhớ) cùng byte |
| AA04 | LVQ (scale + offset theo vector) và faiss-style SQ (min/max theo chiều) cùng byte |
| AA05 | LeanVec-OOD-like: chiếu tuyến tính học từ Σ_q, Σ_x rồi SQ đều; cùng byte — tách đóng góp của "biết query" ra khỏi "giảm chiều" |
| AA06 | AVQ-PQ với codebook học trên **toàn bộ** item (không sample) ở các dataset đủ nhỏ, để đo thiệt hại của việc sample |
| AA07 | Bảng chính sau rerank: recall@10 sau rerank top-L (L ∈ {20, 50, 100, 200}) cho mọi phương pháp của AA01 |
| AA08 | Recall@1, @10, @100 và nDCG@10 cho mọi phương pháp của AA01 (kết luận có phụ thuộc metric không) |
| AA09 | Đường recall@10 theo byte (B từ 0.5 đến 8) cho joint+ và baseline tốt nhất: điểm cắt nhau (nếu có) |
| AA10 | Ablation cùng byte của joint+: bỏ từng thành phần (cơ sở joint → PCA/iso; water-filling → đều; clip val → Gauss; gain; hệ số) |
| AA11 | Ablation cộng dồn: iso → +joint → +clip → +gain → +hệ số, cùng byte, CI từng bước |
| AA12 | Độ nhạy theo kích thước log query (1k, 10k, 90k) cho joint+ và AVQ (AVQ không dùng query nhưng có T chọn trên val) |
| AA13 | Độ nhạy theo kích thước Q_val (100, 300, 1000) dùng để chọn tham số: lựa chọn có ổn định không |
| AA14 | Bootstrap theo item (lấy lại 80% item, 5 lần): độ biến thiên của Δ(joint+ − best) |
| AA15 | Phân tích theo query: tỉ lệ query mà joint+ thắng/hoà/thua AVQ, và đặc trưng của nhóm thua (‖q‖ chiếu lên Σ_x, góc với m_q) |
| AA16 | Worst-10% recall (CVaR) cho mọi phương pháp của AA01 |
| AA17 | Phiên bản "không cần log query": joint+ với Σ_q thay bằng Σ_x (items-as-queries) vs AVQ, cùng byte — nếu bài phải chạy không có log |
| AA18 | Chi phí: thời gian học + mã hoá (giây/triệu item) cho mọi phương pháp của AA01 |
| AA19 | Bộ nhớ đầy đủ (codebook, ma trận, side info) và điểm hoà vốn theo n cho mọi phương pháp |
| AA20 | Tổng hợp: bảng chính có CI ghép seed (job này chạy trên seed được giao, bảng ghép làm khi tổng hợp) |

## AB. Khi nào biết query thì thắng: độ lệch query–item (giải thích Deep)

**Tiêu chí giữ:** tồn tại một đại lượng đo trước khi mã hoá (ví dụ khoảng cách giữa Σ_q và Σ_x) mà Δ(joint+ − AVQ) tăng đơn điệu theo nó, Spearman ≥ 0.7 trên các điểm (dataset × mức lệch), và dự báo được dấu của Δ trên dataset bị bỏ ra.
**Thử bác bỏ:** trên các mức lệch tổng hợp có kiểm soát, Δ không tăng theo độ lệch, hoặc Deep vẫn thua khi tăng lệch.

| ID | Hướng |
|---|---|
| AB01 | Đo độ lệch: tr(Σ_q Σ_x⁻¹)/d, KL Gauss, góc giữa không gian con chính, năng lượng của m_q, hệ số thay đổi phổ — trên 5 dataset |
| AB02 | Deep với query bị lệch có kiểm soát: q' = q + t·v (v là hướng trị riêng nhỏ của Σ_x), t ∈ {0, 0.5, 1, 2}; Δ(joint+ − AVQ) theo t |
| AB03 | Ngược lại trên msm/hpq: làm query gần item hơn (trộn q với item lân cận theo λ); Δ có giảm về 0 không |
| AB04 | Phổ của Σ_q trong cơ sở của Σ_x: chỉ số "phổ lệch" và tương quan với lợi ích của cơ sở joint so với PCA |
| AB05 | AVQ trong toạ độ joint (cơ sở joint rồi AVQ-PQ): cộng dồn hay không, trên 5 dataset (vòng 3 synth âm, kiểm trên dữ liệu thật) |
| AB06 | SQ trong toạ độ OPQ (xoay của OPQ rồi water-filling theo query): tách cơ sở và bộ lượng tử |
| AB07 | Deep: số chiều d=96 nhỏ — kiểm bằng cách nối hai vector Deep (d=192) hoặc chiếu ngẫu nhiên lên d cao hơn; lợi thế của PQ có giảm không |
| AB08 | Cắt chiều t2i/msm/hpq xuống 96 (PCA) rồi so joint+ vs AVQ: có phải do d nhỏ chứ không do lệch |
| AB09 | Chuẩn của item: Deep có chuẩn biến thiên lớn? So khi chuẩn hoá item (MIPS → cosine) |
| AB10 | Lượng tử 8 bit theo không gian con của joint (PQ trong cơ sở joint, 256 centroid) vs SQ joint ở cùng byte |
| AB11 | Hybrid: chọn giữa joint+ và AVQ trên Q_val theo dataset (selector) — có bao giờ thua cả hai không |
| AB12 | Hybrid theo khối chiều: các toạ độ joint có a_i lớn mã bằng PQ, phần còn lại SQ |
| AB13 | Dự báo dấu Δ trên dataset bị bỏ ra từ đại lượng AB01 (leave-one-dataset-out, 5 điểm) |
| AB14 | Tổng hợp dữ liệu Gauss có kiểm soát (d ∈ {64, 128, 384}, độ lệch ∈ 5 mức): bản đồ pha joint+ vs AVQ |
| AB15 | Như AB14 với đuôi nặng (Student-t ν ∈ {3, 5}) |
| AB16 | Phân phối theo cụm (mixture of Gaussians), query từ một tập con cụm: lệch theo cụm |
| AB17 | Deep với log query khác nhau: learn query gốc vs item-as-query — Deep có thực sự "query ≈ item" không |
| AB18 | Độ lệch theo thời gian: fit trên log nửa đầu, test trên nửa sau (nếu có thứ tự) hoặc theo cụm |
| AB19 | Vai trò của m_q: tách thành phần trung bình query, mã phần dư; Δ trên Deep |
| AB20 | Tổng hợp: biểu đồ Δ theo độ lệch trên 5 dataset thật + tổng hợp |

## AC. Lý thuyết: cận recall theo σ∂ và tính tối ưu của phân bổ joint (ưu tiên 2)

**Tiêu chí giữ:** MAE leave-one-family-out < 0.02 trên ≥ 4/5 dataset, và phân bổ theo lý thuyết không thua phân bổ tham lam theo recall quá 0.005.
**Thử bác bỏ:** MAE LOFO ≥ 0.02 trên ≥ 2 dataset, hoặc thứ tự dự báo giữa phân bổ sai ở ≥ 2 dataset.

| ID | Hướng |
|---|---|
| AC01 | Kiểm giả định A1 (sai số toạ độ độc lập, Gauss) trên 5 dataset: kurtosis, tương quan chéo của sai số trong cơ sở joint |
| AC02 | Kiểm giả định A2 (biên địa phương: item biên chiếm σ∂): tỉ lệ đóng góp theo hạng |
| AC03 | Đo σ̃² thực nghiệm vs Σ_i a_i s_i δ(b_i) dự báo, theo phân bổ (đều, water-filling, tham lam) |
| AC04 | Cận Cantelli/union cho recall@10: độ chặt (cận vs thực) trên 5 dataset × B |
| AC05 | Hiệu chỉnh LOFO: fit z = σ∂/gap trên các họ mã khác, dự báo họ bị bỏ (rand, iso, pca, joint, PQ, AVQ) |
| AC06 | Leave-one-B và leave-one-d: ngoại suy theo bit và theo số chiều |
| AC07 | Cross-dataset: fit trên 4 dataset, dự báo dataset thứ 5, sau chuẩn hoá theo gap |
| AC08 | Phân bổ tối ưu theo cận (water-filling trên μ_i = a_i s_i) vs tối ưu thực (tham lam theo r10_val): khoảng cách |
| AC09 | Mô hình sai số clip: thêm số hạng clip vào σ∂ (msm đuôi nặng) và kiểm lại dự báo |
| AC10 | σ∂ cho PQ/AVQ (sai số không độc lập theo toạ độ): ước lượng trực tiếp và đặt lên cùng đường z |
| AC11 | Luật theo query: dự báo recall từng query từ σ∂(q)/gap(q); AUROC nhận diện query khó |
| AC12 | Dùng luật để chọn B tối thiểu đạt recall mục tiêu (0.9, 0.95) mà không cần GT: sai số chọn |
| AC13 | Dùng luật để chọn κ không cần nhãn (proxy σ∂ trên Q_val không GT) vs chọn bằng r10_val |
| AC14 | Định lý tối ưu cơ sở: kiểm số học rằng cơ sở joint cực tiểu E_q[(q·e)²] trong các cơ sở trực giao (so ngẫu nhiên hoá cơ sở quanh nghiệm) |
| AC15 | Độ nhạy của cận theo ước lượng Σ_q từ log nhỏ (shrinkage) |
| AC16 | Rate-distortion: khoảng cách giữa joint SQ và cận Shannon của sai số điểm ở cùng rate |
| AC17 | Đường cong lợi ích dự báo (joint vs iso) từ phổ: công thức đóng vs thực trên 5 dataset |
| AC18 | Dự báo lợi ích của rerank theo σ∂: L cần thiết để đạt recall mục tiêu |
| AC19 | Kiểm luật trên dữ liệu tổng hợp AB14/AB15 (biết chính xác phân phối) |
| AC20 | Tổng hợp: bảng MAE, Spearman và cận cho phần lý thuyết của bài |

## AD. Hệ thống: kernel quét và recall–QPS (ưu tiên 3)

**Tiêu chí giữ:** ở cùng recall@10 sau rerank, QPS của joint+ ≥ 90% của IVF-PQ fast-scan (hoặc PQ LUT cài cùng cách) trên ≥ 4/5 dataset.
**Thử bác bỏ:** QPS < 90% ở cùng recall trên ≥ 2 dataset.
Ghi chú: dùng numba nếu import được trên Kaggle, nếu không thì numpy; mọi phương pháp dùng **cùng** công cụ để so công bằng; ghi phiên bản thư viện và số luồng.

| ID | Hướng |
|---|---|
| AD01 | Kernel quét mã 2/4 bit đóng gói (nibble) cho SQ, tích vô hướng với query float: QPS quét toàn bộ, 1 luồng |
| AD02 | Kernel LUT cho PQ 8 bit và 4 bit (cùng công cụ với AD01): QPS cùng byte |
| AD03 | Query lượng tử 8 bit × mã 4 bit (tích nguyên): QPS và mất recall |
| AD04 | LUT 4 bit cho SQ (fast-scan cho vô hướng, Z08 vòng 3) với kernel thật |
| AD05 | IVF(1024) + mã dư joint+ + rerank: đường recall@10–QPS theo nprobe |
| AD06 | IVF(1024) + PQ/AVQ dư + rerank, cùng công cụ: đường recall–QPS |
| AD07 | IVF(4096) như AD05/AD06 |
| AD08 | Pareto recall–QPS cùng byte (AD05 vs AD06) ở recall 0.9 và 0.95 |
| AD09 | Theo số luồng (1, 2, 4) |
| AD10 | Batch query (1, 32, 256) |
| AD11 | Độ trễ p50/p99 ở recall 0.9 |
| AD12 | Chi phí rerank: số vector float đọc/query theo phương pháp ở cùng recall |
| AD13 | Hai tầng: quét 1 bit joint → rerank mã 4 bit → float, so với một tầng cùng chi phí |
| AD14 | Thời gian xây chỉ mục (học cơ sở, mã hoá) theo n và d |
| AD15 | Bộ nhớ đầy đủ của pipeline IVF (id centroid, side info, codebook) |
| AD16 | Cập nhật: thêm 10% item mới mã bằng cơ sở cũ; recall theo thời gian |
| AD17 | Đổi query map (cơ sở joint) khi log mới đến, không mã hoá lại item: giới hạn của cách làm |
| AD18 | Bit-plane (1 bit/lần quét, dừng sớm) cho SQ: QPS ở recall cố định |
| AD19 | Kiểm tính đúng của kernel: điểm kernel = điểm numpy (sai số ≤ 1e-5) trên mọi dataset |
| AD20 | Tổng hợp: cấu hình khuyến nghị theo ngân sách byte và độ trễ |

## AE. Độ bền và mở rộng có điều kiện (ưu tiên 4–7, 9)

**Tiêu chí giữ (theo nhóm):** shrinkage không bao giờ thua iso quá 0.005 trên phần lệch và giữ ≥ 70% lợi ích; kênh exact có calibration thắng việc tiêu cùng bit vào mã trên ≥ 2 dataset; clip thích nghi xoá sàn msm mà không làm giảm r10 dataset khác quá 0.003; propensity mới có Spearman learn→test > 0.4.

| ID | Hướng |
|---|---|
| AE01 | Shrinkage Σ_q,λ = (1−λ)Σ_q + λΣ_x với λ chọn bằng quy tắc safe: cụm query bị giữ lại (drift) trên 5 dataset |
| AE02 | Như AE01 với log nhỏ (1k, 10k) |
| AE03 | Như AE01 với query in-modal (item làm query) |
| AE04 | Shrinkage trong joint+ đầy đủ (không chỉ cơ sở), cùng byte, drift |
| AE05 | Kênh exact ⟨m_q, x⟩ (float) + mã phần dư có calibration affine chọn trên val, cùng `bits_total` với joint+ |
| AE06 | Như AE05 với calibration tier_ls |
| AE07 | Kênh exact cho k thành phần chính đầu của query (k ∈ {1, 2, 4}) |
| AE08 | Clip theo phân vị thực nghiệm từng toạ độ (thay bảng Gauss) trong joint+ |
| AE09 | Companding (μ-law) theo toạ độ đuôi nặng |
| AE10 | D_i(b) thực nghiệm (thay mô hình Gauss) trong water-filling |
| AE11 | Giải mã tuyến tính MMSE gập vào query map (không tốn bộ nhớ) |
| AE12 | Dự báo chiều 0 bit từ chiều có bit (hồi quy tuyến tính, gập vào query map) |
| AE13 | Propensity có giám sát: hồi quy số lần được chọn trên đặc trưng item, fit nửa log, Spearman nửa kia |
| AE14 | Tier dùng propensity AE13 + sàn 2 bit, so với joint+ cùng byte, sau rerank 100 |
| AE15 | Cấp phát tham lam 4 mức (P03) chọn trên val, cùng byte |
| AE16 | Lượng tử query theo a_i (bit query tỉ lệ với tầm quan trọng toạ độ) |
| AE17 | Mã hoá nhiều query map cho nhiều phân phối query (đa tenant), item mã một lần |
| AE18 | Chọn κ theo từng nhóm toạ độ (2–4 nhóm theo a_i) trên val |
| AE19 | joint+ với hệ số 8 bit vs 4 bit vs 2 bit, cùng byte |
| AE20 | Tổng hợp: những mở rộng nào đáng đưa vào phương pháp cuối |

## Vòng lặp

Smoke cục bộ (50k item, deep và t2i) → wave đầy đủ (5 dataset; AA thêm seed 1–4). Kết quả vào `research_plan/RESULTS_R4.md`, findings, bài học. Sau vòng 4: **tạm dừng và báo cáo** (hết chu trình 4 vòng).
