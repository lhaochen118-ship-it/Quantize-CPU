# 100 hướng nghiên cứu, vòng 3 (sau vòng 1 và smoke vòng 2)

Mỗi hướng là một hàm trong `experiments/vector_search/sa_runs/dirs_<họ>.py`, họ **V, W, X, Y, Z** (mỗi họ 20 hướng, ID `V01`–`V20`, …), chạy bằng:

```bash
python -m experiments.vector_search.sa_runs.directions --data deep --dir V01 --seed 0
```

## Tự đánh giá trước vòng 3 (trung thực)

Nguồn: `research_plan/RESULTS_R1.md` (vòng 1, đủ dữ liệu) và smoke vòng 2 (50k item; `$SP/d2/smoke2_summary.md`, tóm tắt dưới đây).

**Điều đứng vững (ứng viên đóng góp chính):**
1. **Cơ sở truy vấn chung (`joint_qaware`) với phân bổ bit theo reverse water-filling** thắng ở cùng số bit trên mọi dataset thật đã thử: T2I 2 bit 0.509 so với rand 0.414; DBpedia 0.942 so với 0.886; MSMARCO (smoke) 0.706 so với iso 0.588. Thắng PQ, ext-RaBitQ-like, LVQ, SimHash ở cùng bit (H01, S03); CVaR10 gấp đôi (J07); ổn định khi bootstrap item và theo n.
2. **σ∂** dự báo recall ở mức cấu hình (Spearman ≥ 0.998 trên 462–504 cấu hình; proxy rẻ 0.987 so với MSE 0.76–0.90).
3. **Một hệ số theo vector (4 bit đủ)** tăng thêm ở dữ liệu đa phương thức (T2I joint 2 bit +0.039), gần 0 ở DBpedia.

**Điều không đứng vững / còn yếu:**
- Tier bit theo item (BTQ): chỉ có lợi khi số chiều thấp hoặc có modality gap (U02: +0.15 ở d=32, mất ở d đầy đủ trên DBpedia); thua uniform ở DBpedia mọi cấu hình; vỡ khi query drift (T01, D07). → **Không** là đóng góp chính; chỉ còn là phân tích "khi nào phân bổ theo item có ích".
- Baseline vòng 1 chưa trung thực: ScaNN-like (H05) sai hàm mất mát (song song theo vector con, cập nhật centroid bằng trung bình), OPQ-lite (H02) chỉ 4 vòng từ khởi tạo PCA cân bằng, PQ query-metric (H04) không chuẩn hoá Sq. Phản biện NeurIPS sẽ bác bỏ nếu không sửa.
- MSMARCO: joint ở κ=1 có **sàn lỗi** (RMSE không giảm từ 2 → 4 bit, rerank recall 0.906 so với iso 0.987) → giả định Gauss của bảng clip sai trên toạ độ e5; cần lượng tử hoá bền.
- Bộ dữ liệu: mới 3. Cần ≥ 5 và đa dạng: **Deep-1M** (ảnh, 96 chiều, log = phân phối item; `nhatlong1103/deep1m-ip-gt`) và **HotpotQA-bge-small** (QA, bộ mã hoá khác e5; đang mã hoá).
- Hệ thống: chưa đo tốc độ CPU thật, chưa có pipeline IVF đầu-cuối với rerank, chưa tính đủ bộ nhớ mọi side info.

## Giao thức (giữ nguyên)

- Q_cal = learn[:90k], Q_val = learn[90k:91k] (mọi lựa chọn), Q_test = test[:2000] (chỉ báo cáo); `oracle=1` = dùng nhãn test, chỉ là cận trên.
- Bộ nhớ tính đủ: mỗi float phụ 32 bit/item, id centroid IVF log2(nlist) bit/item, codebook PQ tính riêng (không chia cho n).
- Dữ liệu vòng 3: `t2i`, `dbp` (`--nitems 300000`), `msm`, `deep` (mới), `hpq` (mới, nếu sẵn sàng).
- Tiêu chí ý nghĩa: chênh < 0.008 recall@10 trên 2000 query không có ý nghĩa riêng lẻ (CI95 toàn độ rộng 0.012–0.017 ở T2I, 0.0075 ở DBpedia); báo CI bootstrap cặp khi kết luận.

## V. Baseline trung thực ở cùng số bit (độ tin cậy của đóng góp chính)

**Tiêu chí giữ:** joint (hoặc joint+) vẫn ≥ baseline tốt nhất được chọn trên Q_val ở 1 và 2 bit trên ≥ 4/5 dataset, sau khi baseline được cài đúng và tinh chỉnh công bằng.

| ID | Hướng |
|---|---|
| V01 | AVQ-PQ trung thực (ScaNN: |r|² + (η−1)⟨r,u⟩², u = x/‖x‖ toàn vector; gán bằng coordinate descent; cập nhật centroid bình phương tối thiểu), T ∈ {0.1,0.2,0.3,0.4} chọn trên Q_val, B = 1, 2 (256 centroid/không gian con) |
| V02 | AVQ-PQ: dữ liệu không trừ tâm (dạng MIPS gốc) vs trừ tâm + cộng lại ⟨q, μ⟩ |
| V03 | AVQ-PQ trong cơ sở joint (xoay vào toạ độ joint rồi AVQ) vs trong xoay ngẫu nhiên: query-aware có cộng thêm vào score-aware không? |
| V04 | OPQ đầy đủ (Ge et al., 10 vòng, khởi tạo ngẫu nhiên và PCA) vs OPQ-lite vòng 1 vs PQ; báo cả MSE và σ∂ để kiểm tra "OPQ giảm MSE nhưng tăng σ∂" |
| V05 | PQ theo metric query có chuẩn hoá: Sq_λ = (1−λ)Sq + λ·tr(Sq)/d·I, λ ∈ {0.03, 0.1, 0.3, 1} chọn trên Q_val (sửa H04 sụp trên DBpedia) |
| V06 | RaBitQ 1 bit đúng bài báo (dấu của vector dư chuẩn hoá đã xoay + bộ ước lượng không chệch ⟨ō,q⟩/⟨ō,o⟩) vs joint 1 bit vs joint 1 bit + hệ số |
| V07 | Extended-RaBitQ với hệ số tối ưu chính xác từng vector (tìm kiếm mịn 64 mức) ở B = 2, 3, 4 vs joint cùng B (+ hệ số) |
| V08 | LVQ ở chế độ bài báo (4 và 8 bit, min/max từng vector sau trừ tâm) vs iso/joint ở 4 và 8 bit |
| V09 | SQ chuẩn của faiss (min/max theo chiều, 4 và 8 bit) vs joint cùng bit |
| V10 | PQ chế độ fast-scan (16 centroid/không gian con: B = 1 ↔ 4 chiều, B = 2 ↔ 2 chiều) vs joint |
| V11 | Lượng tử hoá vô hướng dị hướng: mức của từng toạ độ joint học bằng mất mát ScaNN (trọng số η trên phần song song) vs mức Gauss |
| V12 | Hệ số theo vector tối ưu theo mất mát dị hướng (f = argmin |r|²+(η−1)⟨r,u⟩²) vs item_ls vs unbiased, cho joint và iso |
| V13 | AVQ-PQ trong toạ độ joint + hệ số: kết hợp tốt nhất của hai hướng vs từng thành phần |
| V14 | Bảng bộ nhớ đầy đủ: byte/vector (mã + norm + hệ số + id + codebook/n) vs recall@10, mọi phương pháp, mọi dataset (Pareto) |
| V15 | Độ sâu rerank L* cần để r10 sau rerank ≥ 0.95 / 0.99, theo phương pháp (thước đo thực tế) |
| V16 | Mã hoá query 8 / 4 bit (LUT) cho mọi phương pháp: thứ hạng phương pháp có giữ nguyên không? |
| V17 | Cỡ mẫu huấn luyện của AVQ/OPQ/PQ (10k / 50k / 200k): baseline có bị thiếu huấn luyện không? |
| V18 | Cỡ codebook PQ ở cùng bit (nbits 4/6/8, đổi số chiều/không gian con tương ứng): dùng đúng cấu hình PQ tốt nhất |
| V19 | ITQ + joint: xoay ITQ trong các khối cùng số bit của joint ở 1 bit (C09 chỉ thử xoay ngẫu nhiên) |
| V20 | Tổng kết: cấu hình tốt nhất (chọn trên Q_val) của mỗi họ baseline vs joint+, CI bootstrap cặp 2000 lần, ở 1/2/3 bit |

## W. Lượng tử hoá bền cho toạ độ không Gauss (sàn lỗi MSMARCO)

**Tiêu chí giữ:** xoá sàn lỗi msm (RMSE giảm đơn điệu theo B; rerank recall joint ≥ iso) mà không làm giảm recall trên các dataset khác quá 0.003.

| ID | Hướng |
|---|---|
| W01 | Chẩn đoán: skew, kurtosis, tỉ lệ vượt ngưỡng clip của từng toạ độ joint, theo dataset; toạ độ nào gây sàn lỗi |
| W02 | κ* theo B (lưới mịn 1–3) cho joint trên 5 dataset; κ* có phụ thuộc kurtosis không |
| W03 | Clip theo phân vị thực nghiệm từng toạ độ (q chọn trên Q_val) vs bảng Gauss |
| W04 | Mức Lloyd-Max thực nghiệm theo toạ độ trong cơ sở joint (B05 âm trên t2i/dbp; kiểm tra msm/hpq) |
| W05 | Companding: Gauss hoá từng toạ độ bằng CDF thực nghiệm rồi lượng tử đều (mức giải mã = trung bình có điều kiện) |
| W06 | κ theo toạ độ chọn bằng proxy σ∂ (không nhãn) vs κ* toàn cục |
| W07 | Toạ độ đuôi nặng: giữ chính xác r toạ độ kurtosis cao nhất (r = 1, 2, 4 float) vs mã hoá chúng |
| W08 | Phân bổ bit dùng độ méo thực nghiệm D_i(b) đo trên mẫu (b = 0..8, tham lam) vs công thức Gauss |
| W09 | Dự báo toạ độ 0 bit từ toạ độ đã mã hoá (hồi quy tuyến tính E[y₀ | ŷ]) – lợi ích giải mã miễn phí |
| W10 | Bộ giải mã MMSE tuyến tính chung (ma trận học trên mẫu) vs giải mã theo toạ độ |
| W11 | Gain theo chiều (E09) với lưới ridge mở rộng 1e-6..1e-2 (sửa biên lưới), 5 dataset |
| W12 | Tỉ lệ bit lẻ (C02 mixed-radix) trong cơ sở joint trên msm/deep/hpq |
| W13 | Dither trừ (subtractive dither) ở 1–2 bit: giảm chệch có giúp recall không |
| W14 | Xoay ngẫu nhiên trong khối cùng số bit sau joint (C07) trên msm (phá toạ độ đuôi nặng) |
| W15 | Ngưỡng 1 bit tối ưu theo toạ độ (median / trung bình có điều kiện) chỉ trên các toạ độ đúng 1 bit của joint (sửa thiết kế E08) |
| W16 | Joint trên dữ liệu chuẩn hoá L2 vs gốc (t2i không chuẩn hoá; msm/hpq/deep chuẩn hoá) |
| W17 | Trừ tâm nhận biết query: tâm = E[x] chiếu lên không gian query vs E[x] vs 0 |
| W18 | Phân tích sàn lỗi: tách RMSE thành phần clip vs phần hạt (granular) theo B, theo dataset |
| W19 | Joint+ = joint + κ*/clip phân vị (chọn trên Q_val) + gain theo chiều + hệ số 4 bit: phương pháp cuối cùng vs joint |
| W20 | Joint+ ở 1/1.5/2/3/4 bit, 5 dataset, CI bootstrap cặp so với joint và baseline tốt nhất |

## X. Độ bền của cơ sở joint khi phân phối query thay đổi

Đây là điểm yếu tiềm năng lớn nhất của phương pháp cần log query. **Tiêu chí giữ:** joint có co (shrinkage) không bao giờ thua iso quá 0.005 trên query lệch phân phối, và vẫn giữ ≥ 70% lợi ích trên query đúng phân phối.

| ID | Hướng |
|---|---|
| X01 | Cỡ log (100 … 90k) × co Ledoit-Wolf cho cơ sở joint, 5 dataset |
| X02 | Query drift: Sq học trên cụm query đã thấy (k-means 16, giữ lại 4), kiểm tra trên cụm chưa thấy; joint vs iso vs pca |
| X03 | Co Sq về Sx (prior items-as-queries) và về I: λ chọn trên Q_val; dưới drift X02 |
| X04 | Lệch theo độ dài query (msm/hpq: học trên query ngắn, kiểm tra trên query dài) |
| X05 | Kiểm tra căng: query dọn theo hướng trị riêng nhỏ nhất của Sq (vùng joint cấp ít bit) – mức tệ nhất |
| X06 | Hỗn hợp query: p·Q_test + (1−p)·items-as-queries, p ∈ {0, .25, .5, .75, 1} |
| X07 | Cơ sở cũ: Sq từ 10% log đầu vs toàn log; mã không mã hoá lại khi query đổi dần |
| X08 | Nhiễu query (T04 cho cơ sở joint thay vì tier) |
| X09 | Sq hạng thấp: top-r trị riêng + sàn đẳng hướng, r = 1, 4, 16, 64: bao nhiêu thông tin query là đủ |
| X10 | Chỉ dùng trung bình query (hạng 1 + đẳng hướng) – "joint rẻ" không cần log đầy đủ |
| X11 | Joint từ 1k query + co trên deep/hpq/msm |
| X12 | Deep (log = phân phối item): joint ≈ pca? Lợi ích joint khi query ≈ item |
| X13 | Dự báo lợi ích joint từ phổ (không nhãn): bất đẳng hướng của Sx^½SqSx^½ vs lợi ích đo được, qua 5 dataset |
| X14 | Lợi ích joint theo modality gap (cos(mean q, mean x), K03) qua 5 dataset |
| X15 | Leave-one-cluster-out cho cơ sở joint (16 cụm query): phân phối mức thay đổi recall, số cụm CI < 0 |
| X16 | Định tuyến OOD: phát hiện query lệch bằng Mahalanobis dưới Sq; tỉ lệ query bị lệch thật sự thua |
| X17 | Cơ sở minimax: (Sq + ρI) chọn ρ để tối đa recall tệ nhất trên các cụm query của Q_val |
| X18 | Log query lưu dạng mã 4 bit / 1 bit (không giữ query float): cơ sở joint học từ query đã lượng tử hoá vs từ query gốc |
| X19 | Ổn định cơ sở: góc giữa không gian con top-k của joint học từ hai nửa log rời nhau |
| X20 | Bảng tổng kết độ bền (X01–X17) |

## Y. Định luật σ∂ như lý thuyết thống nhất

**Tiêu chí giữ:** một đường cong z = σ∂/gap duy nhất dự báo recall của mọi họ mã (vô hướng, PQ, AVQ, OPQ, RaBitQ) trên 5 dataset với MAE < 0.02.

| ID | Hướng |
|---|---|
| Y01 | σ∂ cho họ PQ/AVQ/OPQ/RaBitQ: Spearman(σ∂, recall) trên mọi họ cùng lúc (thống nhất) |
| Y02 | Đường cong z = σ∂/gap duy nhất qua 5 dataset và mọi họ mã: MAE, sai số lớn nhất |
| Y03 | MSE vs σ∂ cho OPQ vs PQ (giải thích OPQ thua trên dbp) |
| Y04 | Tỉ lệ lỗi đồng pha (common-mode, A08) theo họ mã: vì sao MSE ≠ recall |
| Y05 | Dự báo đường recall theo B chỉ từ phổ (không quét dữ liệu) trên 5 dataset |
| Y06 | Phân bổ tối ưu dạng đóng (reverse water-filling liên tục) vs tham lam số nguyên vs mixed-radix: khoảng cách lý thuyết |
| Y07 | σ∂ không nhãn (N02) trên deep/hpq |
| Y08 | Recall sau rerank độ sâu L dự báo từ định luật (N05 đã sửa) trên 5 dataset |
| Y09 | Độ sâu rerank theo từng query từ định luật (N08 đã sửa) vs L cố định cùng trung bình |
| Y10 | Chọn cấu hình (họ, B, κ) dưới ngân sách bộ nhớ không dùng nhãn: regret so với chọn trên Q_val |
| Y11 | Định luật theo k (r1/r10/r100) trên 5 dataset |
| Y12 | Định luật theo n: recall ở cùng bit khi n tăng (gap co lại) – dự báo vs đo |
| Y13 | Định luật theo d: cắt PCA d' (G02) – dự báo vs đo |
| Y14 | Định luật dưới IVF (nprobe): σ∂ của mã dư |
| Y15 | Dự báo lợi ích hệ số theo vector từ định luật |
| Y16 | CI bootstrap của dự báo định luật (độ bất định) |
| Y17 | Định luật với nhiễu lượng tử hoá query (8/4 bit) |
| Y18 | Spearman σ∂–recall gộp 5 dataset (mở rộng A05) |
| Y19 | Định luật cho mã nhị phân 1 bit: hiệu chỉnh cho phân phối lỗi không Gauss (A07 skew) |
| Y20 | Tổng kết lý thuyết: bảng MAE theo họ × dataset |

## Z. Hệ thống CPU đầu-cuối

**Tiêu chí giữ:** joint+ trên mặt Pareto recall–QPS (hoặc recall–byte quét) ở ≥ 4/5 dataset khi tính đủ rerank.

| ID | Hướng |
|---|---|
| Z01 | IVF(1024) + mã dư joint + rerank: recall vs nprobe vs byte quét; so với IVF-PQ, IVF-AVQ |
| Z02 | IVF(4096) như Z01 (cỡ nlist) |
| Z03 | Thông lượng quét thật trên CPU (numba, nếu có trên Kaggle; nếu không: numpy int8): mã vô hướng 4/8 bit vs LUT PQ 4 bit; QPS đo trung thực |
| Z04 | Chi phí mã hoá (item/s) mọi phương pháp |
| Z05 | Bộ nhớ đầy đủ mọi phương pháp (V14 trên pipeline IVF) |
| Z06 | Pareto recall@10 sau rerank vs QPS (quét toàn bộ) |
| Z07 | Nhiều tầng: lọc joint 1 bit → joint 4 bit → float, so với một tầng cùng chi phí |
| Z08 | Mã hoá query thành LUT 4 bit cho mã vô hướng (fast-scan cho SQ) – mất mát recall |
| Z09 | Số lần đọc vector float khi rerank (mô hình chi phí đĩa) theo phương pháp |
| Z10 | (B, L) tối ưu dưới ngân sách độ trễ, theo dataset |
| Z11 | Batch query vs từng query: thông lượng |
| Z12 | Khởi tạo xây chỉ mục: thời gian học cơ sở joint (eigh) theo d |
| Z13 | Cập nhật chỉ mục: thêm 10% item mới mã hoá bằng cơ sở cũ |
| Z14 | Xoá/thay item: ảnh hưởng tới Sx (không đáng kể?) |
| Z15 | Độ nhạy theo số luồng CPU (1/2/4) |
| Z16 | IVF residual + hệ số theo vector (H08 + E03) |
| Z17 | Rerank bằng mã 8 bit thay vì float (bộ nhớ thấp) |
| Z18 | Hai mã: 1 bit để quét + 4 bit lưu ngoài để rerank vs 2 bit một mã |
| Z19 | Đo độ trễ p50/p99 cho cấu hình chọn |
| Z20 | Tổng kết hệ thống: cấu hình khuyến nghị theo ngân sách bộ nhớ |

## Vòng lặp

Smoke cục bộ (synth, gồm d lớn) → smoke Kaggle (50k item, 5 dataset) → wave đầy đủ. Kết quả vào `research_plan/RESULTS_R3.md`, findings, bài học.
