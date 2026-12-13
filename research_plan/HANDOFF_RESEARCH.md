# HANDOFF NGHIÊN CỨU: Selection-Aware Scalar Quantization cho MIPS (CPU-only, mục tiêu NeurIPS 2027)

> **Trạng thái hiện tại (13/12/2026 ~09:30 UTC):** đã chạy xong cả 4 vòng (100 hướng mỗi vòng); kết quả ở `research_plan/RESULTS_R1.md` … `RESULTS_R4.md`, tóm tắt vòng 4 ở `research_plan/HANDOFF_RESEARCH.md` §11. Vòng lặp **TẠM DỪNG** chờ người dùng chọn bước tiếp (đề xuất: HANDOFF_RESEARCH §11.5). Không còn phiên Kaggle nào chạy; orchestrator đã dừng (wave w1r kết thúc, ORCH_EXIT 0); tác vụ tự khởi động lại mỗi giờ đã tắt. Mảng npz theo query: dataset `nhatlong1103/qsa-perquery-npz`.


Ngày viết: 11/12/2026. Trạng thái: vòng 1 (A–J) và vòng 2 (K–U) đã chạy đủ trên dữ liệu thật; vòng 3 (V–Z) **đang chạy** (mới có smoke 50k item trên t2i và dbp trong repo).

Tài liệu này dành cho một phiên làm việc mới chưa từng thấy dự án. Đọc hết file này là hiểu toàn bộ nghiên cứu: câu hỏi, toán, mọi giả thuyết và trạng thái, dữ liệu, giao thức, kết quả dương và âm, các lỗi đã làm hỏng số liệu, lịch sử từng vòng, đánh giá trung thực về khả năng NeurIPS, và các hướng tiếp theo.

**Quy ước trích dẫn.** Mọi con số đều lấy từ một file trong repo, ghi trong ngoặc vuông:
- `[R1]` = `research_plan/RESULTS_R1.md`, `[R2]` = `research_plan/RESULTS_R2.md`, `[R3]`/`[R4]` = `RESULTS_R3.md`/`RESULTS_R4.md`;
- `[D1]` / `[D2]` / `[D3]` = `research_plan/DIRECTIONS_100.md` / `DIRECTIONS_R2.md` / `DIRECTIONS_R3.md`;
- `[MP §x]` = master plan PDF, mục x; nguồn markdown ở `research_plan/src/p*.md`;
- `[PF]` / `[NF]` = `positive_findings/findings_research.md` / `negative_findings/findings_research.md`;
- `[EF Qn]` = `experience_faults/experiences_code.md`, lỗi Qn;
- `[W1agg]` = `research_plan/results_data/wave1_aggregate.json`;
- `[R3s]` = `research_plan/results_data/r3smoke.md` (smoke vòng 3, **50k item**, seed 0);
- `[COORD]` = đánh giá của coordinator, được đưa vào nhiệm vụ viết handoff này. Các số này chưa có file kết quả trong repo; chúng nằm ở scratchpad của coordinator. (Audit lần 3: hai số Deep −0.026 và msm 0.783 → 0.933 nay đã có file, xem `[R3L]` và §9.)
- `[R3L]` = `research_plan/results_data/r3_local_smoke/*.json|md` (smoke cục bộ của helper vòng 3 trên container coordinator, **50k item, seed 0**; V/W/Y/Z chạy trên code **trước review**; tóm tắt ở §9.2).

**Ký hiệu.** r10 = recall@10 trên Q_test (2000 query). r10_val = recall@10 trên Q_val. rr100 hoặc r10_rerank100 = recall@10 sau khi rerank chính xác top-100 của mã. "u2" = uniform 2 bit, κ=1. B = số bit trên mỗi chiều. **[smoke 50k]** đánh dấu số đo trên tập con 50 000 item. Các số này cao hơn số đo trên toàn bộ item và không so trực tiếp được với số full.

---

## 0. Tóm tắt trong 15 dòng

1. **Luận đề.** Recall top-k của truy hồi lượng tử hoá phụ thuộc vào sai số điểm **tại biên top-k** và vào sự phụ thuộc giữa sai số và điểm số, chứ không phụ thuộc vào MSE trung bình. Vì vậy nên lượng tử hoá để chọn đúng top-k dưới phân phối query thật, thay vì để tái tạo vector.
2. **Đóng góp mạnh nhất (đứng vững).** Cơ sở truy vấn chung `joint_qaware` (W = Uᵀ Σ_q^{1/2}) cộng phân bổ bit reverse water-filling. Ở cùng số bit, nó thắng PQ, LVQ và ext-RaBitQ-like trên cả 3 dataset full (t2i, dbp, msm) [R2 S03].
3. **σ∂ (sai số biên)** xếp hạng cấu hình gần hoàn hảo: Spearman 0.998–0.9986 trên 462–504 cấu hình, so với MSE 0.955–0.963 [PF]. Tuy vậy, σ∂ **không** dự báo được recall tuyệt đối hay theo từng query, và không thay được việc chọn tham số trên Q_val [R1 A01, R2 N02/N10].
4. **RC-Clip (κ > 1)** mạnh trên dữ liệu tổng hợp (+0.16…+0.23) nhưng gần như không có lợi trên dữ liệu thật: dbp +0.004, t2i chỉ ở 1 bit [PF, NF, R1 J03].
5. **BTQ (tier bit theo item)** chỉ có điều kiện. Nó thắng code r10 trên t2i/msm với base iso, nhưng thua joint uniform trên dbp/msm, hỏng rerank, hỏng khi query drift, và làm thiệt nhóm query propensity thấp [R2]. Nút thắt là ước lượng propensity: Spearman learn→test chỉ ~0.3; với oracle propensity thì tier thắng cả dbp [R2 K01, P10].
6. **Rủi ro lớn nhất:** novelty (ScaNN/AVQ, codebook biết query, OPQ có trọng số); baseline chỉ xấp xỉ cho tới vòng 3. AVQ-PQ trung thực thắng joint thường trên Deep ở 2 bit (−0.0264 [−0.0418, −0.0100], smoke 50k, code W trước review) [R3L `w_out_deep50k.json` W20]; bản đã sửa cùng bộ nhớ: −0.0346 [R3L `w_out_deep50kc.json`]. Chưa có đường recall–QPS, chưa có kernel SIMD, mới chỉ có seed 0.
7. **Ước lượng cơ hội main track:** ~10–20% với hiện trạng, ~25–35% nếu kế hoạch vòng 4 thành công [COORD].

---

## 1. Câu hỏi nghiên cứu, luận đề trung tâm và khung toán học

### 1.1 Bối cảnh và ràng buộc

- Repo `Quantize-CPU` nhắm NeurIPS 2027 với ràng buộc **chỉ dùng CPU**. Môi trường gồm container agent 4 vCPU/15 GB và phiên CPU Kaggle (4 vCPU, ~30 GB RAM, ≤ 12 h, 5 phiên/tài khoản) [MP §1].
- Việc nặng (> 2 ô hoặc > 10 phút) phải đẩy lên Kaggle (CLAUDE.md).
- Trước P★ có ba hướng [MP §1]: B (biến đổi + cấp phát bit theo Σ_q, Σ_x cho quantizer có phép xoay), C (phân rã hao hụt c_Q của GPTQ) và A (đã dừng vì mất novelty).
- Phát hiện khởi đầu là dữ liệu E1 cũ trên T2I [MP §1]. Ở 1 bit, Spearman(−MSE, recall@10) qua 7 phương pháp chỉ **0.18**; ở 2 bit là 0.89; ở 3–4 bit là 1.00. `pca_qaware` có MSE thấp hơn `rand` 30% nhưng recall thấp hơn 26% (nguồn: `experiments/vector_search/results/e1b_t2i.json`).

### 1.2 Luận đề (P★, "Selection-Aware Quantization")

> Recall của truy hồi lượng tử hoá được quyết định bởi sai số **tại biên top-k** và bởi sự phụ thuộc sai số–điểm số (selection coupling), không phải bởi MSE. Do đó cần lượng tử hoá cho phép **chọn top-k dưới phân phối query thật**, không cho việc tái tạo. [MP §34, p0]

Ba nút điều khiển ban đầu là (i) clip theo recall (RC-Clip), (ii) bit theo item (BTQ) và (iii) biến đổi theo query (joint basis). Tên bài ứng viên: *"Beyond Average Distortion: Selection-Aware Quantization for Out-of-Distribution Vector Retrieval"*. Tên dự phòng, nếu chỉ trục chiều đứng được: *"Robust Two-Distribution Geometry for Fixed-Rate Vector Quantization"* [MP §56].

Sau ba vòng, phần đứng vững chủ yếu là trục chiều (joint basis + water-filling) và σ∂ như một chỉ báo xếp hạng. Trục clip và trục item yếu hoặc có điều kiện (xem §2, §6).

### 1.3 Ký hiệu và sai số điểm [MP §18.1]

- Database X = {x_j} ⊂ ℝ^d. Query q ~ P_q với trung bình q̄ và moment Σ_q; không giả định P_q = P_x.
- Điểm s_j = ⟨q, x_j⟩, điểm ước lượng ŝ_j = s_j + e_j. Ngưỡng τ_k(q) là điểm thứ k.
- Mô hình sai số chéo (hướng B) [MP §6]: E_q Var[⟨q,x⟩ − ⟨q,x̂⟩] ≈ Σ_i a_i s_i δ(b_i), với a_i = (A⁻ᵀΣ_qA⁻¹)_ii và s_i = (AΣ_xAᵀ)_ii.
- Ở rate cao (Hadamard): Π a_i s_i ≥ det Σ_x · det Σ_q, với đẳng thức khi A chéo hoá đồng thời. Water-filling được thêm ½log₂(AM/GM) bit. Đây là kết quả kinh điển, **không phải đóng góp mới** [MP §6].
- Preconditioner đẳng hướng: min_G tr(GΣ_x)·tr(G⁻¹Σ_q) = (Σ√μ_i)², đạt tại G = Σ_x⁻¹ # Σ_q (công thức Alberti). Kết quả này **đã có** trong Matrix 2611.40712 và WUSH 2512.00956 [MP §6, §8].

### 1.4 Định luật biên σ∂ [MP §12.2, §18.2]

- Hồi quy cục bộ sai số theo điểm quanh τ_k: e ≈ α + β(s − τ_k) + ε, với σ∂² = Var[ε | s ≈ τ_k].
- Thành phần α không đổi thứ hạng. Thành phần β nhân thang điểm với (1+β).
- Từ đó σ̃ = σ∂/|1+β| và recall@k ≈ R_hom(σ̃), với R_hom(σ) là recall khi cộng nhiễu Gauss i.i.d. độ lệch σ lên mọi item trên cùng (q, X).
- Ở chế độ nhiễu nhỏ: 1 − recall@k ≈ c·ρ_τ·σ̃/k, với ρ_τ là mật độ điểm tại τ.
- Giả định: A1 (mật độ điểm gần τ xấp xỉ hằng), A2 (ε | s ~ Gauss), A3 (k ≪ n).
- **Định nghĩa trong code** (`qvs/sa.py::boundary_sigma`): trên top-nfit = 200 item chính xác của mỗi query, fit e = a + β s; σ∂ là độ lệch chuẩn phần dư trên top-50, chia cho (1+β). σ∂ được đo trên top-300 chính xác của test[:nana].
- **Mệnh đề 1 (bất biến affine, tầm thường):** nếu ŝ = a(q) + b(q)s + ε với b > 0, thì recall của ŝ bằng recall của s + ε/b.
- **Mệnh đề 2 (cận σ∂) chưa được chứng minh.** Quy tắc trung thực: không đưa vào bài nếu chưa có chứng minh được kiểm tra độc lập [MP §18.6].
- **Cận tổng quát của V1.0 (Cantelli, Markov, union)** đúng với mọi phân phối nhưng lỏng. Đề xuất là dùng cận làm kết quả có thể chứng minh, còn σ∂ làm dự báo thực nghiệm [MP §50.2].
- **Phản ví dụ k=1** [MP §50.2]. Điểm thật là (1.00, 0.99, 0). Phương pháp A ước lượng (0.994, 0.996, 0): MSE = 2.4e-5 nhưng đảo top-1. Phương pháp B cộng 0.1 cho mọi điểm: MSE = 0.01 nhưng thứ hạng đúng.
- **Dạng luật vòng 3** (docstring `dirs_y.py`):
  - dạng đóng không tham số: P(item j của top-k thật sống sót) = Φ((s_j − τ)/(√2σ)), với τ là điểm giữa hạng L và L+1;
  - đường cong phổ quát: r = 1/(1 + exp(a + b log z)), z = median_q σ∂ / (s_10 − s_20).

### 1.5 Cơ sở joint_qaware và phân bổ reverse water-filling

Theo `qvs/methods.py::joint_basis` và `build("joint_qaware")`:
- W = Uᵀ Σ_q^{1/2}, trong đó U là vector riêng của Σ_q^{1/2} Σ_x Σ_q^{1/2}. W không trực giao (đây là cơ sở LeanVec-Sphering). Các hàng được sắp theo μ_i giảm dần.
- Các tính chất: W Σ_x Wᵀ = diag(s), W⁻ᵀ Σ_q W⁻¹ = diag(a), a_i s_i = μ_i = eig(Σ_q^{1/2} Σ_x Σ_q^{1/2}).
- Query được ánh xạ bằng W⁻ᵀq (`Encoder.qmap`).
- Bit được phân bổ bằng `allocate_bits(a·s, total = B·d, deltas, bmax=8)`, tức reverse water-filling rời rạc trên μ_i. Cách này cho phép chiều 0 bit (C08 cho thấy điều đó quyết định ở 1 bit).
- Trong các khối chiều cùng số bit có một phép xoay ngẫu nhiên (`block_rotate=True`).
- Trong toạ độ joint, metric của query ≈ đơn vị (a_i ≈ 1). Hệ quả: lỗi bình phương toạ độ = lỗi bình phương điểm kỳ vọng [docstring `dirs_w.py`]. Cũng vì vậy, quét số mũ γ của a^γ·s trong cơ sở joint là núm chết [EF Q13].
- Với data, Σ_x là hiệp phương sai đã trừ tâm; Σ_q là moment bậc hai **không trừ tâm** của query, ước lượng từ Q_cal = learn[:90k].
- Các phương pháp so sánh khác:
  - `rand`: xoay Haar, bit đều;
  - `iso_identity`: kiểu RaBitQ/TurboQuant, xoay + lượng tử đẳng hướng theo thang từng vector, có 1 float norm/vector;
  - `iso_whiten`: tiền xử lý Σ_q^{1/2};
  - `iso_geomean`: G = Σ_x⁻¹ # Σ_q. Có lỗi `inv(Sx)` trước khi chặn sàn; bản `iso_geomean_ridge` đã sửa [MP §49.3];
  - `pca_recon`: kiểu SAQ, w = s;
  - `pca_qaware`;
  - `joint_bnd`: trọng số chiều theo biên, tương tự Pair-DP.
- **joint+ (vòng 3)** = joint + clip chọn trên Q_val (κ* hoặc clip theo phân vị) + gain theo chiều (ridge) + hệ số theo vector 4 bit [D3 W19; docstring `dirs_z.py`].

### 1.6 RC-Clip κ [MP §12.3, §18.3; `qvs/sa.py::scaled`]

- Encoder dùng bảng clip Gauss tối ưu MSE (α_b·σ_i, cache ở `sa_runs/clip_table.json`). RC-Clip nhân mọi phạm vi clip với κ; κ=1 trùng code cũ từng bit.
- Lập luận: clip cắt các toạ độ lớn, mà chúng tập trung ở item điểm cao. Clip vì thế co điểm cao lại, tạo corr(s,e) < 0 và β < 0. Dự đoán [TP] là κ* > 1, và κ* tăng khi query càng OOD và k càng nhỏ.
- Bằng chứng Level 1 (`sim1b`, rand): ở 3 bit, κ=1 cho 0.322 và κ=2 cho 0.622; ở 4 bit là 0.440 → 0.792, trong khi MSE tăng 2–2.4×.
- Kết quả trên dữ liệu thật: xem §2 (H★3/H★4) và §4.

### 1.7 BTQ: tier bit theo item [MP §18.4; `sa_runs/btq.py`; `qvs/sa.py`]

- Propensity giải tích: với q ~ N(q̄, Σ_q) thì s_j ~ N(m_j, r_j²), m_j = q̄ᵀx_j, r_j² = x_jᵀΣ_q x_j, và π_j = Φ̄((τ − m_j)/r_j). Có một biến thể w_j theo mật độ biên.
- Propensity thực nghiệm (`empirical_propensity`): số lần item nằm trong top-kp (mặc định kp=100) của các query hiệu chuẩn.
- Bài toán liên tục: min Σ w_j‖x_j‖²_{Σq} 2^{−2b_j} với trung bình b cố định. Lời giải là b_j = B + ½log₂(ν_j/GM(ν)). Lợi ích ≈ ½log₂(AM(ν)/GM(ν)), một cận theo proxy chứ không theo recall.
- Thực thi: kế hoạch tier (lo, hi, f) chọn trên Q_val, ví dụ (1,3,.5) nghĩa là 50% item ở 3 bit, còn lại 1 bit (2 bit trung bình). Mỗi mức bit có encoder riêng. Điểm của từng tier được xếp hạng riêng rồi gộp.
- Việc gộp gặp **lệch thang điểm giữa các tier**: điểm 1 bit bị co, độ dốc iso 1 bit chỉ 0.64–0.88 [R2 M02]. Vì thế cần calibration.

### 1.8 Các chế độ calibration (`sa_runs/dirs_m.py::CTiers`)

Hệ số f nhân lên mã đã giải mã của từng item, với ip = ⟨y, ŷ⟩, n2 = ‖ŷ‖², y2 = ‖y‖² (y là vector đã biến đổi, ŷ là bản giải mã):
- `none`: f = 1.
- `tier_ls`: một hệ số mỗi tier, Σip / Σn2 (bình phương tối thiểu).
- `tier_unbiased`: một hệ số mỗi tier, Σy2 / Σip.
- `item_ls`: mỗi item một float, ip/n2.
- `item_unbiased`: mỗi item một float, y2/ip (kiểu RaBitQ).
- `affine`: mỗi tier fit s ≈ a·ŝ + c, hồi quy trên cặp (query hiệu chuẩn, top-L ứng viên của tier). Chỉ dùng Q_cal[:2000], không dùng nhãn val/test.
- `val`: chọn trong {none, tier_ls, item_ls, item_unbiased, affine} theo r10 trên Q_val. Lựa chọn được ghi ở dòng `diag=cal_choice`.
- `val0`: chọn trong {none, tier_ls, affine}, tức không có float theo item. Dùng cho các so sánh cùng bộ nhớ (Q03, R02).
- tier_ls ≈ none ở κ=1: núm này không bao giờ khớp ở κ=1, chỉ có tác dụng ở κ=2 (M05). Đây không phải lỗi [R2 resolution #6].

### 1.9 Kế toán bộ nhớ

- Mỗi float phụ tính 32 bit/item: 0.16 bpd trên t2i (d=200), 0.0208 trên dbp (d=1536), 0.0833 trên msm (d=384) [R2]. Hệ số lượng tử hoá còn 4 bit không mất gì (Q06), nên chi phí phụ giảm 8×.
- Id centroid IVF tốn log2(nlist) bit/item. Codebook PQ, ma trận xoay, trung bình và bảng clip là hằng (`global_floats`, `const_bytes`): ghi riêng và chia đều cho n trong `bits_total` [D3 giao thức; docstring `dirs_v.py`].
- "Cùng byte" nghĩa là cùng `bits_item`. joint@eq được dựng lại ở `bits_item` của baseline bằng phân bổ bit lẻ. joint+@eq = mã joint `bits_item − 8` bit + hệ số unbiased 8 bit (`dirs_v.py`).
- Lỗi đã từng mắc: nhánh "cùng bộ nhớ" không cùng bộ nhớ [EF Q20]. Từ đó, mọi nhánh phải ghi `bits_total` gồm cả side info và so sánh với cùng quyền chọn calibration.
- **Còn mở:** W19/W20 so joint+ với joint có chênh 4 bit bộ nhớ (joint+ 204 bit so với joint 200 bit ở t2i 1 bit [R3s W20]); đang được sửa [COORD (j)].

---

## 2. Mọi giả thuyết và trạng thái

Ký hiệu trạng thái: **CONFIRMED** / **REFUTED** / **CONDITIONAL** (đúng trong một số điều kiện) / **CONFOUNDED** (thiết kế lẫn yếu tố) / **UNTESTED** / **RUNNING** (vòng 3 đang chạy).

### 2.1 Phát hiện Level 1 của master plan (dữ liệu tổng hợp, n=100k, d=64, 1 seed)

| ID | Phát biểu | Trạng thái | Bằng chứng và lập luận |
|---|---|---|---|
| I1 | Tổn thất recall chủ yếu do coupling, không do mức hay hình dạng sai số (hoán vị) | **CONFIRMED trên synth; CONDITIONAL trên dữ liệu thật** | Synth: rand 3 bit r_perm 0.810 so với r_act 0.322 [MP §12.1]. Thật, tính từ [W1agg] (decomposition, κ=1): t2i 2 bit r_perm − r_act ≈ +0.05…+0.06 cho joint_qaware/joint_bnd/pca_qaware, +0.02…0.03 cho rand, ≤ +0.02 cho iso; t2i 3 bit ≤ +0.03 mọi phương pháp; dbp 2 bit −0.025…+0.024. Coupling trên dữ liệu thật nhỏ hơn synth cỡ 10 lần |
| I2 | σ∂ dự báo recall tốt hơn MSE | **CONFIRMED (xếp hạng); REFUTED (giá trị tuyệt đối, theo query)** | Synth Spearman 0.986 so với MSE 0.674, chệch −0.067 [MP §12.2]; thật xem H★2, A01, N01 |
| I3 | Coupling chủ yếu do clip; clip tối ưu MSE sai cho recall | **CONFIRMED synth; REFUTED phần lớn trên dữ liệu thật** | Synth ×1.9 recall ở 3 bit. Thật: κ* = 1 ở t2i B ≥ 2; dbp chỉ +0.004 [R1 J03]; iso không bao giờ được lợi [NF] |
| I4 | Bit theo item thắng lượng tử đều (2 bit theo item > 3 bit đều) | **CONFIRMED synth; CONDITIONAL trên dữ liệu thật** | sim5b: π giải tích 0.759 so với đều 2 bit 0.364 và 3 bit 0.575 [MP §12.4b]. Thật: xem H★5, D/K/M/T |
| I5-T1/T2 | Fidelity/geomean và Hadamard đúng | **CONFIRMED (đã biết, không phải novelty)** | Kiểm số 1.000000 [MP §12.5] |
| I5-T3 | Đồng nhất phương sai sai số giảm dương tính giả (Jensen) | **REFUTED (L1)** | Dương tính giả 11 186 → 5 329, ngược dự đoán [MP §12.5] |
| I-26 | Dither trừ giúp recall | **REFUTED (L1)**; W13 vòng 3 **RUNNING** | Chênh ≤ 0.035 ở B ≥ 2 [MP §12.3] |
| Pair-DP (V1.0) | Trọng số biên theo **chiều** thắng DP toàn cục | **REFUTED** | Pilot V1.0 0.5232 so với 0.5244 [MP §49.2]; `joint_bnd` 0.794 so với 0.792 (B=2), 0.844 so với 0.842 (B=3) [NF w1s] |

### 2.2 Ngân hàng giả thuyết H★1–H32 của master plan [MP §14]

| ID | Giả thuyết (tóm tắt) | Trạng thái | Bằng chứng |
|---|---|---|---|
| H★1 | T2I thật: r_perm − r_act ≥ 0.05 ở 2–3 bit cho ≥ 4/7 phương pháp | **REFUTED như phát biểu** | [W1agg] (tôi tính, κ=1, seed 0/1): ở t2i 2 bit, chỉ 3–4 trên 9 phương pháp (joint_qaware 0.050/0.056, joint_bnd 0.055/0.061, pca_qaware 0.054, pca_recon 0.042/0.056) đạt ≥ 0.05; ở 3 bit không phương pháp nào |
| H★2 | Spearman(σ∂, recall) ≥ 0.9 và lớn hơn MSE ≥ 0.2 trên mỗi dataset thật | **CONDITIONAL** | Vế 1 đúng: dbp 0.9986 (469 cấu hình), t2i 0.9982 (504). Vế 2 sai trên toàn bộ cấu hình: MSE 0.956/0.963, chênh chỉ ~0.04 [W1agg predictors; PF]. Với proxy rẻ, chênh 0.09–0.23 (A05: σ∂ 0.9865/0.9869, MSE 0.900/0.756) [R1] |
| H★3 | Mở rộng clip tăng r10 ≥ 0.05 ở 3 bit cho rand trên T2I | **REFUTED** | t2i κ* = 1 ở B ≥ 2 [PF]; dbp: RC-Clip không giúp rand [NF] |
| H★4 | κ* > 1 trên mọi dataset thật, mọi B ≥ 2 | **REFUTED** | t2i κ* = 1 (B ≥ 2) với 18/20 seed-cases [R1 J03] |
| H★5 | BTQ với π giải tích ở 2 bit ≥ đều 3 bit trên ≥ 2 dataset | **REFUTED** | π giải tích thua uniform (t2i joint 2 bit 0.452 so với 0.506) [PF]; D04/R04: ≤ uniform [R1, R2] |
| H★6 | Dữ liệu chuẩn đơn vị: π giải tích > sắp theo chuẩn ≥ 0.03 | **CONFIRMED L1**; trên dữ liệu thật norm không mang thông tin | sim5b 0.759 so với 0.232; K02: norm phủ ≈ ngẫu nhiên (.0512) [R2] |
| H7 | π giải tích ≥ π thực nghiệm khi log nhỏ | **REFUTED** | Analytic coverage .07–.09 so với empirical .11–.23 (K02); D04, R04 < uniform [R1, R2] |
| H8 | BTQ và joint basis cộng dồn (≥ 80%) | **CONDITIONAL (chỉ t2i)** | I03 t2i: basis +0.095, tiers +0.10 trên joint; dbp: tiers −0.05…−0.21 [R1]; S02: tiers chỉ giúp joint trên t2i [R2] |
| H9 | Dự báo σ∂ khớp ±0.05 sau hiệu chỉnh EVT | **UNTESTED** (EVT); dạng hiệu chỉnh theo query: N05 MAE .0396 t2i | [R2] |
| H10 | RC-Clip giữ lợi ích với RaBitQ/E-RaBitQ chính thức | **UNTESTED/không áp dụng** | V06/V07 cài RaBitQ như bài báo (không có clip) [R3s] |
| H11 | Lợi ích BTQ giảm khi d tăng | **CONFIRMED (U02)** | iso dbp: r32 +.2301, r64 +.142, r128 +.0039 [R2] |
| H12 | Hub trùng π cao (Jaccard ≥ 0.5) | **UNTESTED như phát biểu**; K03: hubness không dự báo lợi ích tier | [R2] |
| H13 | σ∂ trên 1% dữ liệu chọn đúng phương pháp tốt nhất | **CONDITIONAL** | A05 rank 0.987; A06 regret ≈ val recall (không tốt hơn) [R1]; N10: công thức GT-free có regret tới .0175 so với val ≤ .0019 [R2] |
| H14 | Recall p10 dưới BTQ tăng ít nhất bằng trung bình | **CONDITIONAL** | K08: CVaR10 t2i .1035 → .179, nhưng nhóm thấp thua −.384; T07 CI < 0 trên cả 3 dataset [R2] |
| H15 | Rerank budget từ σ∂ đạt 0.95 với k' nhỏ hơn ≥ 20% | **REFUTED phần lớn** | F02 −0.016…−0.024 ở L=20; N08 chỉ dương trên msm (+.011/+.0165) [R1, R2]; Y09 **RUNNING** |
| H16 | Trên ID (dbp), lợi ích clip nhỏ hơn OOD | **REFUTED (ngược)** | dbp (ID) có lợi nhỏ, t2i (OOD) không [R1 J01/J03] |
| H17 | corr(s,e) thật âm, tỉ lệ với clip fraction của item top | **CONFIRMED vế 1**; vế 2 UNTESTED | Ở κ=1, corr_se_top100 âm ở mọi hàng (139/139): t2i −0.021…−0.359, dbp −0.067…−0.785, càng âm khi B càng nhỏ [W1agg, audit lần 3 tính lại; số cũ "−0.05 đến −0.51" sai]. Ở κ ≥ 2 có nhiều hàng dương (321/973 hàng toàn bảng), khớp cơ chế "clip tạo coupling âm" |
| H18–H20 | σ∂ cho LM head; clip tail-preserving cho weight; KV-BTQ | **UNTESTED** (nhánh LLM chưa mở) | — |
| H21–H23 | GPTQ < RTN lặp lại; biến mất khi calib trùng miền; c_Q ở 2 bit | **UNTESTED trong dòng này** (thuộc hướng C) | F-C05: Haar GPTQ4 22.27 tốt hơn RTN4 25.69 [MP §49.1] |
| H24 | Lợi ích recall-clip chuyển sang IVF end-to-end | **RUNNING** (Z01/Z02) | — |
| H25 | Chi phí lưu trữ tier ≤ 3% | **UNTESTED** (S07 đo trên scan float16, không đại diện) | [R2 S07] |
| H26 | σ∂ đúng với k ∈ {1,10,100} | **CONDITIONAL** | A04: r1 bị dự báo cao tới 0.03 [R1]; Y11 **RUNNING** |
| H27 | Lượng tử hoá query cũng tuân σ∂ | **RUNNING** (Y17); E01: query 8 bit miễn phí | [R1] |
| H28 | iso_geomean thắng 1 bit do coupling thấp | **UNTESTED**; F-B01: không thắng khi trừ 0.16 bpd [MP §49.1] | — |
| H29 | Trên query ID, joint không thua pca_recon | **CONFIRMED** | dbp joint 0.9422 ≥ pca 0.9404 [R1]; X20 dbp smoke: joint − pca_recon +0.0123 [0.0086, 0.0159] **[smoke 50k]** [R3s] |
| H30 | Hiệu chỉnh β theo query cải thiện ≥ 0.01 | **UNTESTED như phát biểu** (gần nhất: hệ số theo vector E02/E03) | — |
| H31 | π giải tích chịu được Σ_q từ 1k query | **CONDITIONAL**: cơ sở joint từ 1k query mất 0.027–0.032, có co Ledoit-Wolf thì gần như hết | C03/C04 [R1] |
| H32 | Phân rã hoán vị cùng kết luận ở k=100 | **UNTESTED** | — |

### 2.3 Giả thuyết hợp nhất (Phần VII) [MP §52]

| ID | Phát biểu | Trạng thái |
|---|---|---|
| HU1 | Lợi ích trọng số biên trên một trục tỉ lệ với log(AM/GM) dọc trục đó (chiều thấp; clip và item cao) | **UNTESTED trực tiếp.** Trục chiều null (joint_bnd); trục clip yếu trên dữ liệu thật, trái với dự đoán "cao" |
| HU2 | Cận Cantelli/union đúng nhưng lỏng; σ∂ chặt hơn ≥ 2× | **UNTESTED/chưa báo cáo.** `core_sweep` có X7.2 (union bounds) nhưng chưa có bảng tổng hợp trong repo |
| HU3 | Với κ ≥ 1.5, dither trừ cho chứng chỉ mà không mất recall | **UNTESTED** (W13 RUNNING chỉ đo recall) |
| HU4 | GPTQ4 < RTN4 chỉ khi không xoay | **UNTESTED** (hướng C) |

### 2.4 Cổng wave 1 (D-U1) [PIPELINE §3]

| Cổng | Tiêu chí | Kết quả |
|---|---|---|
| G0 | κ=1 tái lập E1 (≤ 0.005) | Đã qua. Có unit test "κ=1 trùng bit-for-bit code cũ" (`sa_runs/tests/test_sa.py`) [PIPELINE §2] |
| G★1 RC-Clip | κ* chọn trên val cải thiện ≥ 0.01, CI > 0, ở ≥ 2/3 cấu hình B ≤ 3 | **FAIL trên dữ liệu thật.** dbp joint +0.011 (B=1), +0.0055 (B=2), +0.002 (B=3); t2i chỉ B=1 (+0.020/+0.021) [PF] |
| σ∂ | Spearman(σ∂) > Spearman(MSE) trên cả 2 dataset thật | **PASS** (0.9986 > 0.955; 0.998 > 0.963) |
| BTQ-item | Propensity giải tích thắng uniform và random/norm | **FAIL.** Giải tích thua; thực nghiệm thắng chỉ trên t2i [PF, NF] |

### 2.5 Giả thuyết vòng 1 (A–J): tiêu chí giữ và kết quả [D1, R1]

| Họ | Câu hỏi / tiêu chí giữ | Kết quả |
|---|---|---|
| A | σ∂ là định luật theo query? Giữ nếu MAE theo query < 0.05 và đường z trùng nhau | **REFUTED theo query** (MAE_q t2i 0.11–0.14). **CONFIRMED ở mức tổng hợp** (A03 Spearman −0.9955/−0.9910; A05 0.987) |
| B | Clip tinh hơn κ chung thắng với CI > 0 trên ≥ 2 dataset | **REFUTED** (B01, B04–B07, B10 đều ≤ nhiễu; B02/B03 MISSING) |
| C | Phân bổ/basis: Δ ≥ 0.005 CI > 0 hoặc cần ≤ 1k query | **CONFIRMED:** C04 (shrinkage), C08 (chiều 0 bit). **Yếu:** C02 (< 0.008). **REFUTED:** C06, C07, C09, C10. **MIXED:** C01, C05 |
| D | BTQ thế hệ 2: ≥ 90% lợi ích của emp với ≤ 10% chi phí, hoặc chịu drift | **REFUTED** (D02, D04–D07, D09, D10); **MIXED** (D01, D03, D08: t2i thắng, dbp thua) |
| E | Bộ ước lượng thắng ở cùng byte | **CONFIRMED:** E02 (iso + 1 float), E09 (gain theo chiều). **MIXED:** E03. **REFUTED:** E05–E08, E10 |
| F | Lợi ích còn ≥ 50% sau rerank hoặc giảm L ≥ 2× | **CONFIRMED trên t2i** (F01: joint L=50 ≈ rand L=100). Rerank rẻ thua (F06, F10). dbp bão hoà |
| G | Phạm vi hiệu lực | G02: lợi ích joint cần đủ chiều (dbp 32 chiều iso thắng); G01: gap không đổi theo n |
| H | Baseline ở cùng bit | H01, H06, H07, H10: joint thắng. **Nhưng** H02/H04/H05 bị nghi cài sai và được làm lại ở vòng 3 (V) |
| I | Stack thắng thành phần tốt nhất | **MIXED:** t2i thắng, dbp thua |
| J | Phương pháp luận | J04 nhiễu; J05 cold start ổn; J08: 100–200 query val đủ chọn κ |

### 2.6 Giả thuyết vòng 2 (K–U) [D2, R2]

| Họ | Giả thuyết / tiêu chí giữ | Trạng thái |
|---|---|---|
| K | Một đại lượng không nhãn (Gini, skew N10, split-half) xếp đúng lợi ích tier giữa 3 dataset | **REFUTED.** Không đại lượng nào tái tạo thứ tự t2i > msm > dbp. K05 (quy tắc an toàn) **KEEP** |
| L | Luật gộp khôi phục rerank ≥ uniform mà không mất code recall | **REFUTED** (uniform thắng ở L ≥ 200 mọi nơi) |
| M | Calibration không float đạt ≥ 80% lợi ích item_unbiased | **CONFIRMED trên dbp iso** (tier_unb 97%, affine 95%). Tier có calib vẫn thua uniform với base joint trên dbp/msm |
| N | Công thức không GT có MAE < 0.03 và regret ≤ val | **REFUTED** (N02, N03, N10). N05 theo query là chẩn đoán dùng được |
| P | Một điểm số thắng propensity thô (CI > 0) trên ≥ 2 dataset | **REFUTED / NULL** (P01, P02, P04, P09). P05 kNN cold start **KEEP**. P03 greedy 4 mức: follow-up |
| Q | Side info thắng việc tiêu cùng bit vào mã (Q03) trên ≥ 2 dataset | **MIXED.** Hệ số thắng t2i joint và dbp iso2, thua lớn trên msm joint (nay giải thích bởi sàn clip). Q06 (4 bit đủ) **KEEP** |
| R | Kênh exact ⟨m_q,x⟩ thắng 32 bit mã và cộng dồn với tier | **CONFOUNDED.** Chạy với cal=none nên lẫn với lệch thang 1 bit [R2 resolution #5]; chưa được thử đúng cách |
| S | Stack v2 chọn trên val thắng uniform tốt nhất CI > 0 trên ≥ 2/3 dataset | **REFUTED** (chỉ t2i: +.08 [.0699, .0905]) |
| T | Không cụm nào mất recall có ý nghĩa với tier đã calib | **REFUTED** (T01, T07 CI < 0 trên cả 3 dataset) |
| U | Phạm vi theo n, d, B, k | U02: tier thắng ở d thấp mọi dataset; U05: lợi ích giảm theo B |

### 2.7 Giả thuyết vòng 3 (V–Z), tất cả **RUNNING** [D3]

| Họ | Tiêu chí giữ (đặt trước khi chạy) | Tín hiệu smoke hiện có |
|---|---|---|
| V | joint/joint+ ≥ baseline tốt nhất (chọn trên Q_val) ở 1 và 2 bit trên ≥ 4/5 dataset, với baseline cài đúng | **Đã có phản ví dụ:** AVQ-PQ trung thực thắng joint thường trên Deep 2 bit (−0.0264 [−0.0418, −0.0100], smoke 50k) [R3L `w_out_deep50k.json` W20; xem §9.2]; t2i 1 bit joint − avq_pq = −0.0181 [−0.027, −0.009] **[smoke 50k]** [R3s W20]. joint+ vẫn thắng AVQ trên t2i |
| W | Xoá sàn lỗi msm (RMSE giảm đơn điệu theo B; rerank joint ≥ iso) mà không hại dataset khác quá 0.003 | msm κ chọn trên val: r10 4 bit 0.783 → 0.933 **[smoke 50k]** [PF] |
| X | joint+shrink không bao giờ thua iso quá 0.005 trên query lệch, và giữ ≥ 70% lợi ích in-distribution | dbp smoke: joint − iso +0.083 (test), +0.068 (items-as-queries), +0.102 (stress) ở 1 bit **[smoke 50k]** [R3s X20]. **t2i smoke fail keep-rule** (keep_pass 0 ở 1 và 2 bit): items-as-queries joint − iso −0.0884 ở 1 bit, xem §4.4. Đã sửa lỗi dấu của keep-rule [EF Q22] |
| Y | Một đường z = σ∂/gap dự báo recall mọi họ mã, 5 dataset, MAE < 0.02 | Chưa có kết luận. Luật dạng đóng vẫn dự báo cao về mức (t2i smoke: rand 2 bit pred0 0.68 so với thực 0.56) [R3s Y20] |
| Z | joint+ trên mặt Pareto recall–QPS ở ≥ 4/5 dataset khi tính đủ rerank | Chỉ có kernel numpy proxy, không có SIMD; Z20 t2i smoke: joint+ 2 bit − PQ 2 bit +0.0631 [0.0551, 0.0702] r10 **[smoke 50k]** [R3s] |

---

## 3. Dữ liệu và giao thức cố định

### 3.1 Datasets (`sa_runs/data.py`, `DATASETS.md`)

| Tên | Nguồn / slug Kaggle | d | n dùng | Query | Ghi chú về căn chỉnh query–item |
|---|---|---|---|---|---|
| `t2i` | `yandex-t2i-1m-subset-gt` (của `nhatlong1103`) | 200 | 1M | text → image (đa phương thức), learn 100K | Có modality gap: items-as-queries thua identity (C05). Query norm hằng (N07). Share năng lượng của trung bình query .1625 (R03) |
| `dbp` | `dbpedia-openai1536-split-gt` (của `nhatlong1103`) | 1536 | 300k (`--nitems 300000`, GT tính lại; file gốc 890K) | text → text cùng bộ mã OpenAI (in-distribution), learn 100K | Embedding chuẩn đơn vị (G03 cosine ≡ IP). Items-as-queries ≈ query thật (C05). Share trung bình .0857 |
| `msm` | `nhatlong1103/msmarco-e5small-1m` (bản sao `yuan1103/msmarco-e5small-1m`) | 384 | 1M | MSMARCO, e5-small-v2, learn 100K / test 10K, GT IP top-100 chính xác | Trung bình query chiếm **.7467** năng lượng query (R03). Toạ độ đuôi hơi nặng → sàn clip (§4.3) |
| `deep` | `nhatlong1103/deep1m-ip-gt` | 96 | 1M | Deep1B subset, learn 100K, test 10K, GT IP top-100 | **Log = phân phối item** (query ≈ item; `data.py` ghi "learn = base distribution"). Nơi joint ít lợi nhất / thua (Q22) |
| `hpq` | `nhatlong1103/hotpotqa-bge-1m` | 384 (bge-small) | 1M doc đầu của corpus | BeIR HotpotQA, bge-small-en-v1.5 (CLS, có instruction cho query), 91k learn / 6852 test, GT IP top-100 | Mới đăng ký (commit 96d2c2a); đã vào wave vòng 3. Learn 91k vừa đủ cho Q_cal 90k + Q_val 1k |
| `synth:<spec>` | `data.synth` | tuỳ | tuỳ | Tổng hợp (overlap, aq, lognorm, rank_q) | Dùng cho w1s, G04–G06, smoke |

Dataset public, mount trực tiếp: **không tải lại, không tính lại GT** (CLAUDE.md, DATASETS.md).

### 3.2 Giao thức (không đổi qua ba vòng) [D1, D2, D3; PIPELINE §1]

- **Q_cal** = learn[:90k]: moments, propensity, fit affine (Q_cal[:2000]).
- **Q_val** = learn[90k:91k] (1000 query): **mọi** lựa chọn (κ, kế hoạch tier, calibration, shrinkage, T/η của AVQ, …).
- **Q_test** = test[:2000]: chỉ báo cáo. Họ A và các cột `_t` của Y dùng test[:1000] (nana) để phân tích. Không được trộn hai tập này trong bảng: t2i joint 2 bit 0.5118 so với 0.5087 [R1 Suspicious #9].
- Cột hoặc hàng `oracle=1`/`LABELLED` dùng nhãn Q_test, **chỉ là cận trên**, không bao giờ là ứng viên.
- **Nhiễu thống kê:**
  - CI95 toàn độ rộng ở 2000 query: t2i 0.012–0.017 (SD cặp theo query 0.14–0.19, J04); dbp 0.0075 (SD 0.088 cho joint − rand; 0.0050 cho κ-diff); msm ≈ 0.01 [R1, R2].
  - Bootstrap SD (tiers_cal − u2) ở nq=2000: t2i .0046, dbp .0022, msm .0052 (U07).
  - SD theo seed xoay (G10): 0.0007–0.0028.
- **Ngưỡng:**
  - Vòng 1: Δ < 0.003 là nhiễu; 0.003–0.008 là "nhỏ, không có ý nghĩa riêng lẻ" trừ khi hai dataset đồng thuận.
  - Vòng 2: Δ < ~0.007 (t2i), 0.004 (dbp), 0.005 (msm) là nhiễu.
  - Vòng 3: Δ < 0.008 không có ý nghĩa riêng lẻ; mọi kết luận phải có CI bootstrap cặp.
- **Phát hiện chi tiết 0.005 với power 80% cần 6k–11k query** trên t2i (J04).
- **Quy tắc chọn trên val:**
  - `argmax` hoặc `safe` (λ lớn nhất trong TOL của tốt nhất; họ X);
  - calibration `val`/`val0`;
  - quy tắc "safe BTQ" (K05) chọn trong {uniform, kế hoạch tier} × {calib}.
- **Chỉ seed 0** ở vòng 2 và 3. Vòng 1 core có seed {0,1}. S04 và G10 kiểm theo seed xoay.
- Mọi kết quả ghi `<tag>.json` + `<tag>.npz` (mảng recall theo query để bootstrap). Bảng tổng hợp do `aggregate.py` / `aggregate_dirs.py` tạo; khoá trùng thì giữ file **mới nhất** [EF Q24].
- Quy tắc trung thực của master plan:
  - không gọi định luật là "định lý" khi chưa có chứng minh;
  - không claim "lần đầu MSE ≠ recall" hay "lần đầu bit theo item";
  - báo cáo kết quả âm;
  - khoảng cách tới oracle báo cáo nguyên trạng [MP §21, §41].

---

## 4. Kết quả: dương, âm/null, không hợp lệ hoặc đáng ngờ

### 4.1 Kết quả dương (có điều kiện và nguồn)

**P1. Cơ sở joint_qaware ở cùng số bit** (trụ chính).
- Vòng 1:
  - t2i 2 bit 0.5087 so với rand 0.4139 / iso 0.4223 / pca 0.4127; joint 3 bit 0.7016;
  - dbp 2 bit 0.9422 so với rand 0.8860 [R1];
  - ổn định khi bootstrap item (J01: dbp +0.053–0.057, t2i +0.090–0.099) và theo n (G01: t2i +0.090/+0.094/+0.095 ở 100k/300k/1M);
  - CVaR10 gấp đôi (J07 t2i 0.218 so với 0.096; dbp 0.828 so với 0.7415);
  - joint cần khoảng một nửa số ứng viên (E04 dbp 14 so với 27; t2i 455 so với 1019);
  - dominate Pareto bộ nhớ (I08); lợi ích tập trung ở query khó (A10).
- Vòng 2, cùng bit (S03; B2 r10):
  - t2i joint κ* .5087/+unb .5383 so với PQ .4458, LVQ .2828, ext-RaBitQ-like .4454, iso+factor .4479;
  - dbp .9477/.9478 so với .898/.8014/.8991/.9008;
  - msm .7836/.744 so với .5958/.4115/.5919/.5999;
  - B1: t2i .2469 so với PQ .1923; dbp .8789 so với .8104; msm .5553 so với .2554 [R2];
  - U10: iso bị joint dominate ở mọi ngân sách trên cả 3 dataset.
- Smoke 50k vòng 3 (W20, bộ nhớ cùng PQ):
  - dbp: joint − OPQ +0.041/+0.063/+0.053 ở 1/1.5/2 bit (CI > 0);
  - t2i: joint − AVQ-PQ −0.018 (1 bit, AVQ thắng), +0.044 (1.5 bit), +0.020 (2 bit); joint − OPQ +0.058 (3 bit), +0.020 (4 bit);
  - AVQ-PQ ở dbp bị bỏ vì chi phí ("192 sub-spaces > cap 64") [R3s].
- Điều kiện:
  - ở dbp ≤ 32 chiều thì iso thắng (G02);
  - trên msm, joint κ=1 bị sàn clip làm thấp (dùng hàng κ*);
  - trên Deep (query ≈ item), joint gần như không lợi hoặc thua iso (Q22) và thua AVQ-PQ ở 2 bit [R3L W20 deep, §9.2].

**P2. σ∂ xếp hạng cấu hình** (wave 1 full).
- dbp 0.9986 (MSE 0.955, MSE-top 0.805); t2i 0.998 (MSE 0.963, MSE-top 0.876) [PF].
- Synth: trung vị 0.985 so với MSE 0.768; thắng 32/32 bộ.
- A05 proxy 50 query × 5% item: 0.9865/0.9869. A03 z-curve: −0.9955/−0.9910 [R1].
- N05 (luật theo query cho recall@L): t2i Spearman .9583 MAE .0396; dbp MAE .0006; msm .9435/.019 [R2].

**P3. Hệ số theo vector (1 float, hoặc 4 bit)** trên mã uniform iso/rand ở B=2–4, cả 3 dataset.
- iso 2 bit: +.0254 t2i, +.0137 dbp, +.013 msm (M10, Q09, U03).
- 4 bit không mất gì: iso2 .4487/.9006/.5995 so với 32 bit .4479/.9008/.5999 (Q06).
- Đạt đỉnh ở B2–3, ≈ 0 ở 1 bit. Lợi ích tăng khi d giảm (U08) [R2].
- Trên joint: t2i +0.039 (E03), dbp +0.001–0.0015, msm âm (nay giải thích bởi sàn clip).

**P4. E09 gain theo chiều** (ridge 1e-3, chọn trên val): dbp joint +0.009, pca +0.009; t2i joint +0.013, pca +0.016. Ridge tốt nhất nằm ở biên lưới; W11 vòng 3 mở rộng lưới tới 1e-6 [R1].

**P5. Co Σ_q (Ledoit-Wolf, C04):** dbp 100 query 0.0001 → 0.9335 (90k: 0.9422); dbp 1k 0.9403; t2i 100 query 0.199 → 0.457. Không co thì cần ~10k query (C03) [R1].

**P6. C08 chiều 0 bit ở 1 bit:** dbp 0.8671 so với 0.4910; t2i 0.2032 so với 0.1231 [R1].

**P7. J05 cold start:** moment từ 10% item mất ≤ 0.0023 [R1].

**P8. RC-Clip trên dữ liệu thật (nhỏ):**
- dbp joint κ* 1.25–1.5: +0.011 (B1), +0.0055 (B2), +0.002 (B3), CI > 0 ở 2 seed khi B ≤ 2;
- t2i chỉ ở B=1 (joint +0.020/+0.021);
- κ* ổn định qua seed và ngân sách (B09, J03: dbp 8/10 κ*=1.25, mean +0.004) [PF, R1].

**P9. Tier propensity + calib cho base iso (code r10), t2i và msm.**
- U05 ở 2/3/4/5 bit: t2i +.1279/+.0562/+.0376/+.0195; msm +.0355/+.0276/+.0221/+.015; dbp ≈ 0.
- K05 an toàn: t2i iso .5847 so với .4479; msm iso .6354 so với .5999; dbp tự chọn u+unb.
- Chịu nhiễu propensity (T04). Log GT từ mã 4 bit ≈ log exact (T08). kNN cold start (P05) [R2].
- Ở d thấp (U02), tier thắng cả dbp: r32 +.2301 [R2].
- Wave 1 (BTQ, chưa calib) trên t2i: joint 0.610 so với 0.506 (2 bit); iso 0.565 so với 0.420 [PF].

**P10. IVF residual:**
- H08 t2i joint 2 bit 0.5804 so với 0.5087 (dbp ≈ 0);
- I09 t2i joint + tier 0.6613;
- S09 t2i joint tiers_ls .6793 (rr .9204), msm .8045 so với .78.
- Chưa tính id centroid [R1, R2].

**P11. Calibration rẻ:** affine từ 50 query ≈ 5000 (M08). tier_unb không float lấy lại 97% lợi ích item_unb trên dbp iso (M03) [R2].

**P12. Khác:**
- query 8 bit miễn phí (E01 t2i ≤ 0.0004; dbp joint 0.9411 so với 0.9422); 4 bit query hại joint −0.038 trên dbp;
- C02 bit lẻ +0.003…+0.0075 (yếu);
- F01 t2i joint rr100 0.9525 so với rand 0.8690;
- F09 r100 sau rerank joint 0.9402 so với 0.8623;
- I07 encoder theo tier +0.012 t2i (yếu) [R1].

**P13. Sàn lỗi msm do bảng clip Gauss** (W18, msm 50k smoke):
- Item được chọn và item ngẫu nhiên bị clip như nhau (5.1% so với 5.2% ở 2 bit).
- Phần lỗi do clip tăng 27% → 79% (1 → 8 bit); RMSE phẳng từ 6 đến 8 bit.
- κ chọn trên val hoặc joint+: r10 4 bit 0.783 → 0.933 **[smoke 50k]** [PF; R2 resolution #1].

**P14. Smoke vòng 3, joint+** (W20/Z20, **[smoke 50k]**):
- t2i joint+ − joint: +0.0549 (1 bit), +0.0309 (2 bit), +0.0205 (3 bit), +0.0106 (4 bit);
- dbp: +0.0151 (1 bit), +0.0076 (2 bit), ≈ 0 ở 3–4 bit;
- Z20 t2i: joint+ 2 bit − PQ 2 bit +0.0631 (r10), +0.0137 (rr100) [R3s].
- **Lưu ý:** joint+ dùng thêm 4 bit (204 so với 200 bit/item); đang được sửa [COORD (j)].

### 4.2 Kết quả âm và null

**Trục clip (RC-Clip):**
- Không giúp iso trên synth (κ*=1 ở 100%) [NF w1s].
- dbp: không giúp rand/iso, hết tác dụng ở B ≥ 3–4 (gain ∈ [−0.002, +0.002]). Lợi ích synth +0.16…+0.23 **không chuyển sang** dữ liệu thật [NF w1r].
- Mọi tinh chỉnh clip ngoài κ chung đều nhiễu: B01 ≤ +0.0026, B04 ≤ bảng, B05 Lloyd-Max −0.002…−0.006, B06 λ chết, B07 ≤ +0.0016, B10 MSE chọn 1.0 [R1].

**Trục chiều theo biên:** `joint_bnd` ≈ joint_qaware (0.794/0.792; 0.844/0.842) [NF].

**BTQ / tier:**
- dbp mọi nơi: D01 tốt nhất 0.7780 so với 0.8871; I01 0.8982 so với 0.9477; H09 −0.18…−0.21; I09 −0.054 [R1].
- Hại rerank: wave 1 t2i joint rr100 0.836 so với 0.952 [NF]; K05 rr100 iso t2i .7097 so với .8782; L05 t2i cần L=400 so với 100 để đạt 0.9; L07 r10@L1000 .9569 so với .9994 [R2].
- κ=2 + tier sụp đổ (t2i 0.11–0.19) [NF].
- Base joint: tier thua joint uniform κ* trên dbp (.9166 so với .9478) và msm (.7353 so với .7836) (M03, S01). S05 chỉ thắng t2i [R2].
- Drift: D07 t2i 0.18–0.33 so với 0.40; dbp 0.49 so với 0.89 [R1]. T01 held-out: t2i .4154 so với .4344, dbp .825 so với .8851, msm .4833 so với .6099 [R2].
- Nhóm yếu (T07): −.135 / −.0289 / −.2623, CI loại 0 [R2].
- In-modal queries (T03): t2i .6511 so với .6694; msm .6294 so với .6981.
- Log < ~10k query (T02): không thắng trên dbp/msm.
- Propensity không cần log đều thất bại: C05 cross-modal, D02 cell, D04 GMM, D05 pseudo, K06, K09, R04, M09 norm [R1, R2].
- Gini/skew/hubness không dự báo lợi ích tier (K01, K03).
- Merge/UCB/quota/c-val thua uniform ở L ≥ 200 (L01, L02, L06, M04).

**Định luật σ∂ như công cụ:**
- Theo query: MAE_q t2i 0.11–0.14 (A01); nhiễu dị phương sai không giúp (A02).
- GT-free (N02): t2i iso2 dự báo .6436 so với thực .4225.
- Ngoại suy B3 (N03) sai .04–.09.
- N04 không giải thích được sụp đổ iso item_unbiased.
- Chọn cấu hình bằng công thức có regret tới .0175 so với val ≤ .0019 (N10) [R1, R2].

**Rerank rẻ, chia mã:**
- F06 4 bit 0.8099 so với float 0.9525; F10 nửa số chiều 0.3115.
- I02 6 bpd 0.7323 so với iso 6b 0.9237.
- E05/E06/F04 hai mã 1 bit thua một mã 2 bit; F03 1+3 bit thua 4 bit ở cùng bộ nhớ (dbp: bằng 3 bit, scan 1/3 byte).
- Routing/skip/cache: J02 0.5085 so với 0.5087; F08 t2i thất bại (dbp thì được); D09 cache float 0.2401/0.3555 [R1].

**PQ có metric (vòng 1, nghi cài sai):** H04 dbp 1 bit 0.5663 so với 0.8068; H05 0.4465 → 0.2756 khi η tăng; H02 OPQ-lite dbp 0.6454. Thay bằng bản trung thực ở V [R1; `baselines.py`].

**Kênh exact ⟨m_q,x⟩:** R01/R02/U06 âm ở mọi n, B; **nhưng confounded** (xem 4.3) [R2].

**Hệ số float trên joint msm:** −.1059 (2b), −.121 (1b); Q03 bit thêm thắng xa (.7724 so với .6633). Nay biết là triệu chứng của sàn clip (4.3).

**Null (|Δ| < nhiễu):**
- vòng 2: P01, P04, P09, Q01, Q02, Q08, Q10, K07, L09, R08, R09, S08, T09, M06, N09;
- vòng 1: C06, C09, C10, D06 (λ chết), E07, H03, I05, I06, A06 [R1, R2].

### 4.3 Kết quả không hợp lệ hoặc đáng ngờ, và cách giải quyết

| # | Kết quả | Giải quyết |
|---|---|---|
| R1-S1 | A09: tie-aware recall ở ε=0 < strict recall (không thể) | Lệch float giữa `C.ex[1]` và `gather_scores`; mọi giá trị tie-aware A09 bị chệch thấp. Commit "A09 float tolerance" (b928e4e) [R1] |
| R1-S2 | F07: cờ pareto sai ở cùng byte | Lỗi thứ tự `if r > best`; bỏ qua cột pareto [R1] |
| R1-S3 | G01 dbp "full" = 300k; G03 dbp cosine ≡ IP | Không có điểm full-n; G03 không thông tin trên dbp [R1] |
| R1-S4 | Núm chết: D06 λ, D03 m=1000, B06; C01 γ trong cơ sở joint | Thiết kế, không phải lỗi; C01 chuyển sang cơ sở PCA [EF Q13] |
| R1-S5 | C03/C04 dbp 100 query r10 = 0.0001 | Σ_q hạng thiếu (100 < 1536) → gần như mọi chiều 0 bit; failure mode thật |
| R1-S6 | G04 Student-t3: rand ≈ 0 | Thiết lập suy biến (item chuẩn cực đại chiếm top-10); chưa giải thích hết |
| R1-S7 | I04: unbiased cứu tier dbp (+0.214) nhưng phá t2i (−0.259) | Lệch thang giữa tier → vòng 2 chọn calib trên Q_val [NF] |
| R1-S8 | G05/G06 empirical ≈ analytic | Do cấu trúc (`pe + 1e-9·pa`): không phải so sánh thật |
| R1-S9 | A dùng test[:1000] | Không trộn bảng |
| R1-S10 | E09 ridge ở biên lưới, ridge=10 sụp | W11 mở rộng lưới (RUNNING) |
| R1-S11..14 | D10 "both" ≈ stream; D07 seen-cluster cao bất thường; H05 ngược ScaNN; H06 LVQ quá yếu | H05/H06/H02 làm lại bằng baseline trung thực (V01, V04, V08) |
| E08 | Ngưỡng 1 bit áp lên mọi chiều của pca_qaware (bỏ qua phân bổ hỗn hợp) | **INVALID** cho pca; chỉ hàng rand hợp lệ (không tác dụng) [EF Q18]; W15 làm lại đúng |
| R2-S1 | msm joint κ=1: độ dốc tăng theo bit, r100 < r10, rr100 phẳng, hệ số hại | **Giải quyết:** bảng clip Gauss quá chặt với đuôi msm (W18 smoke). Mọi số msm joint κ=1 đánh giá thấp joint; dùng hàng κ*. Chỉ mới xác nhận ở 50k [R2 resolution #1] |
| R2-S2 | P01 `prop_x_sqrtgain` dưới cả hai đầu mút | **Bug xác nhận:** sqrt của gain âm → NaN; nhánh vô hiệu trên dbp/msm; đã sửa |
| R2-S3 | Q04 G=2 t2i không đơn điệu (−0.043) | **Chưa giải quyết**; Q04 coi là inconclusive |
| R2-S4 | N07 `auroc_qnorm` t2i .8053 | **INVALID** (norm hằng, chỉ ~2 query dễ) |
| R2-S5 | Kênh exact R01/U06/R10 làm giảm recall một nửa trên msm | **CONFOUNDED:** mã 1 bit có lệch thang toàn cục; cal=none sai khi cộng với số hạng exact. R10 (kênh + hệ số) lấy lại .3187. Chưa bác bỏ; follow-up vòng 4 |
| R2-S6 | tier_ls = none ở κ=1 | Núm không khớp ở κ=1; không phải lỗi |
| R2-S7..9 | Hàng trùng do cấu trúc (Q10, L09, rand κ, P06 thiếu (0,4,.5), R02 r=16 thiếu bit, S10 thiếu tier+kênh); chọn ở biên lưới (L06 c=4, κ_lo=2); N09 regret tăng | Ghi nhận; N09 là nhiễu |
| Q19 | N05/N08 cắt danh sách về k cột → mọi L cho cùng recall | Đã sửa trước khi chạy full [EF Q19] |
| Q20 | Nhánh "cùng bộ nhớ" Q03/R02/S04/S05 không cùng bộ nhớ | Đã sửa (`val0`, `bits_total`) [EF Q20] |
| Q21 | P07 hỏng trên Kaggle (thiếu thuộc tính CTiers) | Đã sửa (036948f) |
| Q22 | Keep-rule họ X: tỉ số retention đảo dấu khi joint thua iso (Deep) | Đã sửa: tỉ số chỉ khi gain > eps, ngược lại dùng luật mất mát; thêm cờ `keep_evaluable` [EF Q22; COORD (k)] |
| Q23 | W09/W10 tập giữ lại rỗng khi n < 60k → r²=1 | Đã sửa: tách theo tỉ lệ [EF Q23] |
| Q24 | Aggregator giữ file nhiều dòng hơn (bản lỗi cũ) | Đã sửa: giữ file mới nhất [EF Q24] |
| W19/W20 | joint+ dùng nhiều hơn joint 4 bit/item | **Đang sửa** [COORD (j)]. Audit lần 3: code `dirs_w.py` ở commit `d4e7dca` đã có bản sửa (code_bits = B·d − 4, nhánh joint κ_val, AVQ T chọn trên val); số chạy bằng bản sửa ở [R3L `*c.json`], chưa qua review lại (§9.2) |
| iso_geomean | `inv(Sx)` trước khi chặn sàn eigenvalue | Có `iso_geomean_ridge`; số dbp: iso_geomean = iso_geomean_ridge 0.81805 ở 1 bit [W1agg] |

Danh sách đầy đủ lỗi code Q1–Q24 ở `experience_faults/experiences_code.md`. Các lỗi đã từng làm hỏng (hoặc suýt làm hỏng) kết quả nghiên cứu: Q12, Q13, Q14, Q16, Q18, Q19, Q20, Q21, Q22, Q23, Q24. Q11 làm `--list` rỗng, khiến mọi job có thể `KeyError`.

### 4.4 Smoke vòng 3: tóm tắt theo họ (bổ sung khi audit, nguồn `results_data/r3smoke.json`)

**Cảnh báo đọc số.** Mọi số dưới đây là **[smoke 50k]**, seed 0, t2i (d=200) và dbp (d=1536), không so trực tiếp với số full. Code V, W, Y, Z ở đây là **bản trước review** (W chưa sửa lỗi bộ nhớ HIGH; V, Y, Z chưa review), nên chỉ coi là tín hiệu; chỉ X đã review và sửa. Hiệu (Δ) là r10 trên Q_test, CI 95% bootstrap khi file có.

**Độ phủ.** File có 160/200 job. **Thiếu 40 job** (8 phiên còn chạy lúc chuyển giao): V01–V05 và V11–V20 trên cả hai dataset (tức là AVQ-PQ trung thực V01–V03, OPQ đầy đủ V04, PQ metric query V05, và V11–V20 đều **chưa có số**), cùng Y01–Y05 dbp và Z01–Z05 dbp (Y01–Y05, Z01–Z05 chỉ có t2i). Con số "AVQ-PQ thắng joint trên Deep 2 bit −0.026" không nằm trong `r3smoke.*`; nó nằm trong smoke cục bộ `[R3L] w_out_deep50k.json` (W20, contrast `joint - avq_pq`, B=2: −0.0264) — xem §9.2.

**V (baseline trung thực, chỉ V06–V10):**
- V06 1 bit: hàng `rabitq` **trùng từng số** với `iso_fixedclip+unbiased32` trên cả hai dataset (t2i r10 0.3137, dbp 0.7994). Có thể đúng về toán (dấu sau xoay + hệ số không chệch) nhưng cần review xác nhận đây không phải alias. joint 1 bit thắng: t2i 0.3755 (joint+@eq 0.4469), dbp 0.8823.
- V07 ext-RaBitQ ≈ iso+factor ở mọi B (t2i 2 bit 0.5853 so với 0.5868); joint 2 bit t2i 0.6479, dbp 0.9489 so với 0.8966.
- V08/V09 ở **8 bit joint thua**: dbp joint 0.9921 so với LVQ 0.9970, iso 0.9965, faiss SQ minmax 0.9966; t2i joint 0.9819 so với LVQ 0.9888, SQ 0.9835. Ở 4 bit joint thắng (dbp 0.9856 so với LVQ 0.9557, SQ chọn trên val 0.9584; t2i 0.8795 so với LVQ 0.8481, SQ 0.8343). Lợi thế joint biến mất ở bit cao.
- V10 PQ fast-scan 16 centroid, 1 bit: t2i AVQ-16 (T=0.2 chọn trên val) 0.3438 > PQ raw 0.3221 nhưng < joint@eq 0.3755; dbp AVQ-16 0.7966 so với joint@eq 0.8823. LUT 8 bit gần như không mất (t2i 0.3433 so với 0.3438).

**W (lượng tử hoá bền, bản trước review):**
- Không có cải tiến nào lớn ngoài joint+: W02 κ* theo val chỉ +0.0004…+0.0175 (lớn nhất t2i 1 bit), kurtosis toạ độ joint thấp (max ≤ 1.01), nên giả thuyết "đuôi nặng" không đúng trên t2i/dbp (khác msm, W18 [PF]).
- W05 companding: +0.0092 t2i 3 bit (0.8014 so với 0.7922), +0.0074 t2i 4 bit; dbp +0.001–0.002.
- W11 gain theo chiều với lưới ridge mở rộng: t2i 1 bit +0.0335, 2 bit +0.0114; dbp 1 bit +0.0176. Ridge tốt nhất **vẫn nằm ở biên lưới 1e-6 trên t2i** (`on_grid_edge` True), nên E09/W11 chưa đóng.
- Null/âm: W09 dự đoán chiều 0 bit = 0 lợi ích (r10 bằng zero-fill); W10 MMSE ±0.0025; W13 dither **hại** (t2i 2 bit 0.6253 so với 0.6479); W14 xoay khối ≈ 0; W17 đổi tâm ≤ +0.005, tâm 0 hại (t2i 2 bit 0.635).
- W07, W16: dùng 32 bit phụ cho **thêm bit code** tốt hơn hẳn giữ toạ độ exact hoặc giữ norm float (t2i 1 bit: thêm 32 bit code 0.4215; 1 toạ độ exact 0.3605; norm float 0.3703). Kết luận: ngân sách phụ nên đổ vào code.
- W19/W20 (joint+) đã tóm ở P14; joint+ dbp chỉ có ý nghĩa ở 1–2 bit (3 bit +0.0017 CI chứa 0). Ở dbp 3–4 bit OPQ và AVQ-PQ bị bỏ vì chi phí (`576/768 sub-spaces > cap`), ở t2i 3–4 bit AVQ-PQ bị bỏ (`75/100 sub-spaces > cap 64`), nên "baseline tốt nhất" ở các ô đó chỉ là OPQ hoặc không có.

**X (độ bền dưới query shift, code đã review):**
- dbp: keep_pass = 1 ở 1 và 2 bit cho cả quy tắc argmax và safe (X20). joint − iso: +0.083 test, +0.0856 noise 0.3, +0.0676 items, +0.1016 stress ở 1 bit.
- **t2i: keep_pass = 0 ở cả 1 và 2 bit** (X20). Khi query là item (items-as-queries), joint thua iso: −0.0884 [−0.0982, −0.0778] ở 1 bit; shrink_safe vẫn thua −0.0664 [−0.077, −0.0554]; ở 2 bit −0.0072 [−0.0147, 0.0007]. joint − pca_recon trên items −0.0467 (1 bit). X06 cho cùng kết luận. Đây là kết quả âm quan trọng cho rủi ro "query giống item" (khớp với Deep [R3L], §9.2) và **chưa được nêu ở bảng 2.7 cũ** (bảng đó chỉ dẫn dbp).
- X03/X04/X07 trên dbp và t2i: joint vẫn thắng iso trên cluster/độ dài/log cũ bị lệch (ví dụ X07 dbp 1 bit −0.1226 tức joint hơn iso 0.12 ở decile kế tiếp). X03 drift ngẫu nhiên (2 bit): shrink giữ 97–98% lợi ích trên dbp, ≥ 99.8% trên t2i (retention_test_seen).
- X10 "chỉ trung bình query" (log-free) **không** thay được joint: t2i 1 bit 0.2949–0.2986 so với joint 0.3579 và iso 0.3179.
- X12 t2i: dùng Sq = moment item (joint_itemsq) thua joint −0.0799, pca_qaware thua pca_recon −0.0417.

**Y (σ∂ như lý thuyết, bản trước review):**
- Xếp hạng rất tốt: Y01 t2i Spearman(σ∂, recall) 0.9985 trên 29 cấu hình (concordance chéo họ 1.0); Y18 within-dataset −ρ(σ∂_val) 0.9984 dbp, 0.9981 t2i, cao hơn MSE (0.9153/0.964).
- **Dự báo mức không tham số thì hỏng trên t2i**: Y20 MAE zero-parameter (test) 0.147 t2i (max 0.3276) so với 0.0154 dbp. Có fit LOFO logit thì MAE 0.0103 t2i, 0.0024 dbp; keep = True ở mọi họ **chỉ nhờ predictor LOFO**. Y02 t2i val-fit MAE 0.01. Y07 GT-free raw MAE 0.2054 t2i so với 0.017 dbp.
- Y05: dự báo từ phổ chỉ đúng ở B = 3–4 (MAE 0.015) và sai ở B thấp (MAE all 0.1074). Y11: zero-param t2i MAE 0.2187 (k=1) → 0.0925 (k=100). Y13 (theo d): MAE 0.15–0.26 không tham số, 0.02 khi leave-one-d-out. Y17 (query lượng tử hoá): t2i 0.1534 không tham số, 0.0048 khi theo đường float.
- Y08 dbp: dự báo recall sau rerank (GT-free, calib) MAE ≤ 0.0037; t2i 0.04–0.07. Y15 dự báo lợi ích hệ số: dấu đúng 100% dbp, 86% t2i.
- Kết luận smoke: σ∂ là **công cụ xếp hạng** mạnh, chưa phải luật mức dạng đóng trên dữ liệu cross-modal.

**Z (hệ thống CPU, numpy proxy, bản trước review):**
- Z20 (cấu hình chọn trên val so với baseline tốt nhất, cùng bit code): dbp joint+ − PQ +0.074 [0.0688, 0.0789] (1 bit), +0.0559 (2 bit), +0.0209 (4 bit); t2i +0.0356 (1 bit), +0.0631 (2 bit), +0.0294 (4 bit). Baseline ở Z20 là PQ thường (không phải OPQ/AVQ) và joint+ dùng thêm 4 bit (204 so với 200; 1540 so với 1536).
- Sau rerank 100, dbp bão hoà (mọi phương pháp ≈ 1.0), t2i joint+ vẫn hơn PQ +0.0549 (1 bit), +0.0137 (2 bit).
- Z03 (t2i, 4 lõi): quét byte-LUT joint 2 bit 229 ns/item ≈ iso 218 ≈ PQ 224; float GEMV 31 ns/item, GEMM batch 64 là 3.75 ns/item. **Kernel numpy proxy chậm hơn float** nhiều lần, nên mọi kết luận QPS phải chờ kernel SIMD.
- Z19 t2i: p50 float exact 2.50 ms; joint 2 bit full scan + rerank 8.47 ms; IVF1024 joint 2 bit nprobe 64 + rerank 1.44 ms (r10 0.968 trên 200 query đo).
- Z07 cascade 1 bit → 4 bit → float: t2i 0.9272–0.9936 so với một tầng 1 bit 0.7063–0.9178 ở cùng bytes/query, nhưng nhánh một tầng 2 bit bị **skip** (`matched L` âm), nên so sánh chính chưa có.
- Z17: rerank bằng mã 8 bit ≈ float (t2i 1 bit, L=100: 0.845 so với 0.8498), 4 bit mất nhiều hơn (0.795).
- Z13: thêm 10% item với basis cũ không mất gì (t2i 2 bit 0.6432 so với rebuilt 0.6479).

**Hệ quả cho vòng 3 đầy đủ:** (1) chờ số V01–V05 (AVQ-PQ/OPQ) trước khi viết bất cứ tuyên bố nào về baseline; (2) X trên t2i cho thấy keep-rule có thể fail ở dataset cross-modal khi query là item; (3) Y nên được trình bày như luật xếp hạng + hiệu chuẩn, không phải luật dạng đóng; (4) review V06 (RaBitQ trùng iso) và Z07 (nhánh 2 bit skip) trước wave full.

---

## 5. Lịch sử theo vòng

### 5.0 Trước wave (master plan, 10/12/2026)

- Dữ liệu E1 cũ cho thấy MSE không dự báo recall ở 1 bit.
- Mô phỏng Level 1 (`research_plan/sims/`) sinh I1–I5. Ba nút được chọn: clip, item, chiều.
- Hợp nhất với V1.0: cổng G0 → G1 ∥ G★1. Pilot âm Pair-DP của V1.0 được giải thích bằng "ba trục" [MP §50.1].
- Prior art chính được ghi nhận [MP §8]:
  - preconditioner geomean (Matrix, WUSH) và cơ sở chung + water-filling (LeanVec-Sphering, WaterSIC, mã hoá biến đổi cổ điển): **trùng mạnh**;
  - loss theo điểm (ScaNN 2020, QAQ AAAI 2023): **trùng mạnh**;
  - MSE ≠ recall (2609.09854, 2609.00364, 2610.23931): **trùng mạnh**;
  - bit hot/cold theo item (IVF-TQ 2605.17415 App. M thất bại không có oracle, 78.4% so với 89.4%; recommender mixed precision): **ý tưởng không mới**;
  - phần còn mở: cơ chế clip, σ∂ định lượng, propensity giải tích, cấp phát Σ_q/Σ_x cho rotation quantizer với query OOD;
  - giới hạn khả biểu diễn Okajima & Yoshida 2606.11780 (Bd = Ω(k ln N)) phải trích;
  - tên "boundary-aware quantization" trùng 2607.01478.

### 5.1 Wave 1 (w1s synth + w1r thật) [PIPELINE §3; PF; NF]

- **w1s:** 32 phiên, 128 job, synth d=64, n=100k. Kết quả: σ∂ thắng MSE 32/32; κ=2 +0.16…+0.23 cho mã không đẳng hướng; iso không lợi; joint_bnd ≈ joint.
- **w1r:** 162 phiên trên T2I-1M và DBpedia (890K cho core; 300k cho BTQ). core_sweep (9 phương pháp × B 1–4 × seed {0,1} × κ ∈ {0.75…3}) + BTQ + R_hom.
- Kết quả: σ∂ 0.998/0.9986; RC-Clip nhỏ; BTQ thắng t2i, thua dbp, hại rerank, sụp ở κ=2.
- **Chẩn đoán dbp:** tier ngẫu nhiên 0.52 < uniform 1 bit 0.80 → nguyên nhân là lệch thang điểm giữa tier, không phải drift hay hubness (commit 202f611).
- **Ảnh hưởng tới vòng 1:** 100 hướng A–J, mỗi hướng gắn một kết quả wave 1 (σ∂ ≫ MSE; κ* > 1 chỉ ở dbp; propensity thực nghiệm thắng, giải tích thua).

### 5.2 Vòng 1 (A–J, 183 khoá full, t2i + dbp 300k) [D1, R1]

| Họ | Kiểm gì | Kết luận chính |
|---|---|---|
| A | σ∂ thành định luật | Tổng hợp tốt, theo query kém; gap cục bộ mang tín hiệu theo query |
| B | Clip tinh hơn | Không có gì ngoài κ chung |
| C | Phân bổ / basis | Shrinkage, chiều 0 bit dương; ITQ, boundary basis null; C05 không log thất bại cross-modal |
| D | BTQ thế hệ 2 | t2i +0.15 code r10, dbp thua mọi nơi, drift thảm hoạ |
| E | Bộ ước lượng | Hệ số theo vector và gain theo chiều dương |
| F | Rerank | Joint giảm L một nửa trên t2i; rerank rẻ thua |
| G | Tổng quát | Gap joint không đổi theo n; cần đủ d |
| H | Baseline | Joint thắng PQ/LVQ/SimHash/ext-RaBitQ-like; nhưng OPQ-lite thắng joint ở t2i 1 bit (0.2255 so với 0.2032) và PQ có metric bị nghi |
| I | Stack | t2i thắng, dbp thua |
| J | Phương pháp luận | Đặt CI, kiểm GT (J10 pass) |

**Học được và đổi thiết kế vòng 2:**
1. Lệch thang giữa tier là nguyên nhân BTQ thua dbp → họ M (calibration) ưu tiên cao nhất; calibration chọn trên Q_val.
2. Tier hại rerank → họ L.
3. σ∂ Spearman ≥ 0.998 → họ N (dùng làm công cụ).
4. Thêm msm làm dataset thật thứ 3.
5. Kế toán bộ nhớ đầy đủ.

### 5.3 Vòng 2 (K–U, 100 hướng × 3 dataset full, seed 0) [D2, R2]

- **Kết quả:**
  - Dương vững: joint vs baseline cùng bit (S03), hệ số iso/rand (M10/Q06), tier calib trên iso cho code r10 ở t2i/msm, quy tắc an toàn K05.
  - Âm vững: tier hại rerank, drift, nhóm yếu, stack joint không thắng dbp/msm, kênh exact (confounded), σ∂ không dùng để dự báo GT-free.
  - Bất ngờ: msm joint méo (sàn clip); P10 oracle propensity thắng cả dbp; P03 greedy 4 mức; U02 dbp không lợi do bão hoà.
- **Smoke 50k vòng 2** (theo [D3]): msm joint 0.706 so với iso 0.588.
- **Tự đánh giá trước vòng 3** [D3]:
  - BTQ **không** còn là đóng góp chính, chỉ còn là phân tích "khi nào phân bổ theo item có ích";
  - baseline vòng 1 chưa trung thực (H05 sai loss, H02 4 vòng, H04 không chuẩn hoá);
  - msm có sàn lỗi; cần ≥ 5 dataset (thêm deep, hpq);
  - chưa có tốc độ CPU thật, IVF đầu-cuối, kế toán bộ nhớ đủ.
- **Đổi thiết kế vòng 3:** năm họ, mỗi họ 20 hướng: V (baseline trung thực), W (lượng tử hoá bền / joint+), X (độ bền dưới query shift), Y (σ∂ như lý thuyết thống nhất, kiểm ngoài mẫu), Z (hệ thống CPU đầu-cuối).

### 5.4 Vòng 3 (V–Z; lúc viết đang chạy, **đã xong 11/12**, kết quả `RESULTS_R3.md`) [D3; docstrings; R3s]

- **Code:**
  - `dirs_v.py`: AVQ-PQ đúng ScaNN (loss |r|² + (η−1)⟨r,u⟩² trên toàn vector, coordinate descent, cập nhật LS, η = (d−1)T²/(1−T²)), OPQ 10 vòng, RaBitQ, ext-RaBitQ 64 mức, LVQ, faiss SQ, ITQ, PQ fast-scan 16 centroid. Mọi mã giải mã thành float và chấm cùng một bộ máy top-k.
  - `dirs_w.py`: chẩn đoán đuôi, κ* theo B, clip phân vị, Lloyd, companding, giữ toạ độ đuôi exact, phân bổ D_i(b) thực nghiệm, giải mã MMSE, dither, joint+.
  - `dirs_x.py`: shrinkage (về I hoặc Sx, quy tắc argmax/safe), drift cụm, độ dài, stress, mixture, log cũ, Sq hạng thấp, chỉ trung bình, OOD routing, minimax, log lượng tử hoá, ổn định basis.
  - `dirs_y.py`: luật cho mọi họ mã, LOFO, theo k, n, d, IVF, query lượng tử hoá, CI bootstrap.
  - `dirs_z.py`: IVF(1024/4096) + mã dư + rerank, kernel numpy proxy (không phải SIMD), chi phí mã hoá, bộ nhớ đủ, cascade, (B, L) theo ngân sách, build/update/delete, luồng, p50/p99.
- **Trạng thái:**
  - Smoke Kaggle 50k item (160 job, t2i + dbp) có trong `results_data/r3smoke.md`.
  - Wave đầy đủ trên t2i/dbp/msm/deep/hpq đang chạy (commit d4e7dca: "W memory-equality fixes pending"; 96d2c2a: hpq vào wave).
  - Chưa có `RESULTS_R3.md`.

---

## 6. Đánh giá trung thực về độ sẵn sàng NeurIPS (đánh giá của coordinator [COORD], giữ nguyên ý)

- **(a) Kết quả mạnh nhất.** Cơ sở joint thắng PQ/LVQ/ext-RaBitQ-like ở cùng bit trên 3 dataset. Số liệu: S03 [R2], ví dụ dbp 2 bit .9477 so với PQ .898, msm .7836 so với .5958.
- **(b) Rủi ro novelty.** Trùng với ScaNN/AVQ (loss theo điểm), codebook biết query (QAQ, LeanVec-OOD/Sphering) và OPQ có trọng số. **Bổ sung 11/12 (đối chiếu máy móc):** 2110.08919 "Low-Precision Quantization for Efficient Nearest Neighbor Search" lượng tử hoá vector thành số nguyên với mục tiêu giữ hành vi của metric (không phải lỗi tái tạo). **Đã đọc toàn văn 11/12/2026:** chỉ là lượng tử int8 từng chiều với khoảng μ±σ khớp trên item, không xoay, không dùng query, không phân bit, chỉ so với float32. Không đi trước lõi của ta (b–f); rủi ro chỉ ở cách đặt vấn đề 'giữ hành vi metric'. Trích dẫn và phân biệt (chi tiết: `LITERATURE_SCAN.md`). 2601.09985 FaTRQ (tiered residual cho ANNS) gần với BTQ tiers. Danh sách đầy đủ 64 bài: `research_plan/LITERATURE_SCAN.md`. Bản thân phép chéo hoá đồng thời + water-filling là mã hoá biến đổi kinh điển [MP §6, §8].
- **(c) Baseline chỉ xấp xỉ cho tới vòng 3.** AVQ-PQ trung thực thắng joint thường trên Deep ở cùng byte (−0.026 ở 2 bit, smoke 50k). Trên t2i smoke 1 bit cũng thua (−0.0181 [−0.027, −0.009]) [R3s W20].
- **(d) Hệ thống.** Chưa có đường recall–QPS, chưa có kernel SIMD; vòng 3 chỉ có numpy proxy.
- **(e) Tier có điều kiện.** Chỉ có lợi khi có log lớn và cùng phân phối. Ước lượng propensity (Spearman learn→test ~0.3) là nút thắt; oracle propensity thắng cả trên dbp (.9415 so với .9008).
- **(f) Chỉ seed 0.**
- **(g) Cơ hội main track ~10–20% với hiện trạng, ~25–35% nếu kế hoạch vòng 4 thành công.** NeurIPS D&B, workshop, hoặc SIGMOD/VLDB hợp hơn với góc hệ thống.
- **(h) Sàn clip msm.** Bảng clip Gauss quá chặt; κ chọn trên val: 0.783 → 0.933 ở 4 bit (smoke 50k). Vì vậy số msm joint κ=1 đánh giá thấp joint.
- **(i)** Kết quả âm của kênh exact (R) bị confounded bởi lệch thang 1 bit (cal=none).
- **(j)** So sánh joint+ ở W19/W20 có bất cân bằng 4 bit bộ nhớ (đang sửa).
- **(k)** Lỗi dấu keep-rule của họ X (đã sửa).

Bổ sung từ tài liệu (không thay đổi ý trên):
- **Tiêu chí NeurIPS main của master plan** [MP §33]:
  - C1–C3 đứng trên ≥ 4 dataset (≥ 2 OOD, ≥ 2 ID);
  - BTQ-full tiết kiệm ≥ 0.75 bit hoặc +0.05 so với SOTA chính thức;
  - σ∂ xếp hạng ≥ 0.9;
  - một dự đoán định lượng không hiển nhiên đúng.
- **Hiện trạng so với tiêu chí:**
  - C1 (coupling): yếu trên dữ liệu thật;
  - C3 (clip): fail;
  - BTQ: fail so với uniform joint;
  - σ∂ xếp hạng: đạt;
  - claim SOTA chính thức: đang kiểm (V).
- Theo tiêu chí "Kill hoàn toàn P★" [MP §33] ("BTQ-full không vượt đều + 0.5 bit trên bất kỳ dataset thật nào"), P★ ở dạng gốc **đã gần chạm ngưỡng kill**. Phần còn đứng là backup **B1** ("B thu hẹp: joint Σ_q/Σ_x cho rotation quantizer, OOD"; venue đề xuất VLDB/SIGMOD/NeurIPS D&B) [MP §35], cộng σ∂ như công cụ phân tích.
- Ngưỡng SOTA của V1.0 được chọn cho claim [MP §48.2 D5]: ΔR ≥ 2 điểm % ở 2 bit so với baseline chính thức mạnh nhất cùng byte, cận dưới CI > 0; ID không thua quá 1 điểm %; QPS ≥ 90%. Số seed: sàng lọc 2 seed, xác nhận 5 seed (D6).

---

## 7. Câu hỏi mở và hướng phát triển (xếp theo giá trị kỳ vọng cho một bài NeurIPS)

Mỗi hướng có: mục tiêu, phép thử bác bỏ được, và tiêu chí giữ. Thứ tự 1–8 là ưu tiên vòng 4 đã chốt [COORD]; 9 trở đi là các hướng bổ sung rút từ tài liệu.

### 1. joint+ như MỘT phương pháp, so với AVQ-PQ / OPQ / RaBitQ trung thực ở cùng byte, 5 dataset, có CI (ưu tiên cao nhất)
- **Lý do.** Đây là claim chính duy nhất còn đứng, và (c) cho thấy nó đang bị đe doạ trên Deep và ở 1 bit.
- **Thiết kế.**
  - Cố định joint+ (κ/clip phân vị chọn trên val + gain theo chiều + hệ số 4 bit) **với cùng `bits_item`**: sửa lỗi 4 bit của W19/W20 bằng cách lấy 4 bit đó từ mã joint, như joint+@eq trong `dirs_v.py`.
  - Baseline mạnh nhất chọn trên Q_val trong {AVQ-PQ T ∈ {0.1–0.4}, OPQ 10 vòng, PQ 4/6/8 nbits, RaBitQ, ext-RaBitQ, LVQ, faiss SQ}.
  - B ∈ {1, 1.5, 2, 3, 4}; t2i/dbp/msm/deep/hpq; bootstrap cặp 2000 lần.
  - Bỏ trần chi phí AVQ ("sub-spaces > cap 64") hoặc dùng sample huấn luyện (V17) để có AVQ ở dbp.
- **Thử bác bỏ.** joint+ − best_baseline có CI95 ≤ 0 ở ≥ 2/5 dataset tại 2 bit.
- **Tiêu chí giữ** (V của [D3] + V1.0 D5): joint+ ≥ best baseline ở 1 và 2 bit trên ≥ 4/5 dataset, và ở 2 bit có Δ ≥ 0.02 với cận dưới CI > 0 trên ≥ 3 dataset.
- **Nếu thua trên Deep:** viết rõ điều kiện "query lệch phân phối item"; Deep là ca kiểm soát "query ≈ item".
- **Phụ:** thử AVQ trong toạ độ joint (V03/V13) — nếu "query-aware + score-aware" cộng dồn, đó là một phương pháp mạnh hơn và trả lời (b).

### 2. Lý thuyết sắc hơn: cận recall theo σ∂ với phân bổ joint là nghiệm tối ưu, kiểm ngoài mẫu (họ Y)
- **Mục tiêu.** Chuyển từ "σ∂ tương quan" thành "joint allocation tối thiểu hoá σ∂ kỳ vọng ở biên dưới mô hình X, nên tối đa hoá cận recall".
- **Thiết kế.**
  - Chứng minh Mệnh đề 2 (hoặc dùng cận Cantelli/union của V1.0 làm kết quả chặt chẽ).
  - Chứng minh dưới A1–A2 rằng σ̃² ∝ Σ_i a_i s_i δ(b_i) trên item biên. Từ đó reverse water-filling trên μ_i là tối ưu cho cận.
  - Kiểm ngoài mẫu: LOFO (bỏ một họ mã), leave-one-B, leave-one-d, cross-dataset (Y02, Y16, Y20).
- **Thử bác bỏ.** Đường z = σ∂/gap fit trên các họ khác dự báo họ bị bỏ ra với MAE ≥ 0.02 (tiêu chí Y), hoặc thứ tự dự báo giữa các phân bổ (Y06) sai.
- **Giữ nếu** MAE LOFO < 0.02 trên ≥ 4/5 dataset và phân bổ theo lý thuyết không thua phân bổ tham lam theo recall.
- **Rủi ro đã biết.** Luật dạng đóng lệch mức (N01 t2i mae .1428; t2i smoke rand 2 bit pred0 0.68 so với thực 0.56 [R3s Y20]). Mức chỉ đúng khi fit tham số trên val.

### 3. Kernel SIMD tối thiểu + recall–QPS với IVF
- **Mục tiêu.** Trả lời Reviewer 3 [MP §38] và điểm (d).
- **Thiết kế.**
  - Kernel quét mã vô hướng bit-plane / nibble (AVX2 qua numba hoặc C nhỏ), LUT 4 bit kiểu fast-scan cho SQ (Z08 đo mất mát recall).
  - So với faiss IVF-PQ fast-scan và IVF-SQ trên cùng CPU Kaggle, đo QPS ở recall 0.9/0.95 sau rerank.
  - Có id centroid và id item trong bộ nhớ (Z05).
- **Thử bác bỏ.** Ở cùng recall@10 sau rerank, QPS của joint < 90% của IVF-PQ fast-scan.
- **Giữ nếu** joint+ trên mặt Pareto recall–QPS ở ≥ 4/5 dataset (tiêu chí Z).
- **Lưu ý.** S07/Z hiện chỉ có numpy proxy; không claim tốc độ SIMD trước khi đo.

### 4. Độ bền dưới query shift bằng shrinkage (họ X)
- **Mục tiêu.** Phương pháp cần log query là điểm yếu tiềm năng lớn nhất.
- **Thiết kế.**
  - Sq_λ = (1−λ)Sq + λT với T ∈ {I, Sx}, λ chọn bằng quy tắc safe.
  - Kiểm trên drift cụm (X02/X15), in-modal (X06), stress hướng trị riêng nhỏ (X05), log cũ (X07), log nhỏ (X01/X11).
- **Thử bác bỏ.** Trên một phần lệch phân phối, joint+shrink thua iso > 0.005 với CI loại 0.
- **Giữ nếu** không bao giờ thua iso quá 0.005 trên phần lệch và giữ ≥ 70% lợi ích in-distribution. Keep-rule đã sửa: luật mất mát khi gain ≤ 0 [EF Q22].
- Tín hiệu smoke dbp tốt: shrink_safe 0.8780 so với joint 0.8774, lợi ích so với iso giữ nguyên ở noise/items/stress [R3s X20, **smoke 50k**].

### 5. Ước lượng propensity (nếu muốn cứu trục item)
- **Mục tiêu.** Khoảng cách learn (Spearman ~0.29–0.32) ↔ oracle (P10: dbp .9415 so với .8919 learn và u2+unb .9008) là dư địa lớn nhất còn chưa khai thác.
- **Thiết kế.**
  - Mô hình propensity có giám sát: hồi quy số lần được chọn trên đặc trưng item (⟨m_q,x⟩, ‖x‖_{Σq}, mật độ kNN, propensity của hàng xóm), fit trên nửa log và đánh giá Spearman trên nửa kia;
  - làm trơn theo thời gian;
  - kết hợp với tầng sàn 2 bit (L04) để giữ rerank.
- **Thử bác bỏ.** Spearman learn→test của bộ ước lượng mới ≤ 0.4, hoặc tier dùng nó vẫn thua joint uniform κ* trên dbp/msm.
- **Giữ nếu** vượt joint uniform κ* + hệ số (cùng byte) với CI > 0 trên ≥ 2 dataset **sau rerank 100**, và nhóm yếu T07 không có CI < 0.
- **Lưu ý trung thực.** Mọi dạng propensity không cần log đã thất bại (K06, K09, R04, M09, C05, D02, D04, D05).

### 6. Kênh exact có calibration
- **Mục tiêu.** Kết quả âm của R bị confounded (điểm i). msm có trung bình query chiếm .7467 năng lượng, U10 msm 3 bit cho +.0126, S10 channel+factor +.029 msm và +.053 t2i.
- **Thiết kế.** ŝ = ⟨m_q, x⟩ (float exact) + affine/tier_ls-calibrated code score của phần dư. So ở cùng `bits_total` với (a) joint+ và (b) cùng 32 bit tiêu vào mã (R02 đã sửa cho đúng bit).
- **Thử bác bỏ.** Với calibration chọn trên val, kênh vẫn thua cùng bit tiêu vào mã trên msm.
- **Giữ nếu** thắng việc tiêu cùng bit vào mã trên ≥ 2 dataset, nhất là msm/hpq (query bị trung bình chi phối).

### 7. Clip thích nghi
- **Mục tiêu.** Sàn clip msm (h) cho thấy bảng Gauss sai trên dữ liệu không Gauss. joint+ dùng clip phân vị chọn trên val (qclip 0.1–1.0 [R3s W20]).
- **Thiết kế.** Clip theo phân vị thực nghiệm từng toạ độ (W03), κ theo toạ độ bằng proxy σ∂ không nhãn (W06), companding (W05), D_i(b) thực nghiệm (W08) trên 5 dataset.
- **Thử bác bỏ.** Trên msm, RMSE vẫn không giảm đơn điệu theo B, hoặc rerank joint < iso.
- **Giữ nếu** xoá sàn msm mà không làm giảm r10 trên dataset khác quá 0.003 (tiêu chí W).
- **Lưu ý.** B04/B05 vòng 1 (phân vị, Lloyd) âm trên t2i/dbp, nên lợi ích có thể chỉ có trên msm/hpq.

### 8. Đa seed
- **Thiết kế.** Ít nhất 3 seed (xoay, chọn mẫu huấn luyện PQ, chia val) cho mọi so sánh chính của mục 1–4; theo V1.0: sàng lọc 2 seed, xác nhận 5 seed [MP §48.2 D6].
- **Thử bác bỏ.** Dấu của Δ đổi giữa các seed.
- **Giữ:** báo cáo mean ± CI ghép seed. G10 cho thấy SD xoay 0.0007–0.0028, nhỏ hơn các Δ chính; seed vẫn bắt buộc vì baseline PQ/AVQ có k-means ngẫu nhiên.

### 9. Các hướng bổ sung rút ra từ tài liệu

- **AVQ trong cơ sở joint / hệ số theo vector tối ưu loss dị hướng (V03, V11, V12, V13).**
  - Nếu score-aware loss cộng dồn với query-aware basis, đây là phương pháp mạnh nhất và định vị khác ScaNN.
  - Giữ nếu thắng cả AVQ-PQ và joint+ ở cùng byte trên ≥ 3 dataset.
- **Giải mã tuyến tính MMSE và dự báo chiều 0 bit (W09, W10)** là "lợi ích giải mã miễn phí", gập vào query map. Giữ nếu ≥ +0.005 CI > 0 trên ≥ 2 dataset với chi phí truy vấn không đổi.
- **P03 cấp phát tham lam 4 mức 1/2/3/4 theo giá trị biên.**
  - msm code r10 .6523 (tốt nhất) và trade-off code/rerank tốt hơn trên t2i (.5525 / rr .9035) [R2].
  - Cần chọn trên val và so cùng byte. Giữ nếu rr100 ≥ uniform và r10 > uniform.
- **Tier với sàn 2 bit (L04)** để giữ rerank: t2i (2,4,.5) .7702 / rr .9921 so với u3 .7017 / .9968; msm/dbp hơi thua [R2]. Kiểm với propensity tốt hơn.
- **IVF residual + tier hoặc + hệ số (S09, Z16)**: t2i/msm có lợi code r10; phải tính id centroid và rerank.
- **Lượng tử hoá query 4 bit hại joint (E01 dbp −0.038)**: cần cho fast-scan LUT (Z08). Thử phân bổ bit query theo a_i.
- **Định luật theo query dùng cho rerank thích nghi (N08 msm +.011/+.0165, CVaR .556 so với .44):** chỉ dương trên msm; Y09 đang kiểm.
- **Phân rã coupling trên dữ liệu thật (H★1, H32, HU2):** đã có dữ liệu trong [W1agg] (decomposition, 973 hàng) và union bounds trong core_sweep, nhưng chưa có bảng báo cáo. Rẻ, vì chỉ cần tổng hợp lại. Có giá trị cho phần "insight" của bài dù kết quả là "coupling nhỏ trên dữ liệu thật".
- **Chưa giải quyết:** Q04 G=2 (inconclusive); N04 (sụp đổ iso item_unbiased .2937 t2i, .4409 msm mà luật không giải thích được).
- **Nhánh LLM (H18–H23, hướng C):** chưa mở; master plan coi là tổng quát hoá phụ hoặc workshop.
- **Định vị bài thay thế** [MP §35]: B1 (joint Σ_q/Σ_x cho rotation quantizer với OOD, thực nghiệm + hệ thống) cho VLDB/SIGMOD/NeurIPS D&B; σ∂ như phân tích (analysis paper/TMLR nếu chỉ (a) và (c) của §33 đúng).

---

## 8. Bản đồ repo

### 8.1 Kế hoạch và kết quả

| Đường dẫn | Nội dung |
|---|---|
| `research_plan/Quantization_CPU_NeurIPS_Breakthrough_Research_Master_Plan.pdf` | Master plan 92 trang (Phần I–VII + phụ lục V1.0) |
| `research_plan/src/p0_front.md … p7_merge.md` | Nguồn markdown của PDF (§1–56) |
| `research_plan/sims/` | Mô phỏng Level 1 (`sim1`, `sim1b`, `sim3b`, `sim4`, `sim5`, `sim5b`) |
| `research_plan/README.md`, `PIPELINE.md` | Cách build PDF; pipeline wave 1 và cổng D-U1 |
| `research_plan/DIRECTIONS_100.md`, `DIRECTIONS_R2.md`, `DIRECTIONS_R3.md` | 100 hướng mỗi vòng, tiêu chí giữ; R3 có tự đánh giá trước vòng 3 |
| `research_plan/RESULTS_R1.md` … `RESULTS_R4.md` | Kết quả từng hướng, verdict, danh sách đáng ngờ (R2 có phần giải quyết) |
| `research_plan/R3_IMPLEMENTATION_BRIEF.md` | Brief cho người cài họ V–Z (quy tắc cứng, Ctx API, smoke). Chưa commit |
| `research_plan/results_data/` | `r1.md/json`, `r2.md/json` (bảng thô), `r3smoke.md/json` (smoke vòng 3, 160 job, t2i + dbp 50k), `wave1_aggregate.json` (rc_clip, predictors, decomposition, btq). Chưa commit; các file `.json` r1/r2/r3smoke là JSON một dòng |
| `research_plan/HANDOFF_RESEARCH.md` | File này |

### 8.2 Code

| Đường dẫn | Vai trò |
|---|---|
| `experiments/vector_search/qvs/core.py` | Encoder, `allocate_bits`, xoay (mã nền: không đổi hành vi mặc định khi chưa hỏi chủ repo) |
| `experiments/vector_search/qvs/methods.py` | `joint_basis`, `geomean`, `leanvec_ood_projection`, `build` (rand, pca_*, iso_*, joint_qaware) |
| `experiments/vector_search/qvs/sa.py` | top-K GEMM, `recall_rows`, `gather_scores`, `scaled` (κ), `boundary_sigma` (σ∂), `union_bounds`, `decomposition`, `clip_fraction`, `propensities`, `empirical_propensity`, `tier_assign`, `boundary_dim_weights` |
| `experiments/vector_search/sa_runs/data.py` | Loader t2i/dbp/msm/deep/hpq/synth, split, `clip_table` |
| `sa_runs/core_sweep.py`, `btq.py`, `rhom.py`, `aggregate.py` | Wave 1 (X2-core, BTQ, R_hom, tổng hợp) |
| `sa_runs/directions.py` | Runner + registry `@D`, Ctx (`C.row`, `C.enc`, `C.eval_enc`, `C.sigma_b`, …) |
| `sa_runs/dirs_a.py … dirs_j.py` | Vòng 1 |
| `sa_runs/dirs_k.py … dirs_u.py` (không có `o`) | Vòng 2. `dirs_m.py` chứa `CTiers` (calibration); `dirs_n.py` chứa `formula_recall`, `hits_in`; `dirs_g.py` chứa `subctx` |
| `sa_runs/dirs_v.py`, `dirs_w.py`, `dirs_x.py`, `dirs_y.py`, `dirs_z.py` | Vòng 3 (xong; vòng 4 ở `dirs_aa.py` … `dirs_ae.py`) |
| `sa_runs/baselines.py` | AVQ-PQ (ScaNN) và OPQ trung thực |
| `sa_runs/make_jobs.py`, `aggregate_dirs.py` | Sinh job theo đợt; tổng hợp kết quả hướng (`--fams`, file mới nhất thắng) |
| `sa_runs/tests/`, `experiments/vector_search/tests/` | Unit test (κ=1 trùng code cũ, top-K so với brute force, σ∂, bảng clip) |
| `experiments/vector_search/kaggle/` | `assemble_msm.py`, `assemble_deep.py`, `encode_beir.py`, `assemble_beir.py` (tạo dataset) |
| `experiments/vector_search/results/e1b_t2i.json` | Dữ liệu E1 cũ (MSE ≠ recall ở 1 bit) |
| `kaggle_ops/` | Điều phối Kaggle: `plan.py` (LPT), `orchestrate.py`, `publish_dataset.py`; README có mục Test |

Lệnh chạy một hướng: `python -m experiments.vector_search.sa_runs.directions --data <t2i|dbp|msm|deep|hpq|synth:...> --dir <ID> --seed 0 [--nitems N --ntest M]`.

### 8.3 Findings và bài học

| Đường dẫn | Nội dung |
|---|---|
| `positive_findings/findings_research.md` | Kết quả dương (wave 1, vòng 1, vòng 2, smoke W18) |
| `negative_findings/findings_research.md` | Kết quả âm (wave 1, vòng 1, vòng 2, các giải quyết) |
| `positive_findings/`, `negative_findings/` `findings_CPU_parallel.md`, `findings_kaggle_platform.md`, `findings_precision.md` | Sự thật về hạ tầng (Kaggle API, OOM, BLAS, tái lập) |
| `experience_faults/experiences_code.md` | Lỗi Q1–Q24 và quy tắc |
| `experience_good/` | Cách làm đã kiểm chứng (CPU, parallel, accounts, dataset_api, code, agent_workflow) |
| `quy_tac_toi_uu/` | Quy tắc bắt buộc (`00_QUY_TAC_VANG.md`, 01–06, `07_CHECKLIST_TRUOC_MOI_WAVE.md`) |
| `DATASETS.md` | Dataset Kaggle public, import về, không tính lại |
| `CLAUDE.md` | Thứ tự đọc, quy tắc token, việc nặng lên Kaggle, `git add` từng đường dẫn |

### 8.4 Quy tắc vận hành phải giữ (CLAUDE.md, [MP §41], R3 brief)

- Token Kaggle chỉ ở `$SP/secrets/accounts.tsv`; chạy `grep -rn KGAT_` trước mỗi commit.
- Chọn mọi núm trên Q_val; dán nhãn oracle cho mọi thứ chạm Q_test.
- Không dùng `n, d, seed, data, tag` làm tên cột (Q14). Chỉ dùng numpy/scipy (Q15).
- Kẹp tra bảng bit 0..8 (Q16). Biến thể chỉ đổi một yếu tố (Q18).
- `recall_rows` chỉ dùng cho top-k cuối cùng (Q19).
- So cùng bộ nhớ với `bits_total` đủ và cùng quyền calibration (Q20). Sửa lớp dùng chung thì smoke lại mọi hướng import nó (Q21).
- Smoke cục bộ phải có d thật (200, 1536) và tier nhỏ (Q12). Smoke Kaggle phải có job trên dữ liệu d lớn nhất (Q16).
- Mỗi file hướng mới phải qua review độc lập trước khi đẩy lên Kaggle (Q22).

---

## 9. Bổ sung audit lần 3: transcript phiên coordinator và smoke cục bộ vòng 3

**Nguồn mới của mục này.**
- `[R3L]` = `research_plan/results_data/r3_local_smoke/` (276 kết quả, mỗi họ một file `.json` + `.md`). Đây là smoke **cục bộ** của 5 helper vòng 3, chạy trên container coordinator: synth d=200/768, **deep 50k**, **msm 50k**, **seed 0**. V, W, Y, Z chạy trên code **trước review độc lập**. Riêng các file `w_out_*c.json` chạy trên bản W đã sửa theo review (xem 9.2.1). X chạy sau khi đã sửa lỗi Q22.
- `[TR hh:mm]` = bản ghi hội thoại của phiên coordinator (`b312b7ce….jsonl`, giờ UTC ngày 10–11/12/2026). Nguồn gồm: câu trả lời của coordinator, các bản tóm tắt khi nén ngữ cảnh, và báo cáo của helper. Không có file kết quả riêng trong repo. Đã lọc bỏ mọi token và email.

### 9.1 Kiểm tra các số trích từ `wave1_aggregate.json` (chưa ai kiểm trước đây)

Tính lại bằng python trực tiếp trên `[W1agg]`:

| Chỗ trích trong handoff | Kết quả kiểm |
|---|---|
| H★2: ρ(σ∂) dbp 0.9986 (469 cấu hình), t2i 0.9982 (504); MSE 0.956/0.963 | **Đúng** (0.99864/0.99819; 0.95634/0.96289). MSE_top: dbp 0.809, t2i 0.876 |
| H★1: t2i 2 bit, r_perm − r_act ≥ 0.05 chỉ ở joint_qaware 0.056/0.050, joint_bnd 0.055/0.061, pca_qaware 0.054/0.054, pca_recon 0.056/0.042; 3 bit không phương pháp nào | **Đúng** (κ=1, seed 0/1; max ở 3 bit là 0.028) |
| I1: rand 2 bit +0.02…0.03; iso ≤ +0.02; dbp 2 bit −0.025…+0.024 | **Đúng** (rand 0.028/0.020; iso max 0.020; dbp −0.025 … +0.024) |
| iso_geomean = iso_geomean_ridge = 0.81805 ở dbp 1 bit | **Đúng** (seed 0; seed 1 là 0.82095) |
| §4.1: BTQ t2i joint 0.610 vs 0.506, iso 0.565 vs 0.420 (2 bit) | **Đúng** nếu hiểu là trung bình 2 seed như [PF] (joint 0.6102 vs 0.5060; iso 0.5649 vs 0.4203; rand 0.5630 vs 0.4129). Seed 0 riêng: joint 0.6104 vs 0.5088 |
| G★1: dbp joint +0.011 (B=1), +0.0055 (B=2), +0.002 (B=3) | **Đúng** (0.0109/0.01125; 0.00535/0.00575; 0.0024, CI dưới 0.00025 > 0). Lưu ý: ở dbp B=3 vẫn có 3 hàng CI > 0 (joint_qaware s0, pca_qaware s0/s1, gain ≈ +0.0023), nên "không có ở B ≥ 3" chỉ đúng theo ngưỡng 0.005 |
| H17: "corr_se_top100 từ −0.05 đến −0.51 ở mọi phương pháp và dataset" | **SAI, đã sửa ở bảng 2.2.** Ở κ=1: 139/139 hàng âm, t2i −0.021…−0.359, dbp −0.067…−0.785. Toàn bảng (κ 0.75–3) có 321/973 hàng dương (κ ≥ 2) |
| H★4 "t2i κ* = 1 ở B ≥ 2 với 18/20 seed-case" [R1 J03] | Nguồn khác ([R1]). Trên `[W1agg]` rc_clip: 48/54 hàng t2i B ≥ 2 có κ* = 1; 2 hàng có lợi CI > 0 (joint_bnd 2 bit, +0.0065/+0.0057). Không mâu thuẫn kết luận |

### 9.2 Smoke cục bộ vòng 3 theo họ `[R3L]` (50k item, seed 0; V/W/Y/Z là code trước review)

**Độ phủ.** V chỉ có synth (`v_s200`, `v_s768`), **không có số deep/msm**. W có synth, deep 50k (bản gốc + bản sửa `c`) và msm 50k (chỉ W01, W02, W18, W19, code trước sửa). X, Y, Z có synth và deep 50k. Không họ nào có t2i, dbp hay hpq trong `[R3L]`.

#### 9.2.1 W trên deep 50k: joint / joint+ so với AVQ-PQ và OPQ (W20)

**Xác nhận hai số [COORD].** Số "Deep −0.026 ở 2 bit" nằm ở `w_out_deep50k.json`, W20, contrast `joint - avq_pq`, B=2: **−0.0264 [−0.0418, −0.0100]**. Số "joint+ thắng AVQ-PQ +0.019" cũng ở đó: **+0.0194 [+0.0046, +0.0356]**. Tuy vậy, ở bản này joint+ có `bits_total` 196 so với 192 (thêm 4 bit hệ số).

Bản sửa theo review là `w_out_deep50kc.json`. Ở bản này joint+ dùng code B·d − 4 bit, nên `bits_total` bằng nhau. Bản sửa cũng thêm nhánh "joint κ chọn trên Q_val", và T của AVQ được chọn trên val trong {0.1, 0.2, 0.3} (T = 0.3 thắng ở mọi B).

| B (bit/chiều) | joint κ=1 | joint+ (cùng bit) | AVQ-PQ (T val) | OPQ | joint+ − AVQ [CI] | joint(κ_val) − AVQ [CI] |
|---|---|---|---|---|---|---|
| 1 | 0.3682 | 0.4106 | 0.4322 | 0.3974 | **−0.0216 [−0.0398, −0.0036]** | −0.062 [−0.082, −0.043] |
| 1.5 | 0.5358 | 0.5854 | 0.5340 | 0.5122 | +0.0514 [+0.0344, +0.0692] | +0.0088 (ns) |
| 2 | 0.6560 | 0.6956 | 0.6906 | 0.6162 | **+0.005 [−0.0104, +0.0206] (ns)** | −0.0346 [−0.052, −0.0186] |
| 3 | 0.7936 | 0.8208 | 0.7836 | 0.7428 | +0.0372 [+0.025, +0.0492] | +0.010 (ns) |
| 4 | 0.8802 | 0.8930 | 0.8974 | 0.8546 | −0.0044 [−0.0126, +0.0038] (ns) | −0.0172 [−0.0268, −0.008] |

Kết luận cho Deep (query ≈ item), ở smoke 50k:
- Sau khi cân bằng bộ nhớ, lợi thế "+0.019 so với AVQ ở 2 bit" **biến mất** (+0.005, CI chứa 0).
- joint+ **thua** AVQ-PQ có ý nghĩa ở 1 bit. Ở 1.5 và 3 bit joint+ thắng.
  - Lưu ý: B=1.5 và B=3 là chỗ PQ có `pq_dim_padded` (108 chiều cho 96), nên cần kiểm lại cách so ở các B không chia hết.
- joint thường (không có hệ số và clip theo val) thua AVQ ở 1, 2 và 4 bit.
- OPQ thua joint+ ở mọi B.
- Phần lớn lợi ích của joint+ đến từ nhánh hệ số 4 bit và gain: ablation ở B=1 cho "joint+ minus factor" 0.3878, so với joint+ 0.4106.

Câu "joint+ vẫn thắng AVQ trên t2i" ở bảng 2.7 lấy từ `[R3s]` t2i. Ở t2i, joint+ ở bản đó cũng chưa cùng bộ nhớ, nên cần chạy lại bằng bản sửa.

**Các hướng W khác trên deep (bản `c`):**
- W04: Lloyd-Max không hơn uniform ở mọi B. Ví dụ ở 4 bit: lloyd_all 0.8532, uniform 0.8802.
- W13: dither trừ luôn thua rounding thường. Ví dụ ở 1 bit: 0.353 so với 0.3682.
- W17: đổi tâm (query mean, selected mean, zero) đổi r10 rất ít, |Δ| ≤ 0.013 (lớn nhất: tâm 0, chỉ đổi tâm, 2 bit, 0.6434 so với 0.656).
- κ chọn trên val trên deep chỉ là 1.25 ở B ≤ 1.5, và 1 ở B ≥ 2.

#### 9.2.2 W trên msm 50k: sàn lỗi do clip, và joint+ (code trước sửa)

**Xác nhận số [COORD] "msm 0.783 → 0.933 ở 4 bit".** Trong `w_out_msm50k.json`, W19 ở B=4: joint κ=1 có r10 **0.7826**; joint+ (clip qclip t=0.1, ridge 1e-6, factor unbiased) có **0.9328**. Số này cũng có ở [PF].

Bảng W18, msm, d=384:

| B | joint κ=1 | joint κ=2 | iso κ=1 | tỉ phần lỗi do clip trên item chọn (κ=1 → κ=2) |
|---|---|---|---|---|
| 1 | 0.5274 | 0.5922 | 0.3142 | 0.267 → 0.0035 |
| 2 | 0.7054 | 0.7436 | 0.5872 | 0.356 → 0.0025 |
| 3 | 0.7594 | 0.8410 | 0.7662 | 0.347 → 0.0010 |
| 4 | 0.7826 | 0.9034 | 0.8676 | 0.422 → 0.0010 |
| 6 | 0.8192 | 0.9620 | 0.9542 | 0.668 → 0.0005 |
| 8 | 0.8244 | 0.9744 | 0.9864 | 0.788 → 0 |

- Ở κ=1, joint thua iso từ 3 bit trở lên, và recall gần như đứng yên từ 4 đến 8 bit. Đây chính là "sàn lỗi".
- κ=2 gỡ sàn: phần lỗi do clip về gần 0. Nhưng ở 8 bit joint vẫn dưới iso (0.9744 so với 0.9864).
- Quét κ (W02): κ tối ưu theo val là 1.8 ở cả B = 1, 2, 3, 4; quá κ tối ưu thì recall giảm đều.
- W19 msm, chọn trên val: qclip theo phân vị (t = 0.1–0.3) tốt hơn κ cố định ở mọi B.
- Nhánh hệ số đóng góp phần lớn ở 1 bit:

| B | joint+ | joint+ bỏ clip | joint+ bỏ gain | joint+ bỏ hệ số |
|---|---|---|---|---|
| 1 | 0.6484 | 0.5486 | 0.6446 | 0.6334 |
| 4 | 0.9328 | 0.7668 | 0.9318 | 0.9316 |

- **Chênh bộ nhớ ở msm nhỏ.** joint+ dùng 388/772/1540 bit so với 384/768/1536, tức +1% ở 1 bit. Riêng "joint+ bỏ hệ số" là cùng bộ nhớ (1536 bit, 0.9316). Vậy kết luận "clip chọn trên val gỡ sàn lỗi msm" **đứng được ở cùng bộ nhớ** trong smoke này.
- **W01 msm, chẩn đoán.** Kurtosis toạ độ thấp (max 0.77), tỉ lệ clip của item chọn bằng của mọi item (0.073 so với 0.075). Toạ độ có lỗi lớn nhất là coord 0 (7 bit); 93% lỗi của item chọn ở toạ độ này là do clip.

#### 9.2.3 Y trên deep 50k: định luật σ∂ (29 cấu hình, 7 họ: scalar rand/pca/joint, iso, RaBitQ/ext-RaBitQ, PQ, OPQ, AVQ)

- **Xếp hạng (Y01).**
  - Spearman(σ∂ trên val, recall) = 0.978. Với z = σ∂/gap là 0.990. MSE ngẫu nhiên chỉ 0.866.
  - Trong nhóm PQ-like: σ∂ 0.943, MSE 0.60.
  - Độ khớp cặp xuyên họ: 0.964 với σ∂, 0.978 với z.
- **Dự đoán tuyệt đối (Y02).** Dạng không tham số lệch lớn: MAE 0.120, bias +0.119, tức đoán cao hơn thực tế. Đường cong z fit trên các họ khác (LOFO) cho MAE 0.009 (max 0.034), nên `keep_lofo = true`.
- **Theo k (Y11).** Dạng không tham số: MAE 0.22 ở k=1, 0.13 ở k=10, 0.05 ở k=100. LOFO logit: 0.025 / 0.010 / 0.014.
- **Theo độ sâu rerank L (Y08).** MAE không tham số giảm từ 0.147 (L=10) xuống 0.012 (L=100) và 0.004 (L=200).
- **Từ phổ, không mã hoá item nào (Y05).** MAE 0.014 ở B=3–4, nhưng 0.095 trên toàn bộ B. Bảng nhiễu Gauss thuần kém hơn: 0.049 ở B=3–4.
- **Theo d (Y13, cắt PCA).** Không tham số: MAE 0.245. Đường cong leave-one-d-out: 0.015.
- **Query lượng tử hoá (Y17).** Đường cong float dùng lại được, MAE 0.009.
- **Gộp 3 dataset (Y18, 156 cấu hình).** ρ(−z) = 0.996 nhưng ρ(−log σ∂) chỉ 0.474. **σ∂ thô không chuyển được giữa các dataset; phải chuẩn hoá theo gap.**
- **Theo họ (Y20).** Dự đoán bằng logit fit trên 110 điểm của các dataset trước:
  - đạt tiêu chí giữ (MAE < 0.02) cho iso (0.015), RaBitQ (0.014), scalar_rand (0.009) và ALL (0.0185);
  - **không đạt** cho AVQ (0.024), OPQ (0.023), PQ (0.024), scalar_joint (0.022), scalar_pca (0.026).
- **Phân bổ bit (Y06).** Ở B=1, phân bổ nguyên greedy cách cận Shannon reverse water-filling 0.25 bit/chiều. Mixed-radix gỡ được ~0.01 bit và cho r10 0.3822, so với 0.3738 của greedy. `cont_floor` kém hẳn (0.3072).
- **Hàm ý cho hướng 7.2.** Định luật là công cụ **xếp hạng** mạnh và **dự đoán sau hiệu chỉnh (LOFO)** tốt. Dạng zero-parameter thì không dùng được. Trên deep, các họ PQ không đạt MAE < 0.02.

#### 9.2.4 Z trên deep 50k: hệ thống, đo bằng proxy numpy (không phải SIMD)

- **Z03, quét byte-LUT.** joint 1 bit (14 byte/item) mất 31.7 ns/item; rand 1 bit (12 byte) 26.5 ns; PQ 8-bit LUT (12 byte) 27.9 ns; PQ4 dạng cặp 26.1 ns. Float GEMV mất 159 ns/item, nhưng GEMM theo batch 64 chỉ 5.0 ns/item. Các mã nén ở cùng độ rộng băng thông (~0.45 GB/s); joint không đắt hơn PQ khi quét.
- **Z11, theo batch.** Ở batch 1, float GEMM đạt 2146 QPS-proxy; decode-scalar + GEMM chỉ 126. Từ batch 16 trở lên hai cách gần nhau (1490 so với 1841). **Lợi thế tốc độ của mã nén chưa thể hiện được bằng numpy.** Cần kernel thật (hướng 7.3).
- **Z19, độ trễ mỗi query.**

| Cấu hình | p50 (ms) | p95 (ms) | r10 |
|---|---|---|---|
| float chính xác | 0.83 | 8.0 | 1.0 |
| joint 1 bit quét toàn bộ + rr100 | 1.56 | 1.63 | 0.858 |
| joint 2 bit quét toàn bộ + rr100 | 2.90 | 3.40 | 0.989 |
| IVF1024 + joint 2 bit, nprobe 32 + rr100 | 0.28 | 0.35 | 0.95 |

- **Z01, IVF1024 + joint 1 bit residual.** r10_rerank100 đạt 0.94 ở nprobe 32 và 0.969 khi quét đủ. Bit/item tính cả 10 bit list id (106 bit) và id (138 bit).
- **Z18, hai mã.** Quét 1 bit rồi lọc bằng 4 bit (L=1000 chọn trên val) cho r10 0.877, so với 0.656 của một mã 2 bit (+0.22). Nhưng hai mã chiếm 480 bit/item so với 192 bit/item, tức **không cùng bộ nhớ**; chỉ cùng byte quét RAM.
- **Z07, cascade.** joint 1 bit → 4 bit → float cho r10 0.93–0.99, so với 0.72–0.92 của quét 1 bit + float ở cùng byte/query. Bộ nhớ lưu trữ cũng không cùng (480 so với 96 bit).
- **Z20, đề xuất theo ngân sách.**
  - Theo r10: joint+ đứng đầu ở mọi ngân sách. So với baseline tốt nhất: 1 bit +0.0082 [−0.012, +0.030] so với iso (ns); 2 bit +0.0776 so với PQ; 4 bit +0.0456 so với PQ.
  - Theo rr100: baseline thắng (PQ 2 bit 0.9938; iso 4 bit 0.9998).
  - **Hai cảnh báo:**
    - tập baseline của Z20 **không có AVQ-PQ/OPQ**;
    - joint+ ở đây vẫn có +4 bit (bits_item 100/196/388 so với 96/192/384), vì là code trước sửa.

  Vì vậy Z20 chưa dùng làm số bài được.

#### 9.2.5 X trên deep 50k (sau sửa Q22)

- **Chẩn đoán (X12).** Sq ≈ Sxu: Frobenius cosine 0.9995, cosine giữa hai mean 0.9998. Subspace joint trùng PCA (overlap top-12 là 0.979, so với 0.125 ngẫu nhiên). Điều này giải thích vì sao joint ≈ PCA trên deep.
- **Kết luận X20.**
  - 2 bit **đạt** tiêu chí: lỗ xấu nhất 0.0037 so với iso; retention ≥ 0.77.
  - 1 bit **không đạt**. In-distribution, joint đã thua iso −0.0318 (shrink chỉ kéo về −0.021). Trên cụm chưa thấy (split random), joint thua iso 0.117 [0.083, 0.153]. Ở split far thua 0.014 (ns).
- **X02, split far, B=2, recall trên query của cụm chưa thấy.** joint_seen 0.613 < pca_qaware_seen 0.669 ≈ oracle full-log 0.660; iso 0.540. Drift làm joint giảm nhưng vẫn hơn iso.

#### 9.2.6 V trên synth (không có deep/msm)

Synth d=200, một phân phối query Gauss bất đẳng hướng. joint vượt mọi baseline rất xa (V14, r10):
- 1 bit: joint 0.862, OPQ 0.554, RaBitQ 0.434, PQ 0.418, AVQ 0.417;
- 2 bit: joint 0.915, ext-RaBitQ 0.664, OPQ 0.657, AVQ 0.627.

Khoảng cách này là do cách dựng synth, **không đại diện cho dữ liệu thật**; nó chỉ cho thấy code chạy và đúng chiều.

Các quan sát đáng giữ:
- V03/V13: AVQ đặt **trong** cơ sở joint thua AVQ trong cơ sở xoay ngẫu nhiên (0.309 so với 0.426 ở 1 bit). Kết hợp "query-aware + score-aware" theo cách này **không cộng dồn**. Điều này đi ngược ý tưởng "AVQ trong cơ sở joint" ở 7.9; cần kiểm trên dữ liệu thật trước khi đầu tư.
- V12: thêm LS hoặc aniso level vào joint chỉ được +0.001…+0.003.
- V14: ở 4 bit, LVQ 0.879 ≈ faiss SQ 0.866, so với joint 0.968.

### 9.3 Nội dung chỉ có trong transcript `[TR]`

#### 9.3.1 Số Level-1 chưa có ở §2.1 (một phần có trong `research_plan/src/`)

- **Dữ liệu E1b T2I của repo cũ, ở 1 bit** [TR 14:50]:
  - pca_qaware có MSE thấp hơn rand 30% (1.11e-3 so với 1.58e-3), nhưng recall thấp hơn 26% (0.130 so với 0.175);
  - joint_qaware có MSE thấp nhất (7.6e-4) nhưng recall chỉ 0.202, dưới iso_geomean (0.257);
  - tỉ lệ mse_top/mse dao động 1.7–16.9×.
- **T3, phỏng đoán Jensen (bị bác bỏ)** [TR 14:50]:
  - false positive giảm từ 11186 (đồng phương sai) xuống 5329 (lognormal sd = 2), tức phương sai không đồng nhất lại *giảm* FP;
  - tính lồi chỉ đúng khi gap > √3σ với mọi item;
  - sim3: σ = 0.15 cho homo 0.743, phương sai tăng theo s 0.492, giảm theo s 0.899; σ = 0.4 cho hetero 0.156 so với homo 0.429. Kết luận: coupling với điểm số mới là yếu tố chính.
- **sim4** [TR 14:50]:
  - T1: cận nuclear² = f(geomean) = 77.594; nhiễu loạn quanh đó có min 81.05; identity cho 119.89; whitening cho 137.78;
  - T2: tỉ số của cơ sở joint = 1.000000, và cả 2000 ma trận A ngẫu nhiên đều cho ≥ 1.
- **sim5 (còn norm dị biệt, trung bình 2 bit)** [TR 14:50]:
  - uniform 0.363; tách 1/3 bit tại 50% cho 0.447; 1/4 tại 33% cho 0.511; 1/6 tại 20% cho 0.585–0.594; phân bổ ngẫu nhiên 0.27–0.32;
  - ở 3 bit: uniform 0.448, 2/6 tại 25% cho ~0.593;
  - ba propensity (giải tích, thực nghiệm, theo norm) gần như trùng nhau, nên phải làm sim5b;
  - sim5b (chuẩn 1, 2 bit): theo norm chỉ 0.232, thực nghiệm 0.824, giải tích 0.759 [TR 15:13].
- **sim1b** [TR 15:13]:
  - σ∂ có MAE 0.068 với bias −0.067;
  - dither không có tác dụng ở B ≥ 2.

#### 9.3.2 Danh mục prior art đã tra (mọi ID đã đối chiếu qua arXiv API ở phiên đầu; chi tiết ở `research_plan/src/`) [TR 14:50, 15:13]

**Phía vector search:**
- ScaNN 1908.10396 đặt loss theo điểm số nhưng giả định query đẳng hướng; QAQ (AAAI 2023) làm nó biết phân phối query. Vì vậy ý "loss theo điểm số, biết phân phối query" **không mới**.
- "MSE ≠ recall" đã được nêu ở 2609.09854 (Rotation paradox), 2609.00364 (Synthetic Twins), 2605.19972 (Block-Sphere) và 2610.23931 (STLQ). Distill-VQ và JPQ đã huấn luyện PQ theo hạng.
- Preconditioner geomean gần như đã có:
  - Matrix 2611.40712 (C_x⁻¹#C_q tường minh);
  - WUSH 2512.00956 (ICML 2026) và WUSH-KV 2609.38121 (ngầm định);
  - công thức fidelity là kết quả kinh điển của Alberti.
- Các bài liên quan khác:
  - RSLM 2608.30384 dùng EVT để đặt scale;
  - DASHQuant dùng Hadamard + dither, không chệch có chứng minh;
  - 2607.18745 là contraction-gauge preconditioning;
  - 2410.22347 có tên thật là "GleanVec".
- Gần BTQ-item nhất là IVF-TQ 2605.17415 (App. M). 2607.01478 chỉ trùng tên. 2606.11780 (Okajima & Yoshida) ít trùng.
- **Chưa thấy ai làm:**
  - phân bổ bit joint Σ_q/Σ_x cho RaBitQ/TurboQuant với query OOD;
  - phân tích EVT cho lỗi lượng tử hoá trong NN search;
  - mã hoá database kiểu GPTQ/Babai dưới Σ_q;
  - khung Bures/fidelity trong lượng tử hoá.

**Phía LLM** (cho hướng mở rộng):
- PTQ nhận biết margin/flip đã có: VSRAQ 2606.05688, DREAM-MoE, DAR, "A First-Order Theory of Decision Flips", Vulnerability Window 2611.27155 (flip rate ~Φ(−|m|/σ); GPTQ có lỗi tầng thấp hơn RTN 3–5× nhưng đổi quyết định nhiều hơn), DPQ 2608.21019, FidelityQ 2610.14934, OnPTQ 2609.36828.
- Chưa thấy: khung thống nhất "selection operations"; lý thuyết khi nào GPTQ kém RTN; phân rã c_Q ba phần.
- 2606.24033 thực ra là Block-GTQ.
- Hạn NeurIPS 2027 chưa công bố. Một bên thứ ba dự đoán khoảng 14–21/5/2027 (chưa xác minh).

**Dự phòng của master plan chưa nêu ở §6:**
- B2: bài phân tích phân rã c_Q;
- B3: lý thuyết đảo chiều GPTQ < RTN;
- B4: mã hoá database kiểu GPTQ dưới Σ_q;
- BC8: lượng tử hoá có nhận biết hubness.

#### 9.3.3 Tín hiệu smoke dữ liệu thật trước wave 1 (500–2000 query, một phần dữ liệu) [TR 15:42]

- **T2I, κ=2 làm hại.** rand 3 bit giảm từ 0.620 xuống 0.452. Đây là lần đầu dữ liệu thật đi ngược synth.
- **BTQ 2 bit.** Propensity thực nghiệm cho 0.566 so với uniform 0.507. Propensity giải tích cho 0.451, thấp hơn uniform. Giả định Gauss cho query không hợp với T2I; wave đầy đủ xác nhận điều này ([PF]: an_pi 0.452).
- **Ở B=1, κ không có tác dụng.** Lượng tử hoá dấu bất biến theo scale [TR 16:50].

#### 9.3.4 Smoke vòng 1 và 2 (50k item; vòng 2 chạy code trước khi đổi sang calibration chọn trên val, `b928e4e`)

**Vòng 1** [TR 17:47, 18:31]:
- A01: σ∂ dự đoán recall trung bình gần đúng (0.564 so với 0.568), nhưng dự đoán theo từng query yếu (Spearman 0.4–0.6).
- J08: regret khi chọn κ lên tới 0.0065.
- Chọn cấu hình bằng σ∂ trên tập nhỏ, so với chọn bằng Q_val [TR 19:08]:
  - t2i: regret 0 (2 bit) và 0.005 (3 bit), so với 0.0003 và 0;
  - dbp: 0 và 0.0001, so với 0.005 và 0.0001.
- C01 thiết kế lại sang cơ sở PCA: trên synth, γ=3 cho r10 0.595 so với 0.521 ở γ=1 [EF Q13].

**Vòng 2** (helper tóm tắt smoke) [TR 20:33]:
- **Kết quả dương tốt nhất (t2i, 3 bit).** Tier có sàn 2 bit, (2,4,.5) + hệ số, cho **0.829**, so với uniform 3 bit + hệ số 0.810 (+0.019), và rerank không mất (rr100 0.9988 so với 0.9996).
  - Gợi ý cho vòng 4: tier có sàn ≥ 2 bit là dạng tier duy nhất chưa thấy hại rerank. Cần kiểm ở 1M.
- **dbp.** Tier tốt nhất 2 bit đạt 0.926, so với joint uniform 0.948. Khoảng thua tăng từ 5k lên 50k item (U01).
- **Calibration đổi dấu theo dataset.** `item_unbiased` làm hại tier iso trên t2i và msm (0.465 → 0.354), nhưng giúp trên dbp.
- **Công bằng theo cụm.** Cụm bị giữ lại thua 0.07 (dbp) và 0.14 (t2i); 11/16 cụm t2i âm có ý nghĩa.
- **Bất thường:**
  - Q04 t2i ở 2 nhóm: 0.346, so với 0.405 (1 nhóm) và 0.410 (4 nhóm);
  - T08 t2i: log dựng từ mã 1 bit có calibration lại thắng log chính xác (0.576 so với 0.490);
  - P10 "oracle" thấp hơn log học trên t2i, tức không phải cận trên.
- **Baseline.** AVQ-PQ trung thực trên synth tăng recall theo η (0.084 → 0.140), đúng như bài gốc dự đoán [TR 20:56].

#### 9.3.5 Quyết định và lý do (bổ sung §5)

- **Wave 1 đẩy dữ liệu thật trước khi smoke xong**, theo yêu cầu người dùng [TR 15:37]. Smoke sau đó không lộ lỗi.
- **Gộp hai master plan** [TR 15:04]:
  - không chọn trước giữa "selection-aware" và "hình học Σ_q/Σ_x"; thay vào đó đặt cổng chung (G0 kiểm toán → G1 baseline ∥ G★1 cơ chế rẻ);
  - protocol lấy theo V1.0 vì chặt hơn: tách cal/val/test, 5 seed khi xác nhận, ngưỡng thắng ≥ 2 điểm %;
  - thêm thẻ X7.1 để giải thích pilot âm của V1.0: dồn bit theo chiều cho vùng gần ngưỡng không thắng, còn clip và bit theo item thì có thắng trong mô phỏng.
- **Sửa một nhận định cũ:** iso_geomean ở 1 bit không phải "thắng ở cùng ngân sách", vì nó tốn thêm 0.16 bit/chiều [TR 15:04].
- **Đánh giá cơ hội theo kênh nộp** [TR 01:23]:
  - NeurIPS main với câu chuyện hiện tại: ~10–20%;
  - với câu chuyện "query-aware scalar quantization có lý thuyết, thắng baseline trung thực trên ≥ 4 dataset": ~25–35%;
  - NeurIPS Datasets & Benchmarks hoặc workshop: ~40–60%;
  - SIGMOD/VLDB phù hợp hơn với kiểu đóng góp này, nếu có QPS thật bằng SIMD.
  - Đây là ước lượng chủ quan, không phải số đo.

### 9.4 Hệ quả cho §7 (ưu tiên vòng 4) rút từ 9.1–9.3

1. **Hướng 7.1.** Trên Deep, ở cùng bộ nhớ, joint+ chỉ hoà AVQ-PQ ở 2 và 4 bit và thua ở 1 bit (9.2.1). Bài cần định vị theo **độ lệch query–item**: msm/t2i thắng lớn, deep hoà hoặc thua. Không nên viết theo kiểu "thắng mọi nơi".
2. **Clip chọn trên val là thành phần lớn nhất của joint+ trên msm** (9.2.2). Nên báo cáo nó như một kết quả riêng ("bảng clip Gauss sai cho phân phối thật"), có ablation cùng bộ nhớ.
3. **Định luật σ∂ (7.2).** Viết dưới dạng "xếp hạng + hiệu chỉnh LOFO". Phải chuẩn hoá theo gap khi gộp dataset (Y18). Báo cáo trung thực rằng họ PQ không đạt MAE < 0.02 trên deep.
4. **Hệ thống (7.3).** Proxy numpy chưa cho thấy mã nén nhanh hơn float khi chạy batch. Bắt buộc phải có kernel thật mới có câu chuyện QPS.
5. **"AVQ trong cơ sở joint" (7.9) có tín hiệu âm trên synth** (9.2.6). Chỉ làm nếu dữ liệu thật nói khác.

## 10. Vòng 4: kết quả tạm thời, suy luận và hướng đề xuất (12–13/12/2026)

Trạng thái lúc viết: wave đầy đủ đang chạy, chưa tổng hợp. Mọi số dưới đây là **seed 0, chưa ghép seed**. **Đã thay bằng số cuối ở §11** (13/12). Kết luận chính thức lấy từ `RESULTS_R4.md` (AA20 ghép 5 seed).

### 10.1 AA20 seed 0: joint+ so với baseline, cùng `bits_total`, recall@10 trên Q_test, Δ kèm CI 95% (bootstrap ghép cặp theo query)
| Dataset (n) | B | joint+ | AVQ-PQ (chọn trên Q_val) | Δ vs AVQ-PQ | OPQ | Δ vs OPQ | Δ vs joint(κ_val) |
|---|---|---|---|---|---|---|---|
| t2i (1M, d=200) | 1 | .2437 | .2218 | +.022 [.014, .030] | .1961 | +.048 | +.020 [.013, .027] |
| t2i | 2 | .5308 | .4818 | +.049 [.041, .057] | .4466 | +.084 | +.022 [.015, .030] |
| msm (1M, d=384) | 1 | .5558 | .5111 | +.045 [.036, .054] | .3355 | +.220 | +.0006 [−.006, .007] (hoà) |
| msm | 2 | .7971 | .7440 | +.053 [.047, .059] | .6026 | +.195 | +.014 [.008, .019] |
| hpq (1M, d=384) | 1 | .5851 | .5079 | +.077 [.070, .084] | .4835 | +.102 | +.027 [.021, .033] |
| hpq | 2 | .7900 | .7449 | +.045 [.039, .051] | .6917 | +.098 | +.012 [.007, .017] |
- joint(κ_val) đơn thuần đã thắng AVQ-PQ ở 2 bit trên cả 3 dataset (t2i +.027, msm +.040, hpq +.033). Ở 1 bit: msm +.044, hpq +.050, t2i hoà (+.002 [−.006, .010]).
- So với vòng 3 (W20): t2i 2 bit +.049 (vòng 3: +.041); hpq 1 bit +.077 (+.083); msm 1 bit +.045 (+.053). Cùng chiều, cùng cỡ.

### 10.2 AA11 seed 0: bóc tách cộng dồn, B=1, recall@10
| Dataset | iso | +joint & water-filling | +clip (Q_val) | +gain | +hệ số |
|---|---|---|---|---|---|
| t2i | .1791 | .2032 | .2235 | .2354 | .2437 |
| msm | .1912 | .5230 | .5553 | .5553 | .5558 |
| hpq | .4197 | .5373 | .5618 | .5726 | .5851 |
- CI 95% từng bước:
  - bước joint: t2i [.017, .032], msm [.322, .342], hpq [.109, .126];
  - bước clip: t2i [.016, .025], msm [.027, .038], hpq [.020, .029].

### 10.3 Suy luận và giả thuyết
1. Lợi thế chính đến từ **cơ sở joint + water-filling theo Σ_q**, nhất là msm (+.33 ở 1 bit). Gain theo chiều và hệ số theo vector chỉ thêm +.01–.02 (t2i, hpq), gần 0 trên msm.
   - Giả thuyết: msm có phổ Σ_q lệch mạnh khỏi Σ_x, nên chọn cơ sở là đủ; phần dư sau đó không còn cấu trúc theo vector.
   - Kiểm bằng AB01/AB04 (chỉ số lệch phổ) khi có kết quả.
2. Clip chọn trên Q_val có ích ở cả 3 dataset (+.02–.03), dù vòng 3 đo kurtosis joint ≤ 1.01 ngoài msm.
   - Giả thuyết: lợi ích đến từ việc cắt ngưỡng tối ưu cho tiêu chí xếp hạng (top-k), không phải từ đuôi nặng.
   - AC09 (thêm số hạng clip vào σ∂) sẽ kiểm.
3. Deep và dbp ở quy mô đầy đủ chưa có trong AA20.
   - Deep vòng 3: hoà ở 1 bit, −.018 ở 2 bit. AB là họ giải thích chỗ này.
   - dbp: ma trận toàn cục của joint+ tốn thêm ~460 bit/item ở n=300k. Bài phải báo cáo bộ nhớ đầy đủ (AA19), hoặc dùng n lớn hơn, nơi chi phí này khấu hao hết.
4. Rủi ro trùng ý tưởng: 2110.08919 thấp–vừa (đã đọc). 2601.09985 (FaTRQ) **đã đọc 13/12: rủi ro thấp** — L2 refinement, residual ternary bit đều, hiệu chỉnh OLS toàn cục, không dùng query/xoay/water-filling/clip theo val/gain theo chiều; chỉ trùng ý residual trên mã thô (gần BTQ tiers). Trích dẫn như baseline (chi tiết `LITERATURE_SCAN.md`).

### 10.4 Hướng phát triển đề xuất (sau vòng 4)
- Thêm tham số `--B` cho `directions.py` (chạy riêng từng mức bit). Lý do: job dbp nặng (smoke 50k > 6 giờ) phải tách theo B mới không chạm giới hạn 12 giờ; hiện chỉ đổi được `--nitems`.
- Sửa 2 lỗi chung còn treo:
  - `dirs_w.pq_baselines` đệm 0 ở cuối (W20 ở B=1.5/3 không được trích);
  - `dirs_w.joint_plus` cố định `rsample` seed 1.
- Bộ điều phối tự phát hiện tài khoản kẹt: phiên ở QUEUED > 20 phút thì tự hạ `cpu_slot_caps` và rút phiên về hàng đợi.
- Bộ điều phối sống sót qua container khởi động lại. Hiện chỉ có tác vụ lên lịch mỗi giờ; cân nhắc hook SessionStart trong repo nếu người dùng muốn.
- Nếu AA20 ghép 5 seed giữ được kết quả: viết bài với bảng chính (AA01/AA20), bóc tách (AA10/AA11), baseline mạnh (AA03–AA05: RaBitQ, LVQ, LeanVec-OOD), giải thích Deep (AB), lý thuyết σ∂ (AC), recall–QPS thật (AD).

## 11. Vòng 4: kết quả cuối (13/12/2026; thay phần tạm thời ở §10)

Nguồn: `research_plan/RESULTS_R4.md` (851 dòng, verdict từng hướng, danh sách đáng ngờ S1–S24), `results_data/r4.{json,md}.gz`, mảng theo query `nhatlong1103/qsa-perquery-npz`. 825/825 khoá full có mặt; 133 job bỏ có chủ đích; 0 NaN, 0 recall ngoài [0,1], 0 contrast lệch `bits_total`.

### 11.1 Claim chính (AA20, gộp 5 seed, joint+ − baseline tốt nhất chọn trên Q_val, cùng `bits_total`; [CI query] [CI query+seed])
| dataset | B=1 | B=2 |
|---|---|---|
| t2i | +.0135 [.0087,.0183] [.0069,.0208] | +.0554 [.0507,.0598] [.0456,.0645] |
| msm | +.0451 [.0384,.0517] [.0378,.0527] | +.0493 [.0457,.0528] [.0450,.0538] |
| hpq | +.0712 [.0664,.0761] [.0637,.0783] | +.0454 [.0420,.0486] [.0406,.0495] |
| dbp 300k | +.0533 vs OPQ [.0508,.0557] [.0493,.0573] | +.0492 vs AVQ [.0471,.0516] [.0462,.0523] |
| deep | −.0361 [−.0420,−.0307] [−.0505,−.0200] | −.0231 [−.0288,−.0171] [−.0361,−.0123] |
Không seed nào đảo dấu. **Đứng trên 4/5 dataset; deep thua bền.**

Bảng phụ (từ `results_data/r4_analysis/pool.txt`, gộp 5 seed): r10 tuyệt đối của joint+ / baseline tốt nhất, và Δ so với OPQ và so với joint κ_val (Δ, CI query+seed, số seed đảo dấu):
| ô | joint+ | best (tên) | vs OPQ | vs joint κ_val |
|---|---|---|---|---|
| t2i B1 | .2389 | .2254 AVQ | +.0435 [.036,.051] | +.0180 [.012,.024] |
| t2i B2 | .5374 | .4820 AVQ | +.0886 | +.0331 |
| msm B1 | .5555 | .5104 AVQ | +.2112 | **−.0007 [−.004,.002], 4 seed = 0/đảo** (hoà) |
| msm B2 | .7947 | .7453 AVQ | +.1959 | +.0120 |
| hpq B1 | .5803 | .5091 AVQ | +.1002 | +.0232 |
| hpq B2 | .7898 | .7444 AVQ | +.0967 | +.0123 |
| deep B1 | .2299 (sd seed .018) | .2660 AVQ | +.0174 [.001,.034] | +.0279 |
| deep B2 | .5484 (sd .013) | .5715 AVQ | +.1075 | +.0528 |
| dbp B1 | .8849 | .8317 OPQ (AVQ .8126) | +.0533 | +.0118 |
| dbp B2 | .9517 | .9024 AVQ | +.0554 | +.0055 |
Suy ra: (i) clip/gain/hệ số thêm +.005–.05 trên joint κ_val ở mọi ô trừ msm 1 bit; (ii) trên deep joint+ vẫn thắng OPQ và joint κ_val, chỉ thua AVQ, và độ lệch chuẩn theo seed của deep lớn gấp ≈2–16 lần dataset khác (B1 .018 vs .002–.007; B2 .013 vs .001–.006) → bộ chọn không ổn định trên deep (khớp S1); (iii) c_AA01: joint κ_val − AVQ trên t2i 1 bit = −.0045 (dấu theo seed 00--0), tức joint thuần không thắng AVQ ở t2i 1 bit, phần thắng đến từ clip/gain/hệ số. So với số tạm thời seed 0 ở §10.1: t2i 1 bit giảm từ +.022 xuống +.0135 khi gộp seed (vẫn có ý nghĩa).

### 11.2 Đếm verdict theo họ (KEEP/NEG/NULL/MIXED/DIAG/SUSP; bản máy đọc: `results_data/r4_verdicts.json`)
AA 8/0/1/3/8/0 (đạt tiêu chí họ); AB 2/3/1/4/7/3 (không đạt); AC 6/6/0/3/5/0 (đạt đúng như văn bản: LOFO < .02 trong từng dataset); AD 5/2/2/2/9/0 (đạt nhưng yếu, S17; báo cáo của agent ghi 3 MIXED/8 DIAG, đếm lại theo từng hướng trong RESULTS_R4 thì là 2/9: AD05–AD07 chung một verdict DIAG); AE 0/4/5/9/1/1 (không đạt nhóm nào).

### 11.3 Suy luận
1. **Lợi ích chủ yếu không đến từ dịch chuyển query.** Không log query, joint+ vẫn thắng AVQ trên msm, hpq, dbp (AA17, AB17, AB19). Cơ sở joint + phân bit water-filling gánh phần chính (khớp AA11: bước joint/water-filling đóng góp nhiều nhất). Chỉ t2i (query khác phân phối item) cần log. → Cách kể chuyện cho bài nên là "phân bit theo phổ có trọng số query" thay vì "học từ log query".
2. **Bộ chọn joint+ là greedy theo tầng, không phải cấu hình tốt nhất trên Q_val** (S1, ridge ở biên lưới). Trên deep 1 bit mất ≈.045 ở 3/5 seed; lấy cấu hình tốt nhất trên Q_val thì deep 1 bit ≈ hoà AVQ.
3. **Deep cứu được**: dịch chuyển có kiểm soát lật thành +.09/+.10 (AB02); co về Σ_x +.053 (AE04); clip thực nghiệm +.034 (AE08); cơ sở PCA ở 2 bit .5769 vs AVQ .5715 (AA10). Giả thuyết: deep (d=96, item ≈ query, phổ phẳng) là trường hợp ít lợi từ xoay/water-filling, và AVQ (loss anisotropic) đã gần tối ưu.
4. **Luật recall** xếp hạng mọi họ mã (LOFO .003–.017; phân bit lý thuyết cách greedy ≤ .0031; chọn κ không nhãn regret ≤ .001) nhưng không chuyển giữa dataset/B/dữ liệu tổng hợp (kiểm tra chéo offline .022–.029). → cần thêm hạng tử quy mô theo dataset.
5. **Hệ thống**: quét joint+ nhanh ngang PQ-LUT cùng engine; ít hơn 2–5× lần đọc float để đạt recall 95% sau rerank; dừng sớm theo bit-plane nhanh 1.3–3.6×. Nhưng thông lượng IVF bị probing/rerank chi phối (S17), dbp 4 luồng joint+ 8.5 vs PQ 16.6 q/s (S18) → bằng chứng tốc độ còn yếu.

### 11.4 Điểm đáng ngờ chính (chi tiết S1–S24 trong RESULTS_R4)
S1 bộ chọn greedy + ridge ở biên; S2 dbp ma trận toàn cục +504 bit/item (+14–15%), hoà vốn ≈ 9M item; S3 T của AVQ chạm biên dưới, OPQ học trên 20k item; S4 baseline yếu ở AA01 dbp và AC05/07/10/20; S6 npz AA20 thiếu `B2_best_baseline_rt`; S10 số deep của joint+ khác giữa AA20 và đường code AB/AE; S14 dữ liệu tổng hợp AB14–16 AVQ thua .34 khi không dịch chuyển (nghi lỗi); S15 phần chéo dataset (AB13, AC07/AC20) chưa được tính; S16 dbp với ≤300 query log cho r10=0 (thiếu guard); S17 thông lượng IVF như nhau giữa các phương pháp; S18 co giãn luồng dbp; S20 tier theo độ phổ biến (AE15) tăng r10 +.07–.12 nhưng recall sau rerank t2i .96→.73, chi phí tier-id không hiện trong hàng; S22 companding không thấy chiều đuôi dày nào, kể cả msm.

### 11.5 Hướng đề xuất tiếp (thứ tự ưu tiên)
1. Sửa bộ chọn lấy cấu hình tốt nhất trên Q_val, thêm các đòn bẩy deep (co Σ_x, clip thực nghiệm, PCA ở 2 bit); chạy lại AA20 deep 5 seed.
2. Làm mạnh baseline (AVQ T < .1, OPQ học trên ≥200k item) và báo cáo tổng bộ nhớ; với dbp dùng cơ sở có cấu trúc/hạng thấp để bỏ chi phí 504 bit/item.
3. Cho PQ/OPQ cùng phân bit water-filling để tách "phân bit" khỏi "biết query".
4. Gỡ lỗi AVQ trên dữ liệu tổng hợp; chạy các ô d=384 và ν=5 còn thiếu.
5. Chạy tổng hợp chéo dataset (`AB_PRIOR`, `aggregate_ac`) và thêm hạng tử quy mô theo dataset vào luật recall.
6. Đo riêng thời gian quét mã với probing và rerank; viết quét SIMD thật.
7. Lặp lại tier theo độ phổ biến với nhiều seed, kiểm chi phí tier-id, báo cáo recall sau rerank.

### 11.6 Novelty
FaTRQ (2601.09985) đã đọc 13/12: rủi ro thấp (xem `LITERATURE_SCAN.md`). Vòng lặp 4 vòng đã **tạm dừng** theo yêu cầu gốc; chờ người dùng chọn bước tiếp.
