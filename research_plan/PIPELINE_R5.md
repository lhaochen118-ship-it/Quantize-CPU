# Vòng 5: pipeline triển khai kế hoạch "Research Development & Experimental Master Plan" (13/12/2026)

Nguồn: PDF người dùng gửi 13/12/2026 (`Quantize_CPU_NeurIPS_Research_Plan_2026-12-13`, 21 trang).
- PDF kiểm toán nhánh `cpu-research` (snapshot 10/12). Nhánh này (`claude/selection-aware-quantization-mips` → `claude/loving-ramanujan-l3720r`) đã có thêm 4 vòng × 100 hướng (R1–R4).
- Nhiều job của PDF vì thế đã có bằng chứng một phần. Bảng §1 ghi rõ phần nào tái dùng, phần nào phải chạy mới. Mục đích: không chạy trùng (W0-00 của PDF).

Quy tắc áp dụng: `quy_tac_toi_uu/00`, `07`, `08`; `experience_faults/experiences_TONG_HOP.md` (A–G). Giao thức cố định: chọn trên Q_val, báo cáo trên Q_test, `bits_total` bằng nhau, bootstrap ghép cặp theo query (HANDOFF_RESEARCH §3.2).

## 0. Nguyên tắc pipeline (tiết kiệm thời gian)

1. **Không có hàng rào tuần tự giữa các wave khi không có phụ thuộc thật.**
   - Code của W1 và W2 được viết và review **trong khi** W0 chạy (quy tắc 08).
   - Gate của W1 được tính **tự động** từ JSON kết quả W0 (`sa_runs/gates_r5.py`). Gate PASS thì job W1 được chèn ngay (D38). Không chờ người poll.
2. **Job không phụ thuộc gate thì vào hàng đợi ngay từ đầu**, kể cả job thuộc "W1" của PDF:
   - kernel C++ (chỉ cần W0-05, chạy cục bộ trong vài giây);
   - harness baseline chính thức (W0-04 và W1-03 dùng chung một harness).
3. **Kaggle smoke chạy chung wave với job full của họ đã sạch.** Mỗi họ đi theo chuỗi: code → review độc lập → smoke cục bộ (synth d nhỏ, d không chia hết, d=1536) → smoke Kaggle 50k (deep + dbp) → full. Trong `after` của job full ghi khoá smoke tương ứng (bài học `cbab6c0`).
4. **Lập kế hoạch từ số đo.**
   - `est_min`/`mem_gb` lấy từ smoke.
   - Job ngắn, RAM thấp: 4 lane mỗi phiên.
   - Job có thể vượt 2 h: tách theo trục độc lập (B, seed, dataset).
5. **Một orchestrator, một watchdog, monitor dùng `tail -F`.** API ≤ 20 lệnh/phút. Hàng đợi `planned` luôn ≥ số slot.
6. **Seed:** pilot 3 seed, kết quả chính 5 seed (PDF §10.4). **Bit:** 2/3/4, thêm 1 khi bảng R4 cần so.

## 1. Ánh xạ job PDF → bằng chứng có sẵn → việc phải làm

| Job PDF | Đã có trong repo (nguồn) | Việc mới (họ / module) | Chạy ở đâu |
|---|---|---|---|
| W0-00 RECOVER | R1–R4 đã collect đủ (825/825 khoá R4; `results_data/`). 5 dataset public (`DATASETS.md`). Job B/C ở "RUNNING 10/12" trong PDF là của snapshot cũ. | `kaggle_ops/recover_r5.py`: manifest + sha256 của `results_data/`, liệt kê file của 5 dataset **từ tài khoản sẽ chạy** (lặp mọi trang, G7), trạng thái kernel `cq-*` của hướng C, tải output còn thiếu. Output: `results_data/r5/manifest.json`, `inventory.md`. | cục bộ + API (cần token) |
| W0-01 MARGIN-SYNTH | σ∂ / luật biên (Y, AC), `union_bounds` trong `qvs/sa.py`. Chưa có kiểm định trực tiếp "biên dự báo xác suất đảo cặp". | Họ **MA**: dữ liệu tổng hợp d ∈ {32,64,128}, n=20k, 2k query, phân phối {iso, aniso, mixture, heavy-tail t3}, b ∈ {2,3}, seed {0,1,2}, lượng tử tất định (clip) vs dither không chệch. Đo tỉ lệ đảo cặp theo biên, so với cận `exp(−m²/2v)` và xấp xỉ Gauss `Φ(−m/√v)`; độ thay đổi top-k; chệch và hiệp phương sai sai số. | Kaggle |
| W0-02 MSRQ-PILOT | joint_qaware/joint+ thắng AVQ/OPQ ở 4/5 dataset (R4 AA20); `joint_bnd` (trọng số chiều theo biên) đã thử ở R1. Chưa có **trọng số query theo rủi ro biên / CVaR**. | Họ **MS**: phương pháp MSRQ (§2.1). Pilot t2i 100k item, Q_cal 5k, b ∈ {2,3}, 3 seed. Arm: rand, pca_qaware, iso_geomean, joint_qaware, MSRQ-mean, MSRQ-CVaR, cùng các arm cô lập từng yếu tố (A4). | Kaggle |
| W0-03 DRO-SYNTH | X01–X20 (shrinkage, drift theo cụm, minimax X17 = Sq + ρ tr/d I). Chưa có **phạt λmax (DRO nuclear ball) tối ưu chung với phân bit**. | Họ **DR**: Σq nguồn/đích với xoay / scale / nhiễu hạng thấp. Ước lượng Σq từ {100, 1k, 10k} query. Arm: plug-in, Ledoit-Wolf, val-shrink, DRQP (§2.2), identity. b ∈ {2,3}, 3 seed. | Kaggle |
| W0-04 BASELINE-FEASIBILITY | Bản tự cài trung thực: AVQPQ, OPQ, PQ, RaBitQ/ext-RaBitQ decode, LVQ, SQ, LeanVec-OOD-like (`baselines.py`, `dirs_v.py`). Chưa có code chính thức. | Họ **BF**: phiên có internet. pip/git: faiss-cpu (PQ, OPQ, SQ, RaBitQ, IVF-FastScan), scann, RaBitQ-Library; dò repo chính thức của TurboQuant, DASHQuant, SAQ, ASH, EZPQ, LeanVec, IP-aware. Ghi version/commit; chạy pilot t2i 100k ở 2 và 4 bit nếu cài được; còn lại ghi `unsupported` kèm lý do. | Kaggle (internet) |
| W0-05 PACK-VERIFY | `dirs_ad.pack_sq/unpack_sq` (gói theo byte), kế toán `bits_total`. | Module `qvs/quantizers/packing.py`: bitstream độ rộng biến đổi 0..8 bit, round-trip chính xác, kế toán BPE hiệu dụng (scale/norm/zero-point/codebook/transform/padding). Test thuộc tính `qvs/tests/test_packing.py`. | cục bộ (giây) |
| W0-06 C-CLOSE | E1/E3/E4 xong; E2 còn thiếu một phần; bất thường GPTQ b4 > RTN b4 trên Qwen3-0.6B (`HANDOFF_C.md`). | Thu output `cq-*` (cần token của huyenco, loinguyentran, mucnokieu, mxuanquy). Chỉ đẩy **một** đối chứng còn thiếu: l1b RTN b4 (+ e2c4 q06 RTN b4) nếu chưa có. Viết quyết định đóng/giữ C vào `state/decision_log.md`. | API + Kaggle (internet) |
| W1-01 MSRQ-MULTI | — | MS trên 5 dataset (t2i, dbp 300k, msm, hpq, deep), b ∈ {2,3,4}, 5 seed, CI bootstrap. Gate G1: W0-02 PASS. | Kaggle |
| W1-02 DRQP-MULTI | X02/X15 (giữ cụm query làm "miền"). | DR trên dbp/msm/t2i/hpq. Dịch chuyển thật: cụm giữ lại, query độ dài, item-as-query. Q_cal ∈ {1k, 10k, 90k}. ρ chọn trên val (bootstrap). Gate G1: W0-03 PASS. | Kaggle |
| W1-03 BASELINE-FAIR | AA20 (bản tự cài). | BF: baseline chính thức cài được ở W0-04, trên 5 dataset, cùng BPE hiệu dụng, cùng chính sách rerank. Gate: W0-04 tìm được ≥ 1 baseline chính thức. | Kaggle (internet) |
| W1-04 CPU-KERNEL | AD (numba LUT, bit-plane, IVF; S17/S18: bằng chứng tốc độ yếu). | `qvs/kernels/`: C++ scalar + AVX2 (+ AVX-512 khi CPU có), dot product trên mã 2/3/4 bit đã gói, biến đổi query một lần, layout theo khối. Gọi qua ctypes, biên dịch lúc chạy (`g++ -O3 -march=native`). Họ **CK** đo QPS, p50/p95 ở batch 1/16/64, BPE, kiểm tương đương với tham chiếu Python. Gate: W0-05 PASS. | Kaggle |
| W1-05 THEORY-PROOF | HANDOFF_RESEARCH §1.3–1.5 (đồng nhất thức score-MSE, water-filling). | `research_plan/THEORY_R5.md`: đồng nhất thức score-MSE chính xác, mệnh đề hiệp phương sai bền (support function), bổ đề đảo cặp, điều kiện tối ưu của MSRQ. Họ **TH**: kiểm giả định (M_e đầy đủ so với chéo, chệch, đuôi sub-Gauss, độ chặt của cận) trên 5 dataset. | cục bộ (lý thuyết) + Kaggle (chẩn đoán) |
| W1-06 CQ-DECISION | — | Chỉ chạy nếu W0-06 tìm thấy thiếu bằng chứng quan trọng. | — |
| W2-01 ANN-END2END | AD IVF (numba). | Họ **AN**: IVF (k-means) + quét mã đã gói bằng kernel CK, rerank tách riêng. Đường recall–QPS ở nhiều nprobe, so với faiss IVF-PQ-FastScan / IVF-RaBitQ chính thức. Gate: W1-01, W1-03, W1-04 PASS. | Kaggle |
| W2-02 VQBENCH-GENERAL | 5 dataset sẵn có. | Thêm dataset của VQ-bench nếu tải được (cần internet). Nếu không tải được thì ghi rõ, dùng 5 dataset hiện có. Gate: W1-01, W1-02, W1-03. | Kaggle |
| W2-03 CPU-SCALE | — | CK ở 1/2/4 luồng, n ∈ {1M; dbp 890k}, d ∈ {96, 200, 384, 1536}, ghi ISA và CPU model. | Kaggle |
| W2-04 THEORY-ABLATION | AA11 (bóc tách cộng dồn). | TH: bỏ hạng margin, bỏ hạng robust, bỏ joint, bỏ xoay khối; tất định vs dither; M_e chính xác vs xấp xỉ; phản ví dụ. | Kaggle |
| W2-05 PAPER-REPRO | — | Script tái lập bảng chính, manifest, checksum, lockfile. Chạy sau cùng. | cục bộ |

## 2. Phương pháp mới (định nghĩa để code; chưa phải kết quả)

### 2.1 MSRQ: lượng tử hoá bền theo biên và theo dịch chuyển
- Sai số điểm trong toạ độ biến đổi: η_ij(q) = q'ᵀ(e_i − e_j). Với sai số độc lập theo item và M_e = diag(D_k(b_k)), phương sai cặp v(q) = 2 Σ_k q'_k² D_k(b_k). v(q) chỉ phụ thuộc query.
- Rủi ro đảo cặp của query q: R(q) = Σ_{(i,j)∈B_K(q)} w(m_ij) Φ(−m_ij/√v(q)). Cận đuôi tương ứng là exp(−m²/2v).
  - B_K(q): các cặp (i ∈ top-K, j ∈ hạng K+1..L) có biên nhỏ nhất, lấy từ top-L chính xác trên Q_cal.
- Mục tiêu: L_MR(b, A) = E_q R(q), hoặc CVaR_α theo query.
- Thuật toán (giống IRLS; mỗi bước giữ nguyên bộ giải joint + water-filling sẵn có):
  1. Bắt đầu từ joint_qaware (Σq).
  2. Tính v(q) và g_q = ∂R/∂v(q) trên Q_cal.
  3. Σ_w = Σ_q g_q q qᵀ / Σ_q g_q. Với CVaR: g_q chỉ giữ trên α-phân vị rủi ro cao nhất.
  4. Dựng lại basis + phân bit từ Σ_w.
  5. Lặp T ∈ {1,2,3}; T, α, cách trộn λΣq + (1−λ)Σ_w đều chọn trên Q_val.
- Arm cô lập (A4):
  - (a) chỉ phân bit lại, giữ basis joint;
  - (b) chỉ đổi basis;
  - (c) đầy đủ.
  - Arm nào cũng có `bits_total` bằng joint_qaware ở cùng B.

### 2.2 DRQP: tiền điều kiện query bền theo phân phối
- Tập bất định U_ρ = {Σ ⪰ 0 : ‖Σ − Σ̂q‖_* ≤ ρ}. Khi đó sup_{Σ∈U_ρ} tr(ΣC) = tr(Σ̂q C) + ρ λmax(C) với C ⪰ 0 (chứng minh ở THEORY_R5 §2).
- Với basis cố định và M_e chéo trong toạ độ biến đổi: C = A⁻¹ M_e A⁻ᵀ.
- Bài toán phân bit min_b Σ_k a_k D_k(b_k) + ρ λmax(C(b)) giải bằng cách quét ngưỡng t trên các giá trị hữu hạn của trần, kết hợp greedy có ràng buộc.
  - Lời giải chính xác khi C chéo (A trực giao theo khối).
  - Khi A không trực giao thì dùng cận trên λmax(C) ≤ ‖A⁻¹‖² max_k D_k, và ghi rõ là xấp xỉ.
- Basis bền: Σ̂q + ρ v vᵀ, với v là vector riêng lớn nhất của C, lặp đến điểm bất động; so với X17.
- ρ hiệu chỉnh bằng bootstrap trên Q_cal (khoảng cách nuclear giữa các nửa log) và chọn trên Q_val. Không bao giờ dùng Q_test.

### 2.3 CPQ: mã đã gói thật + kernel CPU
- Mã lưu dạng bitstream, không giữ bản float32. Điểm = ⟨q', decode(code)⟩ tính bằng LUT theo khối hoặc giải nén trong thanh ghi SIMD.
- BPE hiệu dụng = (bit mã + side info theo item + phần chia đều của metadata toàn cục) / d.
- Báo cáo cả hai cột: có và không chia đều ma trận biến đổi (bài học S2 của R4: dbp +504 bit/item).

## 3. Gate (tự động, `sa_runs/gates_r5.py`, đăng ký trước khi chạy)

| Gate | Điều kiện (tính từ JSON, gộp seed) | PASS thì mở |
|---|---|---|
| G0 | `recover_r5`: mọi dataset liệt kê được từ tài khoản chạy; manifest đủ | mọi job thật |
| G1-MS | W0-02: MSRQ (chọn trên val) so với joint_qaware cùng `bits_total`: đảo cặp biên giảm ≥ 15% **hoặc** recall@10 của decile query tệ nhất tăng ≥ 2 điểm %, CI ghép cặp > 0, và recall@10 trung bình không giảm quá 1 điểm % | W1-01 |
| G1-MA | W0-01: Spearman(cận dự báo, tỉ lệ đảo thực) ≥ 0.8 trên các ô **và** cận không rỗng (cận/thực trung vị ≤ 10) | phần lý thuyết margin của W1-05 |
| G1-DR | W0-03: loss miền tệ nhất cải thiện (CI > 0) so với plug-in và LW, recall@10 trung bình giảm ≤ 1 điểm %, và lợi ích không chỉ có khi biết Σ đích | W1-02 |
| G-BF | W0-04: ≥ 1 baseline chính thức chạy được | W1-03 |
| G-PK | W0-05: mọi test pass | W1-04 |
| G2 | W1: ≥ 2 dataset × ≥ 2 mức bit có CI 95% ghép cặp > 0 | W2-01/02 |
| G3 | W1-04: kernel đúng (tương đương tham chiếu), BPE đúng, không chậm hơn tham chiếu vô hướng | W2-03 |

Gate FAIL: ghi `state/decision_log.md`, giữ kết quả âm, không chạy W2 để "cứu" hướng đó (PDF §12).

## 4. Hàng đợi và song song

- **Ngay khi có token (t = 0):**
  - G0 (recover) và W0-06 recover;
  - W0-05 (cục bộ);
  - smoke Kaggle của MA, MS, DR, BF, CK (gói 4 lane mỗi phiên);
  - full W0-01, W0-03 (synth, rẻ);
  - full W0-02 khi smoke MS sạch;
  - BF feasibility.
- **Song song lúc W0 chạy:**
  - review độc lập code W1 (MS multi, DR multi, CK, TH);
  - smoke Kaggle của các job W1 (50k deep + dbp).
- **Khi gate PASS:** script chèn job W1 tương ứng (chèn đúng schema, có backup, theo bài học C4). Chèn cả các job lấp slot có giá trị chắc chắn (seed bổ sung).
- **W2:** code AN viết trong lúc W1 chạy; mở theo G2/G3.

## 5. Trạng thái (cập nhật khi chạy)

Xem `research_plan/STATUS_R5.md`.
