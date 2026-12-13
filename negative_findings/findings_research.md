# Negative: kết quả nghiên cứu của dự án Quantize

Chưa có. Ghi hướng đã thử mà không hiệu quả (kèm số) vào đây để không thử lại.

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 10/12/2026 | **RC-Clip không giúp bộ lượng tử hoá đẳng hướng** (iso_identity, iso_whiten, iso_geomean_ridge; clip co giãn theo ‖y‖ từng vector): κ* = 1 ở 100% cấu hình, tức κ = 2 luôn kém hơn trên Q_val. | Dữ liệu tổng hợp, κ ∈ {1, 2}, B ∈ {2, 3}; 64 cấu hình mỗi phương pháp × B. Chưa thử κ < 1 (wave thật có 0.75). | Wave `w1s`, như ở `positive_findings` |
| 10/12/2026 | **Trọng số chiều theo biên (`joint_bnd`, tương tự Pair-DP) không hơn `joint_qaware`:** recall@10 trung bình tại κ* 0.794 so với 0.792 (B=2), 0.844 so với 0.842 (B=3). Khớp với pilot âm tính của V1.0 (Pair-DP 0.5232 so với DP toàn cục 0.5244). | Dữ liệu tổng hợp như trên. | Wave `w1s` |
| 10/12/2026 | **Trên DBpedia, RC-Clip không giúp rand và mọi iso_*** (κ* = 1 hoặc gain ≤ 0; iso_identity B=2/B=3 có một seed CI < 0); **và hết tác dụng ở B ≥ 3–4** với mọi phương pháp (gain ∈ [−0.002, +0.002]). Lợi ích +0.16…+0.23 trên dữ liệu tổng hợp **không chuyển sang** dữ liệu thật. | DBpedia-1536, 66/72 job core; κ ∈ {0.75,1,1.25,1.5,2,2.5,3}. | Wave `w1r` |
| 10/12/2026 | **BTQ-item thua uniform trên DBpedia:** recall@10 ở 2 bit: iso 0.677 so với 0.889, joint 0.868 so với 0.943, rand 0.675 so với 0.886; ở 3 bit: joint 0.944 so với 0.971. **Chẩn đoán (sửa 10/12, cùng ngày):** không phải do query test khác query học. BTQ cũng thua trên Q_val (query học giữ riêng): joint 0.858 so với 0.938. Tier **ngẫu nhiên** chỉ đạt 0.52 (iso/rand), thấp hơn cả uniform 1 bit (0.80), trong khi ở T2I tier ngẫu nhiên ≈ uniform (0.40 so với 0.41). Kết luận: điểm số giữa tier 1 bit và 3 bit **không cùng thang** (bộ ước lượng 1 bit bị co lại), nên item tier thấp bị đánh giá thấp có hệ thống khi gộp top-K. Giả thuyết hubness trước đó chưa có bằng chứng. Hướng sửa: hiệu chỉnh điểm giữa các tier (họ M vòng 2; I04 vòng 1). | DBpedia-1536, 300k item (GT tính lại), κ=1. | Wave `w1r` |
| 10/12/2026 | **BTQ-item làm giảm recall sau rerank** dù tăng recall@10 không rerank: T2I joint 2 bit r10_rerank100 0.836 so với 0.952 (uniform); rand 0.702 so với 0.869; 3 bit 0.913 so với 0.997. Item propensity thấp (1 bit) rơi khỏi top-100 ứng viên. Hệ quả: BTQ chỉ hợp với tìm kiếm không rerank, hoặc cần thiết kế tier giữ recall@100. | T2I-1M, như trên. | Wave `w1r` |
| 10/12/2026 | **BTQ với κ = 2 sụp đổ** (T2I: 0.11–0.19 so với 0.41–0.50 ở uniform; oracle chỉ 0.0015): điểm số giữa các tier không còn so sánh được (clip × κ thổi phồng biên độ ở tier 1 bit), item tier thấp lấn át khi gộp top-K. Cần hiệu chỉnh điểm giữa các tier. | T2I/DBpedia, κ=2. | Wave `w1r` |
| 10/12/2026 | **Tier item thua trên dbp ở mọi nơi:** D01 tốt nhất 0.7780 so với uniform 0.8871; I01 0.8982 so với joint 0.9477; H09 −0.18 đến −0.21; I09 −0.054. Trên t2i tier tăng r10 (+0.15) nhưng giảm rr100 (0.95 → 0.83–0.91). Dữ liệu tổng hợp G06 dự đoán ngược lại. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **Query drift phá propensity (D07):** query thuộc cụm chưa thấy: t2i 0.18–0.33 so với uniform 0.40; dbp 0.49 so với 0.89. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **Thay log query bằng item thất bại khi khác modality:** C05 t2i items-as-queries 0.4044 < identity 0.4319 < query thật 0.5087 (dbp thì được: 0.9416). D05 pseudo-query, D02 propensity theo cell, D04 GMM: ≤ uniform. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **Tinh chỉnh clip ngoài một κ toàn cục không mang lại gì:** B01 ≤ +0.0026, B04 ≤ bảng Gauss, B05 Lloyd-Max −0.002 đến −0.006, B06 λ gần như không tác dụng, B07 ≤ +0.0016, B10 MSE chọn 1.0. t2i κ* = 1 ở B ≥ 2; lợi ích κ trên dbp chỉ ≈ +0.004 (J03). | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **Rerank rẻ hoặc chia ngân sách bit đều thua:** F06 rerank 4 bit 0.8099 so với float 0.9525; F10 rerank nửa số chiều 0.3115 so với 0.8782; I02 6 bpd 0.7323 so với iso 6 bit 0.9237; E05/E06/F04 hai mã 1 bit 0.19–0.38 so với 2 bit 0.41–0.51; F03 1+3 bit 0.6499 so với 3 bit 0.7016. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **Định luật recall theo từng query (A01/A02) không đạt tiêu chí:** MAE_q t2i 0.11–0.14 (tiêu chí < 0.05), corr_q ≤ 0.63; nhiễu dị phương sai không giúp. Chỉ đúng ở mức trung bình (|pred − act| ≤ 0.012). | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **PQ có metric hại (H04/H05):** query-metric PQ dbp 1 bit 0.5663 so với 0.8068; PQ dị hướng 0.4465 → 0.2756 khi η 0 → 9 (có thể do cài đặt, cần kiểm tra). | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **Routing / skip / cache không có giá trị:** J02 0.5085 so với joint 0.5087; F08 bỏ 10% rerank 0.9525 → 0.9135; F02 −0.016 đến −0.024 ở L=20; D09 cache float + 1 bit 0.2401 / 0.3555; D10 đếm online ≤ log hiệu chuẩn. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **Calibration giữa các tier đổi dấu theo dataset (I04):** rescale unbiased trong tier: dbp 0.6773 → 0.8915, t2i 0.5482 → 0.2894 (LS thì t2i +0.028). Không có một calibration cố định dùng được cho cả hai → vòng 2 chọn calibration trên Q_val. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **OPQ-lite và lọc 1 bit + tinh 3 bit không thắng ở cùng bộ nhớ:** OPQ-lite dbp 0.6454 (1 bit) so với PQ 0.8105 (thắng joint ở t2i 1 bit không lặp lại); F03 dbp bằng đúng 3 bit (0.9700) dù tốn 4 bit bộ nhớ, thua 4 bit (0.9846). E08 với pca không hợp lệ (ngưỡng 1 bit áp lên mọi chiều, bỏ qua phân bổ bit hỗn hợp); chỉ hàng rand hợp lệ: không có tác dụng. | T2I-1M và DBpedia-1536 (300k item); Q_test 2000 query | `research_plan/RESULTS_R1.md` (phụ lục DBpedia) |

### Vòng 2 (10/12/2026; seed 0; Q_test 2000; t2i 1M d=200, dbp 300k d=1536, msm 1M d=384; nguồn research_plan/RESULTS_R2.md)


#### research
- Tier làm hại rerank / sinh ứng viên. rr100 iso: t2i .7097 vs uniform .8782; msm .8368 vs .9617. joint L để đạt 0.9: t2i 400 vs 100; msm 100 vs 20. r10@L1000: t2i .9569 vs .9994. dbp bão hoà. (K05, L01, L05, L07)
- Tier trên base joint thua joint uniform κ* trên dbp (.9166 vs .9478) và msm (.7353 vs .7836). Stack chỉ thắng t2i (bootstrap +.08 [.0699, .0905]), trượt tiêu chí ≥2 dataset. (M03, S01, S05)
- Drift: trên cụm query mà log chưa thấy, tiers_cal thua u2: t2i .4154 vs .4344; dbp .825 vs .8851; msm .4833 vs .6099. (T01)
- Nhóm query có ≥50% top-10 nằm ở tier thấp thua có ý nghĩa: t2i −.135, dbp −.0289, msm −.2623 (CI không chứa 0). (T07)
- Item làm query (in-modal) thì tier thua: t2i .6511 vs .6694; msm .6294 vs .6981. (T03)
- Log < ~10k query thì tier không thắng uniform trên dbp và msm (msm 1k .5174 vs u .5869). (T02)
- Propensity không cần log đều thất bại: pseudo-query (K06 ≈ uniform), centroid 10k (K09, msm .5776 < u2 .5869), mean_proj / analytic (R04, đều < u2), norm (K02 coverage = ngẫu nhiên; M09 < uniform).
- Gini / skew / hubness không dự báo được thứ hạng lợi ích tier (t2i > msm > dbp); chúng xếp msm đứng đầu. (K01, K03)
- Kênh exact <mq,x> làm giảm r10 ở mọi n và B. msm iso1 .32 → .1338; dbp B1 −.012. Thua cả việc dùng cùng số bit cho code (t2i iso1 .1893 vs .3402). (R01, R02, U06)
- Hệ số float mỗi item trên joint: msm −.1059 (2b), −.121 (1b); dbp +.0015 (nhiễu). Ở msm joint, dùng cùng bit cho code thắng xa (.7724 vs .6633). (M10, Q03)
- Luật σ∂ không dùng được để dự báo khi không có GT hay để chọn cấu hình: t2i iso2 dự báo .6436 vs thực .4225. Regret của formula tới .0175, của val ≤ .0019. (N02, N10)
- Merge / UCB / quota / c-val đều thua uniform ở L ≥ 200. (L01, L02, L06, M04)
- Các knob null (|Δ| < nhiễu): prop×gain (P01), smoothing (P04), số mũ a (P09), β / c của hệ số (Q01, Q02), z-ranking (Q10), dedup log (T09), κ theo tier (S08, M06).

- Kênh exact <mq,x> (R01/R02/U06) thua ở mọi n, B — NHƯNG chạy với cal=none: mã 1 bit có độ lệch thang đo toàn cục, vô hại khi xếp hạng riêng nhưng sai khi cộng với số hạng exact. R10 (kênh + hệ số) lấy lại .3187 trên msm. Kết luận: kênh chưa được thử đúng cách, chưa phải bác bỏ.
- msm joint ở κ=1 bị sàn lỗi do bảng clip Gauss (W18 smoke 50k): mọi số msm joint κ=1 vòng 2 đánh giá thấp joint; dùng hàng κ chọn trên val.
- P01 nhánh prop_x_sqrtgain trên dbp/msm VÔ HIỆU (sqrt của gain âm → NaN); đã sửa code.

### Vòng 3 smoke (10–11/12/2026; **smoke 50k item, seed 0**; V/W/Y/Z là code **trước review** trừ khi ghi khác; nguồn HANDOFF_RESEARCH §4.4, §9.2)

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 11/12/2026 | **Sửa kết luận Deep: "joint+ thắng AVQ-PQ +0.019 ở 2 bit" là số của code cũ, joint+ có thêm 4 bit hệ số (196 vs 192 bit).** Ở cùng bộ nhớ (code đã sửa): joint+ − AVQ-PQ = **+0.005 [−0.0104, +0.0206] (ns) ở 2 bit**, **−0.0216 [−0.0398, −0.0036] ở 1 bit**, −0.0044 (ns) ở 4 bit. joint thường (κ chọn trên val) − AVQ: −0.062 (1 bit), **−0.0346 [−0.052, −0.0186] (2 bit)**, −0.0172 (4 bit). Số cũ joint κ=1 − AVQ 2 bit −0.0264 cũng từ code trước sửa. Phần lớn lợi ích joint+ đến từ hệ số 4 bit + gain (B=1: bỏ hệ số 0.3878 vs 0.4106). | deep 50k (d=96, query ≈ item), seed 0, `bits_total` bằng nhau, T của AVQ chọn trên val {0.1,0.2,0.3} | `research_plan/results_data/r3_local_smoke/w_out_deep50kc.json` W20 (bản sửa); `w_out_deep50k.json` W20 (bản cũ, +0.0194 / −0.0264) |
| 11/12/2026 | **t2i: khi query là item (items-as-queries), joint thua iso:** −0.0884 [−0.0982, −0.0778] ở 1 bit; shrink_safe vẫn −0.0664; 2 bit −0.0072 (ns); joint − pca_recon −0.0467 (1 bit). keep_pass = 0 ở 1 và 2 bit. Deep 1 bit cũng trượt: in-distribution joint − iso −0.0318, cụm chưa thấy −0.117. | t2i 50k (code X đã review); deep 50k sau sửa Q22 | `results_data/r3smoke.json` X20, X06; `r3_local_smoke/x_deep.json` X20 |
| 11/12/2026 | **Ở 8 bit joint thua LVQ / SQ / iso:** dbp joint 0.9921 vs LVQ 0.9970, iso 0.9965, faiss SQ minmax 0.9966; t2i 0.9819 vs LVQ 0.9888, SQ 0.9835. msm 8 bit joint κ=2 0.9744 vẫn dưới iso 0.9864. Lợi thế joint biến mất ở bit cao. | t2i/dbp/msm 50k | `r3smoke.json` V08, V09; `r3_local_smoke/w_out_msm50k.json` W18 |
| 11/12/2026 | **Dự báo mức σ∂ không tham số bị lệch:** deep MAE 0.120, bias +0.119 (đoán cao); t2i Y20 MAE 0.147 (max 0.3276) vs dbp 0.0154; Y07 GT-free t2i 0.2054; Y11 theo k MAE 0.22 (k=1) → 0.05 (k=100) ở deep; Y13 theo d 0.245. Gộp dataset: ρ(−log σ∂) chỉ 0.474 → σ∂ thô không chuyển giữa dataset, phải chuẩn hoá theo gap. Họ PQ/OPQ/AVQ/scalar_joint/scalar_pca không đạt MAE < 0.02 trên deep kể cả LOFO (0.022–0.026). | deep 50k; t2i/dbp 50k; code Y trước review | `y_deep50k.json` Y02, Y11, Y13, Y18, Y20; `r3smoke.json` Y20, Y07 |
| 11/12/2026 | **Batch float GEMM xoá lợi thế tốc độ của mã nén (numpy proxy):** deep float GEMV 159 ns/item nhưng GEMM batch 64 chỉ 5.0 ns/item (vs mã nén ~26–32); t2i GEMM batch 64 3.75 ns/item vs LUT joint 229. Z11: từ batch 16 decode+GEMM ≈ float (1490 vs 1841 QPS-proxy). Mọi kết luận QPS phải chờ kernel SIMD. | numpy proxy, 4 lõi | `z_deep50k.json` Z03, Z11; `r3smoke.json` Z03 |
| 11/12/2026 | **AVQ đặt trong cơ sở joint thua AVQ sau xoay ngẫu nhiên:** 0.309 vs 0.426 (1 bit). "query-aware + score-aware" theo cách này không cộng dồn. | **chỉ synth** d=200 (không có deep/msm) | `r3_local_smoke/v_s200.json` V03, V13 |
| 11/12/2026 | **Hướng W null/âm:** W13 dither trừ hại (t2i 2 bit 0.6253 vs 0.6479; deep 1 bit 0.353 vs 0.3682); W04 Lloyd-Max ≤ uniform (deep 4 bit 0.8532 vs 0.8802); W09 chiều 0 bit = 0 lợi ích; W10 MMSE ±0.0025; W14 xoay khối ≈ 0; W17 đổi tâm |Δ| ≤ 0.013, tâm 0 hại; W02 κ* theo val chỉ +0.0004…+0.0175 trên t2i/dbp (kurtosis joint ≤ 1.01, giả thuyết đuôi nặng không đúng ngoài msm). | t2i/dbp 50k; deep 50k bản `c` | `r3smoke.json` W02–W17; `w_out_deep50kc.json` W04, W13, W17 |
| 11/12/2026 | **X10 "chỉ trung bình query" (log-free) không thay được joint:** t2i 1 bit 0.2949–0.2986 vs joint 0.3579, iso 0.3179. X12 t2i Sq = moment item: joint_itemsq −0.0799, pca_qaware − pca_recon −0.0417. | t2i 50k | `r3smoke.json` X10, X12 |
| 11/12/2026 | **Hai mã / cascade không cùng bộ nhớ:** Z18 1 bit + lọc 4 bit r10 0.877 vs một mã 2 bit 0.656 nhưng 480 vs 192 bit/item; Z07 cascade 0.93–0.99 vs 0.72–0.92 nhưng 480 vs 96 bit; nhánh 2 bit của Z07 t2i bị skip. Không dùng làm kết luận. Z20 joint+ − PQ (+0.0776 deep 2 bit) có +4 bit và thiếu AVQ/OPQ → chưa phải số bài. | deep/t2i 50k | `z_deep50k.json` Z18, Z07, Z20; `r3smoke.json` Z07, Z20 |
| 11/12/2026 | **Đáng ngờ (chưa giải quyết):** V06 hàng `rabitq` trùng từng số với `iso_fixedclip+unbiased32` (t2i 0.3137, dbp 0.7994): cần review xác nhận không phải alias. | t2i/dbp 50k | `r3smoke.json` V06 |

### Wave 1 và Level 1 (bổ sung audit cuối; nguồn HANDOFF_RESEARCH §2.1, §2.2, §9.1, §9.3)

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 10/12/2026 | **H★1 bị bác bỏ:** ở t2i 2 bit chỉ 3–4/9 phương pháp có r_perm − r_act ≥ 0.05 (joint_qaware 0.050/0.056, joint_bnd 0.055/0.061, pca_qaware 0.054, pca_recon 0.042/0.056); 3 bit không phương pháp nào. Coupling trên dữ liệu thật nhỏ hơn synth cỡ 10 lần (synth rand 3 bit r_perm 0.810 vs r_act 0.322; thật dbp 2 bit −0.025…+0.024). | w1r t2i/dbp, κ=1, seed 0/1 | `research_plan/results_data/wave1_aggregate.json` (decomposition) |
| 10/12/2026 | **H★3, H★4, H★5 bị bác bỏ:** κ* = 1 ở t2i B ≥ 2 (18/20 seed-case, J03); RC-Clip không giúp rand; π giải tích thua uniform (t2i joint 2 bit 0.452 vs 0.506). | w1r; vòng 1 | `wave1_aggregate.json`; `RESULTS_R1.md` J03 |
| 10/12/2026 | **Level 1 T3 (Jensen) bị bác bỏ:** phương sai sai số không đồng nhất lại *giảm* false positive (11186 → 5329, lognormal sd=2); sim3 σ=0.4: hetero 0.156 vs homo 0.429. Dither trừ không có tác dụng ở B ≥ 2 (chênh ≤ 0.035, sim1b). | synth Level 1, 1 seed | HANDOFF_RESEARCH §2.1, §9.3.1 [TR 14:50, 15:13] |
| 10/12/2026 | **MSE thấp ≠ recall cao (repo cũ E1b T2I, 1 bit):** pca_qaware MSE thấp hơn rand 30% (1.11e-3 vs 1.58e-3) nhưng recall thấp hơn 26% (0.130 vs 0.175); joint_qaware MSE thấp nhất (7.6e-4) nhưng recall 0.202 < iso_geomean 0.257. | dữ liệu E1b repo cũ | HANDOFF_RESEARCH §9.3.1 [TR 14:50] |

### Vòng 1, B02 dbp (về muộn, 11/12/2026; dbp 300k, seed 0; nguồn `research_plan/results_data/r1.json`, khoá `B02|dbp_n300000|0`)
- Chọn κ riêng theo từng mức bit (trên Q_val) so với một κ chung: joint 2 bit 0,9491 so với 0,94765 (+0,0015, nằm trong nhiễu dbp ±0,004); 3 bit 0,9705 so với 0,97195 (−0,0015). pca_qaware tương tự. Kết luận: knob vô dụng trên dbp. Trên t2i, κ* = 1 trong 18/20 trường hợp, xem RESULTS_R1.

### Vòng 1: B03, H05 dbp, J09 t2i (đã về từ lâu nhưng chưa từng được ghi; phát hiện ở lần đối chiếu máy móc 11/12/2026)
Nguồn: `research_plan/results_data/r1.json`, khoá `B03|t2i|0`, `B03|dbp_n300000|0`, `H05|dbp_n300000|0` và `J09|t2i|0`. Chi tiết trong addendum của `RESULTS_R1.md`.
- **B03** (κ riêng cho 8 nhóm chiều, 2 bit):
  - t2i: joint 0,5087 → 0,5084; rand −0,0048.
  - dbp: joint +0,0037, pca +0,0053, rand −0,0058.
  - Chênh lệch nằm trong nhiễu và trái dấu nhau. Phần dương trên dbp chỉ bằng lợi ích của một κ chung (J03). Kết luận: knob vô dụng. Như vậy cả ba cách tinh chỉnh κ (B01 lưới mịn, B02 theo mức bit, B03 theo nhóm chiều) đều âm.
- **H05 dbp** (anisotropic PQ): r10 giảm đều khi η tăng. Ở 2 bit: 0,8982 (η=0) → 0,8505 (η=9); 1 bit tương tự. Kết quả âm trên cả hai dataset, nhưng nghi lỗi cài đặt vì trái với ScaNN. Baseline AVQ chuẩn là `baselines.py` (V01).

### Vòng 3 đầy đủ (11/12/2026; nguồn `results_data/r3.json`, báo cáo `RESULTS_R3.md`)
- Deep thua AVQ ở cùng byte: V20 2 bit −.018/−.012, 3 bit −.022/−.017; Z01 1 bit −.05. Mức anisotropic (V11) thu hẹp phần lớn khoảng cách (+.055/+.058).
- Luật σ∂ dạng đóng không tham số lệch +.09 đến +.23 (Y02); lỗi do công thức đóng, không do phi Gauss (Y19 mô phỏng Gauss lệch ≤ .047). Độ phủ khoảng dự báo .16–.76 (Y16).
- Stress và cơ sở cũ thất bại trên t2i, deep (X05, X07); deep 1 bit mất tới .236.
- joint dễ vỡ khi lượng tử LUT fast-scan (Z08): LUT 8 bit mất tới .036 (dbp 2 bit), 4 bit sụp; rand bền.
- Trong proxy numpy, quét mã nén chậm hơn GEMV float 2–3× (Z03, Z11); LUT byte không tăng theo luồng (Z15).
- Cảnh báo: so sánh dbp với AVQ ở vòng 3 không cùng bộ nhớ (2292 vs 1662 bit); lưới T của AVQ ở V20 thiếu 0.1. Sửa trong vòng 4 (AA).

### Vòng 4 đầy đủ (13/12/2026; nguồn `results_data/r4.json.gz`, báo cáo `research_plan/RESULTS_R4.md`)
- **Deep thua bền ở AA20** (5 seed): 1 bit −.036 [−.051,−.020], 2 bit −.023 [−.036,−.012]. Một phần do bộ chọn của joint+ là greedy theo tầng chứ không lấy cấu hình tốt nhất trên Q_val (mất ≈.045 ở deep 1 bit trên 3/5 seed).
- dbp: ma trận toàn cục cộng 504 bit/item (+14–15%) ở 300k; hoà vốn ≈ 9M item. Cần cơ sở có cấu trúc/hạng thấp.
- Thông lượng IVF bị probing và rerank chi phối, nên tiêu chí thông lượng là bằng chứng yếu (S17); dbp 4 luồng joint+ 8.5 vs PQ 16.6 q/s (S18).
- Họ AE (tinh chỉnh): 0 KEEP; AB: không đạt tiêu chí họ. AB14–16 (dữ liệu tổng hợp) AVQ thua .34 ngay cả không dịch chuyển: nghi lỗi (S14).
- Tier theo độ phổ biến (AE15) tăng r10 +.07–.12 nhưng làm recall sau rerank của t2i rơi .96→.73; chi phí tier-id chưa thấy trong hàng (S20).
- Baseline có thể còn yếu: T của AVQ chạm biên dưới lưới, OPQ chỉ học trên 20k item (S3). Phần chéo dataset (AB13, AC07/AC20) chưa được tính (S15).

