# Positive: kết quả nghiên cứu của dự án Quantize

Chưa có. Ghi kết quả dương tính (cấu hình quantize giữ chính xác, tăng tốc đo được, …) vào đây.

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 10/12/2026 | **σ∂ dự báo recall tốt hơn MSE** trên mọi bộ dữ liệu tổng hợp: Spearman(σ∂, 1 − recall@10) trung vị 0.985 (thấp nhất 0.965), so với MSE trung vị 0.768 (thấp nhất 0.507) và MSE-top trung vị 0.913. σ∂ > MSE ở 32/32 bộ. | **Chỉ dữ liệu tổng hợp** (`synth:d=64,n=100000`; overlap ∈ {0,.3,.7,1} × aq ∈ {.5,1.5} × lognorm ∈ {0,.5} × rank_q ∈ {full,8}). Mỗi bộ 56 cấu hình = 7 phương pháp × κ ∈ {1,2} × B ∈ {2,3} × seed {0,1}. 2000 query test; σ∂ trên 1000 query. Chưa kiểm trên dữ liệu thật. | Wave `w1s` Kaggle CPU (32 phiên, 128 job rc = 0), `sa_runs/core_sweep.py` + `aggregate.py`, commit 9d2a6be |
| 10/12/2026 | **RC-Clip (κ = 2) tăng recall@10 mạnh cho bộ lượng tử hoá không đẳng hướng.** κ* chọn trên Q_val, so với κ = 1 trên Q_test: rand +0.159 (B=2) / +0.188 (B=3), CI 95% > 0 ở 98% / 88% cấu hình; joint_qaware +0.219 / +0.226; pca_qaware +0.179 / +0.196; joint_bnd +0.218 / +0.228. | Như dòng trên; lưới κ chỉ {1, 2} (lưới đầy đủ 0.75–3 chạy ở wave dữ liệu thật). Bootstrap ghép cặp theo query (2000 lần). | như trên |
| 10/12/2026 | **σ∂ dự báo recall trên dữ liệu thật (DBpedia-1536):** Spearman(σ∂, 1 − recall@10) = 0.9986 trên 462 cấu hình, so với MSE 0.955 và MSE-top 0.805. | DBpedia-OpenAI-1536, 890K item, 2000 query test (σ∂ trên 1000). 9 phương pháp × B ∈ {1,2,3,4} × seed {0,1} × κ ∈ {0.75…3}. Kết quả tạm: 66/72 job core dbp; T2I chưa về. | Wave `w1r` (Kaggle CPU), `aggregate.py` |
| 10/12/2026 | **RC-Clip có lợi trên dữ liệu thật, nhưng chỉ ở basis không đẳng hướng có phân bổ bit hỗn hợp và B thấp.** κ* chọn trên Q_val: joint_qaware +0.011 (B=1), +0.0055 (B=2), +0.002 (B=3); pca_qaware +0.012/+0.008 (B=1), +0.007/+0.005 (B=2); joint_bnd +0.009 (B=1–2); pca_recon +0.008 (B=1). CI 95% > 0 ở cả 2 seed tại B ≤ 2. κ* ∈ {1.25, 1.5}. | DBpedia-1536 như trên; bootstrap ghép cặp theo query. Biên độ nhỏ hơn rất nhiều so với dữ liệu tổng hợp (+0.16…+0.23). | Wave `w1r` |
| 10/12/2026 | **σ∂ trên T2I-1M:** Spearman(σ∂, 1 − recall@10) = 0.998 trên 504 cấu hình (MSE 0.963, MSE-top 0.876). Cùng với DBpedia (0.9986): σ∂ là đại lượng dự báo recall tốt nhất trên cả 2 bộ thật. | T2I-1M (d=200), 2000 query test; như dòng DBpedia. | Wave `w1r` hoàn tất phần core |
| 10/12/2026 | **RC-Clip trên T2I-1M chỉ có lợi ở B=1** cho phương pháp không đẳng hướng: joint_qaware +0.020/+0.021, joint_bnd +0.018/+0.024, pca_qaware +0.015/+0.015, pca_recon +0.019/+0.015 (κ* 1.5–3), CI > 0 ở cả 2 seed. B ≥ 2: κ* = 1 (không lợi). | T2I-1M; κ chọn trên Q_val. | Wave `w1r` |
| 10/12/2026 | **BTQ-item (propensity thực nghiệm, 90k query hiệu chuẩn, κ=1) thắng uniform lớn trên T2I-1M:** recall@10 joint_qaware 0.610 so với 0.506 (2 bit), 0.764 so với 0.700 (3 bit); rand 0.563 so với 0.413 (2 bit); iso 0.565 so với 0.420 (2 bit). Ở 1.5 bit, joint 0.473. Propensity giải tích (an_pi) kém hơn nhiều (0.452 ở joint 2 bit). | T2I-1M, base × κ=1 × seed {0,1}; kế hoạch tier chọn trên Q_val; trung bình 2 seed. **Đánh đổi:** xem negative_findings (rerank). | Wave `w1r`, `btq.py` |
| 10/12/2026 | **Basis truy vấn chung (joint_qaware) thắng ổn định ở cùng số bit:** 2 bit t2i 0.5087 so với rand 0.4139 / iso 0.4223; dbp 0.9422 so với 0.886. Ổn định khi bootstrap item (J01) và n = 100k–1M (G01); CVaR10 gấp đôi (J07: 0.218 so với 0.096); trên mặt Pareto bộ nhớ dù tính cả side info (I08). Ngoại lệ: dbp ≤ 32 chiều thì iso thắng (G02). | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **Một số thực mỗi vector (rescale, chọn trên Q_val):** t2i joint 2 bit 0.5087 → 0.5473, iso 2 bit +0.029, iso 3 bit +0.037; dbp iso 2 bit +0.013, joint chỉ +0.001 (E02/E03). Với pca trên dbp, dạng unbiased làm hại (−0.011 ở 1 bit), LS có lợi. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **Hệ số khuếch đại học theo từng chiều (ridge 1e-3, E09):** dbp joint 2 bit +0.009, pca +0.009; t2i joint +0.013, pca +0.016. Lưu ý: ridge tốt nhất nằm ở biên lưới. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **IVF residual coding trên t2i (H08):** joint 2 bit 0.5804 so với 0.5087; kết hợp tier (I09) đạt 0.6613, cao nhất vòng 1 ở 2 bit không rerank. Trên dbp gần 0 (joint +0.0015) và làm hại rand/iso ở 1 bit. Chưa tính chi phí id centroid. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **σ∂ xếp hạng cấu hình tốt hơn MSE (A05):** proxy 50 query × 5% item: Spearman 0.9865 (dbp) / 0.9869 (t2i), MSE 0.900 / 0.756, proxy r10 rẻ 0.972 / 0.977. **A03:** z = σ∂/gap có Spearman −0.9955 / −0.9910 trên 20 cấu hình. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **Co Σ_q (Ledoit-Wolf, C04) cứu log query nhỏ:** dbp 100 query 0.0001 → 0.9335 (90k: 0.9422); dbp 1k 0.9403; t2i 100 query 0.199 → 0.457. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **Cho phép chiều 0 bit ở 1 bit (C08):** dbp 0.8671 so với 0.4910; t2i 0.2032 so với 0.1231. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **Moment từ 10% item đủ (J05):** dbp 0.9419 so với 0.9422; t2i 0.5064 so với 0.5087. | T2I-1M (d=200) và DBpedia-1536 (300k item); Q_test = 2000 query; CI95 toàn độ rộng ≈ 0.012–0.017 | `research_plan/RESULTS_R1.md` (vòng 1, 183 khoá đủ dữ liệu) |
| 10/12/2026 | **joint_qaware thắng PQ (xoay ngẫu nhiên, 8 bit/mã con) ở cùng số bit trên cả hai dataset (H01):** dbp 0.8671 so với 0.8105 (1 bit), 0.9422 so với 0.8979 (2 bit); t2i 0.5087 so với 0.4468 (2 bit). Đuôi phân phối: CVaR10 dbp 0.828 so với rand 0.742 (J07). | T2I-1M và DBpedia-1536 (300k item); Q_test 2000 query | `research_plan/RESULTS_R1.md` (phụ lục DBpedia) |
- **Sàn lỗi MSMARCO là do bảng clip Gauss (10/12/2026, smoke vòng 3 họ W, msm 50k item):** điểm chọn và điểm ngẫu nhiên bị clip như nhau (5,1% vs 5,2% ở 2 bit), kurtosis toạ độ thấp; nhưng bảng clip Gauss giả định tỉ lệ vượt ~6e-5 ở 8 bit → phần lỗi do clip tăng từ 27% (1 bit) lên 79% (8 bit), RMSE điểm gần như phẳng từ 6 đến 8 bit. κ chọn trên Q_val (1,8) hoặc "joint+" (clip chọn trên val + gain + hệ số 4 bit) gỡ sàn: r10 4 bit 0,783 → 0,933. **Sửa (audit cuối 11/12):** 0,9328 là joint+ code trước sửa, có +4 bit (388/772/1540 so với 384/768/1536); nhánh cùng bộ nhớ "joint+ bỏ hệ số" (1536 bit) vẫn đạt 0,9316 (W19, `research_plan/results_data/r3_local_smoke/w_out_msm50k.json`), nên kết luận đứng được ở cùng bộ nhớ. Ở 8 bit joint κ=2 (0,9744) vẫn dưới iso (0,9864) (W18). Mới là smoke 50k, seed 0; chờ số 1M.

### Vòng 2 (10/12/2026; seed 0; Q_test 2000; t2i 1M d=200, dbp 300k d=1536, msm 1M d=384; nguồn research_plan/RESULTS_R2.md)


#### precision
- Cơ sở joint_qaware thắng PQ / LVQ / ext-RaBitQ-like cùng số bit, cả 3 dataset. B2 r10: t2i .5383 vs PQ .4458; dbp .9478 vs .898; msm .7836 vs .5958. B1: .2469 vs .1923, .8789 vs .8104, .5553 vs .2554. (S03; U10: joint luôn là base tốt nhất)
- Hệ số float mỗi item trên uniform iso/rand ở B=2–4 giúp cả 3 dataset. iso 2b: +.0254 t2i, +.0137 dbp, +.013 msm. Lợi ích đạt đỉnh ở B2–3 rồi giảm; ở 1b ≈ 0. (M10, Q09, U03)
- Lượng tử hoá hệ số đó còn 4 bit không mất gì: iso2 .4487 / .9006 / .5995 vs 32 bit .4479 / .9008 / .5999. Chi phí phụ giảm 8×. (Q06)
- Affine fit từ 50 query ≈ từ 5000 query: t2i .5472 / .5473; dbp .8797 / .8817; msm .628 / .6317. (M08)
- Trên dbp iso (1,3,.5), calib không float (tier_unb .886, affine .8813) lấy lại 97% / 95% lợi ích của item_unb (.8919) so với none (.6773). (M03)

#### research / precision
- Tier theo propensity + calib (iso, r10 trên code) thắng uniform+factor trên t2i và msm ở 2–5 bit. Ví dụ ở 2/3/4/5 bit: t2i +.1279 / +.0562 / +.0376 / +.0195; msm +.0355 / +.0276 / +.0221 / +.015. Không thắng trên dbp (−.0089 / +.0006 / +.0009 / +.0004). (U05, M03, K05)
- Khi cắt PCA d về 32–64 chiều, tier+calib thắng lớn trên cả 3 dataset, kể cả dbp (iso r32 +.2301, r64 +.142, r128 +.0039). "dbp không có lợi" ở full d là do bão hoà. (U02)
- Quy tắc chọn an toàn trên val ({uniform, tier} × calib) không thua uniform tốt nhất ở bất kỳ dataset nào. Thắng t2i (iso .5847 vs .4479), msm iso (.6354 vs .5999); dbp tự chọn uniform+unb. (K05, S01)
- Lợi ích tier chịu được nhiễu propensity 0.5: t2i .5548 vs u .4096; msm .6159 vs .5325. (T04)
- Log GT lấy từ code 4-bit tốt ngang log exact (30k): t2i .5565 / .5605; dbp .8872 / .8876; msm .613 / .6146. (T08)
- Item mới (cold start): gán propensity bằng kNN lấy lại phần lớn mất mát: t2i .5682 (zero .5355, full .5758); msm .6208 (zero .6002, full .6354). dbp nằm trong nhiễu. (P05)
- IVF residual + tier (code r10): t2i joint .6793 vs u .5802; msm joint .8045 vs .78. Rerank thấp hơn. Chưa tính chi phí id centroid. (S09)
- Oracle propensity cho thấy dư địa: (1,3,.5) đạt t2i .6593, dbp .9415 (> u2+unb .9008), msm .7451. Nút thắt là ước lượng propensity (Spearman learn→test chỉ .29–.32). (P10, K01)


### Vòng 3 smoke (10–11/12/2026; **smoke 50k item, seed 0**; V/W/Y/Z là code **trước review** trừ khi ghi khác; nguồn HANDOFF_RESEARCH §4.4, §9.2)

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 11/12/2026 | **Deep, cùng bộ nhớ (code W đã sửa theo review): joint+ thắng AVQ-PQ (T chọn trên val) ở 1.5 bit +0.0514 [+0.0344, +0.0692] và 3 bit +0.0372 [+0.025, +0.0492]; OPQ thua joint+ ở mọi B.** Ở 2 bit chỉ +0.005 (ns), 1 bit thua (xem negative). Cảnh báo: B=1.5 và 3 là chỗ PQ có `pq_dim_padded` 108 cho 96 chiều, cần kiểm lại. | deep 50k (d=96), seed 0, `bits_total` hai bên bằng nhau (144/288), CI 95% bootstrap | `research_plan/results_data/r3_local_smoke/w_out_deep50kc.json`, W20, contrast `joint+ - avq_pq (best baseline on Q_val)` |
| 11/12/2026 | **msm: clip chọn trên val gỡ sàn lỗi ở cùng bộ nhớ:** "joint+ bỏ hệ số" (1536 bit) 0.9316 so với joint κ=1 0.7826 ở 4 bit; qclip theo phân vị (t=0.1–0.3) tốt hơn κ cố định ở mọi B; κ tối ưu val 1.8 ở B=1–4. Phần lỗi do clip trên item chọn 0.422 → 0.001 (κ=1 → 2, 4 bit). | msm 50k (d=384), seed 0, code W trước sửa | `r3_local_smoke/w_out_msm50k.json`, W18, W19, W02 |
| 11/12/2026 | **σ∂ là công cụ xếp hạng rất mạnh:** deep Spearman(σ∂ val, recall) 0.978, z = σ∂/gap 0.990, MSE ngẫu nhiên 0.866 (29 cấu hình, 7 họ; PQ-like: σ∂ 0.943 vs MSE 0.60). t2i Y01 0.9985; Y18 within-dataset 0.9984 dbp / 0.9981 t2i vs MSE 0.9153/0.964. Gộp 3 dataset: ρ(−z) 0.996. | deep 50k ([R3L]); t2i/dbp 50k (r3smoke); code Y trước review | `r3_local_smoke/y_deep50k.json` Y01, Y18; `results_data/r3smoke.json` Y01, Y18 |
| 11/12/2026 | **Dự báo mức σ∂ dùng được sau hiệu chỉnh LOFO:** deep MAE 0.009 (max 0.034); t2i 0.0103, dbp 0.0024; query lượng tử hoá dùng lại đường float MAE 0.009 (deep). Dạng không tham số thì hỏng (xem negative). | như trên | `y_deep50k.json` Y02, Y17; `r3smoke.json` Y20 |
| 11/12/2026 | **Quét mã nén joint ≈ chi phí PQ-LUT (numpy proxy):** deep joint 1 bit 31.7 ns/item, rand 26.5, PQ 8-bit LUT 27.9, PQ4 cặp 26.1; t2i joint 2 bit 229 ≈ iso 218 ≈ PQ 224 ns/item. joint không đắt hơn PQ khi quét. | proxy numpy, không SIMD; deep 50k, t2i 50k, 4 lõi | `r3_local_smoke/z_deep50k.json` Z03; `r3smoke.json` Z03 |
| 11/12/2026 | **IVF + joint 2 bit:** deep IVF1024 nprobe 32 + rr100 p50 0.28 ms, r10 0.95 (float exact 0.83 ms); t2i IVF1024 nprobe 64 + rerank 1.44 ms, r10 0.968 (float 2.50 ms). | numpy proxy, smoke 50k | `z_deep50k.json` Z19; `r3smoke.json` Z19 |
| 11/12/2026 | **X (code đã review): joint bền dưới query shift trên dbp:** keep_pass 1 ở 1 và 2 bit; joint − iso ở 1 bit +0.083 test, +0.0856 noise 0.3, +0.0676 items-as-queries, +0.1016 stress. X03 shrink giữ 97–98% lợi ích (dbp), ≥ 99.8% (t2i). Deep 2 bit đạt tiêu chí (lỗ xấu nhất 0.0037). | dbp/t2i 50k; deep 50k sau sửa Q22 | `r3smoke.json` X20, X03; `r3_local_smoke/x_deep.json` X20 |
| 11/12/2026 | **Phụ trợ nhỏ có lợi:** W11 gain theo chiều (lưới ridge mở rộng) t2i 1 bit +0.0335, 2 bit +0.0114, dbp 1 bit +0.0176 (ridge tốt nhất vẫn ở biên lưới 1e-6); W05 companding t2i 3 bit +0.0092; Z17 rerank bằng mã 8 bit ≈ float (0.845 vs 0.8498); Z13 thêm 10% item với basis cũ không mất (0.6432 vs 0.6479); V10 LUT 8 bit gần như không mất (0.3433 vs 0.3438). | t2i/dbp 50k, code trước review | `r3smoke.json` W11, W05, Z17, Z13, V10 |
| 11/12/2026 | **Ngân sách phụ nên đổ vào code:** dùng 32 bit phụ ở t2i 1 bit: thêm 32 bit code 0.4215, so với giữ 1 toạ độ exact 0.3605 và giữ norm float 0.3703. | t2i 50k | `r3smoke.json` W07, W16 |
| 11/12/2026 | **joint thắng ở 4 bit so với LVQ / SQ:** dbp 0.9856 vs LVQ 0.9557, SQ val 0.9584; t2i 0.8795 vs 0.8481 / 0.8343 (ở 8 bit thì thua, xem negative). | t2i/dbp 50k | `r3smoke.json` V08, V09 |
| 11/12/2026 | **H29 xác nhận:** trên query ID joint không thua pca_recon; dbp X20 joint − pca_recon +0.0123 [0.0086, 0.0159]. Deep X12: Sq ≈ Sxu (Frobenius cosine 0.9995), subspace joint trùng PCA (overlap top-12 0.979) → giải thích joint ≈ PCA trên deep. | dbp 50k; deep 50k | `r3smoke.json` X20; `x_deep.json` X12 |

### Wave 1 và Level 1 (bổ sung audit cuối; nguồn HANDOFF_RESEARCH §2.1, §2.2, §9.1, §9.3)

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 10/12/2026 | **H17 vế 1 xác nhận (đã sửa số):** ở κ=1 corr_se_top100 âm ở mọi hàng (139/139): t2i −0.021…−0.359, dbp −0.067…−0.785, càng âm khi B càng nhỏ. Ở κ ≥ 2 có 321/973 hàng dương, khớp cơ chế "clip tạo coupling âm". Số cũ "−0.05 đến −0.51" sai. | w1r, t2i + dbp, seed 0/1 | `research_plan/results_data/wave1_aggregate.json` (audit lần 3 tính lại) |
| 10/12/2026 | **H★2 có điều kiện:** vế 1 đúng (Spearman σ∂ dbp 0.9986/469 cấu hình, t2i 0.9982/504); vế 2 (hơn MSE ≥ 0.2) chỉ đúng với proxy rẻ (A05: chênh 0.09–0.23), sai trên toàn cấu hình (MSE 0.956/0.963). | w1r; vòng 1 A05 | `wave1_aggregate.json` predictors; `RESULTS_R1.md` A05 |
| 10/12/2026 | **Level 1 (synth, sim5/sim5b): bit theo item thắng lượng tử đều:** sim5 (2 bit trung bình) uniform 0.363 → tách 1/6 tại 20% 0.585–0.594; sim5b (chuẩn 1, 2 bit): π thực nghiệm 0.824, π giải tích 0.759, theo norm 0.232, đều 2 bit 0.364, đều 3 bit 0.575. | synth Level 1, 1 seed | HANDOFF_RESEARCH §2.1 (I4), §9.3.1 [TR 14:50, 15:13]; `research_plan/sims/` |
| 10/12/2026 | **Level 1 sim4:** tỉ số cơ sở joint = 1.000000, cả 2000 ma trận A ngẫu nhiên ≥ 1; cận nuclear² f(geomean) 77.594 (identity 119.89, whitening 137.78). Đã biết, không phải novelty. | synth Level 1 | HANDOFF_RESEARCH §9.3.1 |

### Smoke vòng 3, V01: baseline AVQ-PQ trung thực, cùng bộ nhớ (11/12/2026; t2i 50k item, seed 0, Q_test 2000, T của AVQ chọn trên Q_val; nguồn `research_plan/results_data/r3smoke.json`, khoá `V01|t2i_n50000|0`)
- Ở 2 bit/chiều (400 bit/item, codebook tính riêng vào `bits_total`): joint 0,6479 và joint+ 0,6634 (hệ số 8 bit lấy từ ngân sách mã) so với AVQ-PQ 0,6229. Chênh lệch +0,025 và +0,040.
- Ở 1 bit: joint+ 0,3963 so với AVQ-PQ 0,3825 (+0,014). joint thường 0,3755 thua AVQ 0,007, nằm trong nhiễu.
- Đây là lần đầu có so sánh cùng bộ nhớ, có tune baseline, trên t2i. Mới là smoke 50k; chờ số full 1M và các dataset khác (V01 dbp chưa về).

### Câu hỏi mở từ vòng 1: J09 t2i (11/12/2026; nguồn `r1.json`, khoá `J09|t2i|0`)
- Tier dùng propensity thực nghiệm: càng nhiều query hiệu chuẩn càng tốt. Tốt nhất ở 90k query, kp=30: r10 0,5521, so với 0,4478 ở 10k query, kp=10.
- J09 không có baseline khớp cấu hình (propensity giải tích trong cùng `Tiers(levels=(1,3))`). J06 (giải tích 0,5238, oracle 0,5482) dùng cấu hình khác, nên chưa thể kết luận là dương. Cần một run so sánh khớp cấu hình. Trên dbp, J09 thua xa uniform.

### Vòng 3 đầy đủ (11/12/2026; nguồn `results_data/r3.json`, báo cáo `RESULTS_R3.md`)
- joint+@eq thắng baseline tốt nhất chọn trên Q_val ở cùng `bits_item` trên 4/5 dataset (V20): t2i 2 bit +.041/+.037 (2 seed), msm 1 bit +.083 [CI .073, .092]. Lặp lại dưới IVF residual (Z01/Z02).
- joint+@eq thắng RaBitQ 1 bit trên cả 5 dataset (V06, msm .5893 vs .3219); thắng ext-RaBitQ, LVQ/SQ 4 bit, PQ 16 centroid (V07–V10).
- σ∂ xếp hạng recall qua mọi họ mã (Y01, Spearman ≥ .989 trên 5 dataset); LOFO MAE < .02 trên 5 dataset (Y02). MSE sai thứ tự AVQ vs PQ 10/10 (Y03).
- Shrinkage chọn trên val cứu log nhỏ (X01/X11): t2i 2 bit, 100 query .462 vs .199.
- joint mã hoá nhanh hơn AVQ 50–100×, học .03 s vs 58–101 s (Z04).
| 12/12/2026 | **(Tạm thời, seed 0) AA20: joint+ thắng AVQ-PQ chọn trên Q_val, cùng `bits_total`**, có ý nghĩa ở cả 6 ô: t2i 1/2 bit +.022/+.049, msm +.045/+.053, hpq +.077/+.045 (CI không chứa 0). Thắng OPQ +.05 đến +.22. | t2i/msm/hpq 1M, Q_test 2000, seed 0 | `research_plan/HANDOFF_RESEARCH.md` §10.1 |
| 12/12/2026 | **(Tạm thời, seed 0) AA11 bóc tách:** bước cơ sở joint + water-filling đóng góp nhiều nhất (msm +.33, hpq +.12, t2i +.024 ở 1 bit), clip trên Q_val +.02–.03 ở cả 3 dataset; gain và hệ số chỉ thêm +.01–.02 (≈0 trên msm). | t2i/msm/hpq 1M, B=1 | §10.2 |

### Vòng 4 đầy đủ (13/12/2026; nguồn `results_data/r4.json.gz`, báo cáo `research_plan/RESULTS_R4.md`)
- **AA20 gộp 5 seed, joint+ vs baseline tốt nhất chọn trên Q_val, cùng `bits_total`** (Δ r10, CI query+seed): t2i 1/2 bit +.0135 [.007,.021] / +.0554 [.046,.065]; msm +.0451 / +.0493; hpq +.0712 / +.0454; dbp 300k +.0533 (vs OPQ, 1 bit) / +.0492 (vs AVQ, 2 bit). Không seed nào đảo dấu. Claim chính đứng trên 4/5 dataset.
- Phần lớn lợi ích không đến từ dịch chuyển query: không có log query, joint+ vẫn thắng AVQ trên msm, hpq, dbp (AA17, AB17, AB19); cơ sở joint + phân bit gánh phần chính. Chỉ t2i cần log.
- Luật recall xếp hạng mọi họ mã (LOFO .003–.017; phân bit lý thuyết cách greedy ≤ .0031; chọn κ không nhãn regret ≤ .001), nhưng không chuyển giữa dataset/B (.022–.029).
- Hệ thống: joint+ quét nhanh ngang PQ-LUT cùng engine; cần ít hơn 2–5× lần đọc float để đạt recall 95% sau rerank; dừng sớm theo bit-plane nhanh 1.3–3.6×.
- Deep cứu được: dịch chuyển có kiểm soát +.09/+.10 (AB02), co về Σ_x +.053 (AE04), clip thực nghiệm +.034 (AE08), cơ sở PCA ở 2 bit .5769 vs AVQ .5715 (AA10).

