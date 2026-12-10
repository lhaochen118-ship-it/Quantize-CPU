# Positive: kết quả nghiên cứu của dự án Quantize

Chưa có. Ghi kết quả dương tính (cấu hình quantize giữ chính xác, tăng tốc đo được, …) vào đây.

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 10/12/2026 | **σ∂ dự báo recall tốt hơn MSE** trên mọi bộ dữ liệu tổng hợp: Spearman(σ∂, 1 − recall@10) trung vị 0.985 (thấp nhất 0.965), so với MSE trung vị 0.768 (thấp nhất 0.507) và MSE-top trung vị 0.913. σ∂ > MSE ở 32/32 bộ. | **Chỉ dữ liệu tổng hợp** (`synth:d=64,n=100000`; overlap ∈ {0,.3,.7,1} × aq ∈ {.5,1.5} × lognorm ∈ {0,.5} × rank_q ∈ {full,8}). Mỗi bộ 56 cấu hình = 7 phương pháp × κ ∈ {1,2} × B ∈ {2,3} × seed {0,1}. 2000 query test; σ∂ trên 1000 query. Chưa kiểm trên dữ liệu thật. | Wave `w1s` Kaggle CPU (32 phiên, 128 job rc = 0), `sa_runs/core_sweep.py` + `aggregate.py`, commit 9d2a6be |
| 10/12/2026 | **RC-Clip (κ = 2) tăng recall@10 mạnh cho bộ lượng tử hoá không đẳng hướng.** κ* chọn trên Q_val, so với κ = 1 trên Q_test: rand +0.159 (B=2) / +0.188 (B=3), CI 95% > 0 ở 98% / 88% cấu hình; joint_qaware +0.219 / +0.226; pca_qaware +0.179 / +0.196; joint_bnd +0.218 / +0.228. | Như dòng trên; lưới κ chỉ {1, 2} (lưới đầy đủ 0.75–3 chạy ở wave dữ liệu thật). Bootstrap ghép cặp theo query (2000 lần). | như trên |
