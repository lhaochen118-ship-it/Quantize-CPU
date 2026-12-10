# Negative: kết quả nghiên cứu của dự án Quantize

Chưa có. Ghi hướng đã thử mà không hiệu quả (kèm số) vào đây để không thử lại.

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 10/12/2026 | **RC-Clip không giúp bộ lượng tử hoá đẳng hướng** (iso_identity, iso_whiten, iso_geomean_ridge; clip co giãn theo ‖y‖ từng vector): κ* = 1 ở 100% cấu hình, tức κ = 2 luôn kém hơn trên Q_val. | Dữ liệu tổng hợp, κ ∈ {1, 2}, B ∈ {2, 3}; 64 cấu hình mỗi phương pháp × B. Chưa thử κ < 1 (wave thật có 0.75). | Wave `w1s`, như ở `positive_findings` |
| 10/12/2026 | **Trọng số chiều theo biên (`joint_bnd`, tương tự Pair-DP) không hơn `joint_qaware`:** recall@10 trung bình tại κ* 0.794 so với 0.792 (B=2), 0.844 so với 0.842 (B=3). Khớp với pilot âm tính của V1.0 (Pair-DP 0.5232 so với DP toàn cục 0.5244). | Dữ liệu tổng hợp như trên. | Wave `w1s` |
