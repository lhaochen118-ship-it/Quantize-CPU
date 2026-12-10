# E1 — Text-to-Image 1M (query lệch phân phối), 10/12/2026

Dữ liệu: 1M vector base (200 chiều), 10K query test, Σ_q ước lượng từ 100K learn query (tách khỏi query test).
Recall@10 so với top-10 chính xác theo tích vô hướng, quét phẳng không IVF. Trung bình 2–3 seed, chênh giữa các seed ≤ 0.006.

| Bit/chiều | rand (≈ RaBitQ/TurboQuant) | pca_recon (≈ SAQ) | iso_whiten (VQ-bench) | iso_geomean | joint_qaware (đề xuất) |
|---|---|---|---|---|---|
| 1 | 0.175 | 0.171 | 0.143 | **0.257** | 0.202 |
| 2 | 0.410 | 0.427 | 0.385 | 0.488 | **0.503** |
| 3 | 0.615 | 0.623 | 0.598 | 0.673 | **0.698** |
| 4 | 0.767 | 0.762 | 0.756 | 0.800 | **0.821** |

Ghi chú:
- Công thức sai số c·Σ a_i s_i 2^(−2b_i) khớp MSE đo được trong khoảng 0.97–1.10 (H1), trừ iso_geomean ở 1 bit (1.28).
- Các biến thể iso_* lưu thêm 1 số float32 (chuẩn vector) mỗi vector; joint_qaware và pca_* thì không.
- pca_recon chỉ là bản giống SAQ do mình tự cài (PCA + xoay ngẫu nhiên trong khối + waterfilling theo phương sai), chưa phải code SAQ gốc. Bản LeanVec-OOD tự cài (giảm chiều, không rerank) quá yếu nên chưa dùng để kết luận.
- Sai số trên đúng top-10 láng giềng lớn hơn sai số trung bình 3–17 lần (do clip), gợi ý hướng cải tiến tiếp.
- Chưa chạy dataset cùng phân phối (H3), chưa đo QPS.
Code: qvs/ (10 test đạt), run_e1.py, run_e1b.py. Dataset tái dùng: kaggle.com/datasets/nhatlong1103/yandex-t2i-1m-subset-gt
