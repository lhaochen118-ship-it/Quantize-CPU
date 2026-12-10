# Positive: precision, tái lập

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 12/2026 | `pmap` (fork pool) cho kết quả giống hệt vòng `for` tuần tự, kể cả khi worker bị giết và chạy lại | test_par | HMM core, `kaggle_ops/tests/test_par.py` |
| 11/2026 | Chạy lại cùng job trên GPU: khác bản cũ ≤ 0.004 mỗi run | cùng phần cứng | nhánh hmm-2nd-idea |
| 12/2026 | BF16/TF32 qua được cổng kiểm (cos ≥ 0.999 so với FP32 thật, kết quả NN không đổi) thì dùng được để tăng tốc | RTX/L4 | HMM core R18 |
