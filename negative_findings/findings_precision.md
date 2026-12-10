# Negative: precision, tái lập

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 12/2026 | "FP32" trên L4/RTX thực ra là TF32 cho conv (`cudnn.allow_tf32=True` mặc định) | PyTorch | HMM core R18 |
| 12/2026 | FP16 làm tràn số ViT (LayerNorm/attention) | — | HMM core |
| 11/2026 | T4 không có BF16 thật: BF16 bị giả lập, chậm ~7× → T4 dùng FP16 | T4 | nhánh hmm-navigation-5 |
| 12/2026 | Cùng model, L4 vs RTX: descriptor khác (cos 0.990–0.9997) → một phép so sánh phải dùng một phần cứng | — | HMM core A84 |
| 12/2026 | VM AMD trên Kaggle: `np.logspace` khác 1 ulp so với local → không so float bằng `==` giữa máy | — | HMM core A68 |
| 11/2026 | Cache float32 vs float64 lệch ở biên ngưỡng | — | nhánh hmm-navigation-5 |
