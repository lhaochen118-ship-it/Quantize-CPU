# Negative: GPU Kaggle

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 04/12/2026 | Kernel mang **hai** grant competition → chạy trên 2 × T4, không báo lỗi (29/29) | RTX + L4 grant | HMM core A96 |
| 12/2026 | Thiếu grant → âm thầm chạy T4 | `NvidiaL4` không grant | HMM core k07 |
| 12/2026 | ~10 % phiên RTX/L4 lên máy **không có GPU** (4 vCPU) mà vẫn COMPLETE (22/~130) | RTX, L4 | HMM core A82 |
| 12/2026 | yeshenhi 4/4, mxuanquy 6/6 phiên RTX/L4 không có GPU → hai tài khoản chỉ có T4 x2 | — | HMM core A91a/A94a, người dùng 10/12 |
| 31/10/2026 | L4 QUEUED > 20 phút sau 4 lần đẩy lại; RTX từng xếp 21 phút; phiên GPU thứ hai trên cùng tài khoản hay chờ lâu hơn | — | nhánh cũ |
| 12/2026 | `machine_shape` `NvidiaL4x4` là tên sai (đúng: `NvidiaL4`); metadata `accelerator` trong `.ipynb` bị CLI bỏ qua | CLI push | HMM core + nhánh cũ |
| 12/2026 | L4 x4 cho việc một tiến trình = 3 GPU ngồi không mà vẫn tính hạn mức 4 GPU-giờ/giờ | — | HMM core |
| 12/2026 | Mount dataset 200 GB → +17 phút khởi động (tính toán chỉ 8.45 phút) | k09 | HMM core R10 |
| 11/2026 | Tài khoản chưa xác minh số điện thoại không được cấp GPU | — | nhánh cũ |
