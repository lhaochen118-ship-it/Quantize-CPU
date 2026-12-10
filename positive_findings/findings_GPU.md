# Positive: GPU Kaggle

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 03–04/12/2026 | RTX PRO 6000: trung vị push → `GPU_OK` ~76–83 s, max ~550–690 s (107 lần OK); 1 GPU 96 GB, 48 vCPU, ~190 GB RAM, torch 2.11 + cu130 | `generalist-gaming-agent` | HMM core ledger |
| 12/2026 | L4 x4: trung vị ~73 s, ≤ 10 phút; 4 × L4 22–23 GB (không gộp), PCIe, 48 vCPU, 189 GB RAM, `/kaggle/working` 20 GB | `gemma-4-developer-agent` | HMM core + nhánh cũ |
| 12/2026 | L4 x4 ≈ 10.3–14.4 × một T4 (wall) | k09 / k11 | HMM core |
| 01/11/2026 | L4 x4 thường được cấp trong 1–2 phút ở hầu hết tài khoản | — | nhánh hmm-navigation-5 |
| 12/2026 | Đọc trước trọng số mô hình một lần vào page cache trong tiến trình cha tiết kiệm ~490 s mỗi worker | L4 x4, NG × WPG worker | HMM `kaggle/l4x4` |
| 12/2026 | Guard + cancel/push lại xử lý được ~10 % phiên không có GPU mà không mất job | dispatcher, 03/12 live | HMM core |
