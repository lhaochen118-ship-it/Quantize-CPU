# Negative: song song CPU, gói job

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 12/2026 | Tăng luồng BLAS **không** nhanh hơn: 4 luồng 199.5 s vs 1 luồng 203 s | numpy, 4 vCPU | HMM core R20 |
| 12/2026 | 2 job lớn chung phiên 30 GB → OOM rc −9 | phiên CPU | HMM core R15 |
| 12/2026 | Worker fork bị OOM kill làm `multiprocessing.Pool` treo vĩnh viễn (13 phiên treo > 9 h) | Pool | HMM core A92 |
| 12/2026 | Học chi phí từ wall-time song song như tuần tự → ước thấp 2×; job mới có thể sai 4× | cost model | HMM core A57/A98 |
| 12/2026 | Round-robin + đẩy tất cả một lúc: 126 phút, nhiều phiên chờ, vượt slot | đợt E18+E37 | HMM core |
| 11/2026 | Một phiên L4 189 GB: tối đa 12 job Boreas 8448 chiều; 23 job → OOM | L4 VM | nhánh cũ |
