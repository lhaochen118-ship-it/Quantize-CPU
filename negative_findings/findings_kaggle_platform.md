# Negative: nền tảng Kaggle (API, SDK, dataset, mạng)

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 01/11 và 03/11/2026 | API giới hạn **theo IP**: ~2 lệnh/s (59–80 poller) hoặc tải output hàng loạt → bị chặn 30+ phút, bị chặn lại ngay khi hết nghỉ | CLI | nhánh cũ |
| 11/2026 | Push version mới **không** dừng version đang chạy (kể cả CPU): bản cũ vẫn giữ slot | CLI | nhánh cũ |
| 12/2026 | Kernel COMPLETE dù job bên trong lỗi | runner | HMM core A93 |
| 12/2026 | `kernels output` tải thiếu (2/12 thư mục) mà không báo lỗi; ~5 000 file → 429 | CLI | HMM core A89/A85 |
| 12/2026 | Tài khoản B không mount được output kernel / dataset **private** của A; `datasets create` mặc định private | — | HMM core A85a |
| 12/2026 | `datasets metadata --update isPrivate=false` không có hiệu lực | CLI | HMM core A94c |
| 11/2026 | Kaggle tự giải nén file `.zip` khi upload; bỏ ký tự `+` khỏi tên file; lỗi `499` mà dataset vẫn được tạo | CLI | nhánh cũ |
| 11/2026 | Title dataset sai độ dài làm upload hỏng **sau khi** đã đẩy 4.4 GB; slug < 5 ký tự bị từ chối | CLI | nhánh cũ |
| 11/11/2026 | Tải ẩn danh dataset public trả 404 | HTTP | nhánh hmm-2nd-idea |
| 12/2026 | Script > ~1 MiB (1 095 372 B) → HTTP 400 | CLI | HMM core A31 |
| 11/2026 | 32 kết nối song song tới S3 chậm hơn 16 (60 vs 138 MB/s); `curl \| tar` có thể treo vô hạn | kernel có internet | nhánh cũ |
| 11/2026 | Ghi token vào `~/.bashrc` bị sandbox từ chối | container | nhánh cũ |
