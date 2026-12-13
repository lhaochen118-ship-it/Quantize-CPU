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
| 10/12/2026 | "Maximum batch CPU session count of 5 reached" xảy ra cả khi wave chưa dùng hết slot: kernel ngoài wave (smoke, `cq-*`, `qlab-*`) chiếm slot của tài khoản; là trạng thái tạm thời | CLI push, 18 tài khoản | `experience_faults/experiences_parallel.md` (W1r); `kaggle_ops/config.json` `_cpu_priority_note` |
| 10/12/2026 | `datasets create` 1.4 GB thành công nhưng CLI chỉ in thanh tiến trình, không có chữ "success/created" | CLI | `experience_faults/experiences_dataset_api.md` D11 |
| 10/12/2026 | Username Kaggle có thể khác tên người dùng đưa (`bichthuy93`); push vẫn nhận (kernel tạo dưới username thật) nhưng `kernels status` với tên sai bị "Permission 'kernels.get' was denied" | CLI | `experience_faults/experiences_accounts.md` A93 |
| 10/12/2026 | Kernel cũ của tài khoản chưa có token trả "Permission kernels.get denied" (không đọc được output dù cùng người dùng) → phải mã hoá lại shard 0 msm | CLI | HANDOFF_OPERATIONS §11.4 [TR 15:13] |
| 10/12/2026 | Poll 2–5 phút cho ~70 phiên (cộng push + collect) → rate limit 2 lần trong 20 phút; một lần tải output thiếu `cpu_manifest.json` | CLI, w1r | `experience_faults/experiences_parallel.md` (W1r) |
| 12/12/2026 | **Một số tài khoản chỉ chạy được 0–1 phiên CPU cùng lúc.** Push vẫn thành công, phần thừa nằm QUEUED (đã thấy hơn 70 phút không chạy). tn7012 bị báo "Maximum batch CPU session count of 1" ngay lúc push. Trên congducdinh, kernel "hello" không dataset, không internet cũng QUEUED > 30 phút, trong khi GPU cùng tài khoản chạy bình thường và không có kernel nào khác chạy. API không cho biết nguyên nhân. | 12 tài khoản (congducdinh, quandeptraivodich, nhatnammai, anhho99, dangnguyenngoc, internswe, nhtgiangc, nhtnguyn1234, tn7012: 0 phiên; vuxxuv, bundau123, nhannguyen24: 1 phiên) | `experience_faults/experiences_accounts.md` |
| 12/12/2026 | Quét `kernels status` dồn dập (57 lệnh liền nhau, cộng các vòng kiểm tra chạy nền) gây "You have been rate limited". Vòng kiểm tra coi output khác "QUEUED" là đã chạy, nên báo sai. | CLI 2.2.5, cùng IP với bộ điều phối | `experience_faults/experiences_agent_workflow.md` |
