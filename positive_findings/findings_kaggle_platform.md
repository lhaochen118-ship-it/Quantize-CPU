# Positive: nền tảng Kaggle (API, SDK, dataset, mạng)

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 03/12/2026 | SDK `CancelKernelSession` huỷ được phiên QUEUED và RUNNING | kagglesdk | HMM core |
| 03/12/2026 | Lấy session id: `DownloadKernelOutput` (allow_redirects=False) → `Location: …/download_zip/<id>`, chạy cả khi QUEUED; `GetKernelSessionLogsStream` cho log khi đang chạy | kagglesdk | HMM core |
| 12/2026 | Cổng API chung ≥ 1.5 s (≤ 40 lệnh/phút cho mọi tiến trình) + cooldown 90 s chạy ổn 01–08/12 | 7 agent, ~130 phiên | HMM core |
| 12/2026 | Script kernel 1 034 247 B vẫn push được | CLI | HMM core A31 |
| 11/2026 | Upload dataset ~18 MB/s (4.4 GB ≈ 6 phút với `-r zip -q`) | CLI | nhánh cũ |
| 11/2026 | Kernel có internet: 16 kết nối HTTP Range tới S3 ≈ 138 MB/s (1 kết nối ≈ 15 MB/s); một phiên 114 GB giảm từ ~2.5 h xuống 20–25 phút | kernel T4/CPU có internet | nhánh cũ |
| 12/2026 | Kernel PUBLIC: phiên CPU của mọi tài khoản mount trực tiếp output qua `kernel_sources` (không cần tải + đăng lại) | D16 | HMM core |
| 10/12/2026 | Phiên CPU chạy được với `internet: True` khi cần tải model (mã hoá HotpotQA bằng bge-small, sid 750–754, ~2.6 giờ/shard 200k) dù quy tắc mặc định coi CPU không internet | `build_cpu.py --internet` | HANDOFF_OPERATIONS §9.4, §10.1 |
| 12/12/2026 | Ước lượng `1.3*wall*f+5` của `ins_wave4.py` quá bảo thủ ~3× (thật/ước lượng: trung vị 0.36, trọng số 0.35). Job ước lượng bị chặn 540 phút chạy thật 384–453 phút. Trên dbp, thời gian 300k/50k thường 1–3×, tối đa 6.3×. | wave w1r vòng 4, 243 job | `research_plan/HANDOFF_OPERATIONS.md` §18.4 |
| 12/12/2026 | Khoá Kaggle kiểu cũ (username + key 32 ký tự hex) vẫn dùng được qua KAGGLE_USERNAME/KAGGLE_KEY. Username thật lấy được từ token bằng `kernels list --mine` (tên chủ của kernel). | tn7012; 24 token mới | `kaggle_ops/kag.sh` |
| 13/12/2026 | Vòng 4: 1025 phiên CPU trên 51 tài khoản xong trong ≈29 giờ tường (≈3761 phiên-giờ, gồm chờ hàng đợi), dù mất ≈5 giờ vì container khởi động lại. Trung vị đẩy→thu: AC 51, AE 106, AD 138, AB 214, AA 226 phút. Job dbp 100k (d=1536) mất 558–593 phút mỗi job. | `state_w1r.json` | `research_plan/HANDOFF_OPERATIONS.md` §19 |
