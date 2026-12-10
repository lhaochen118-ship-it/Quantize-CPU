# 05. Sự cố đã gặp → quy tắc chống tái phạm

Mỗi dòng là một lần mất thời gian thật ở dự án HMM-Develop (27/11–08/12/2026). Mã gốc để tra trong `research/ISSUES.md`
(Axx) và `research/reports/ENGINEERING_LESSONS.md` (Rxx) của repo đó.

## Kaggle / hạ tầng

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| A96 | 29/29 kernel "RTX" chạy trên 2 × T4: metadata mang **hai** competition grant (L4 + RTX) do code `stage()` nối thay vì thay thế | Mỗi kernel đúng một grant của tier đích; `kernels pull -m` kiểm kernel đầu của mỗi builder; guard kiểm tên GPU; loại trừ code mình trước khi đổ cho Kaggle |
| k07 | Xin `NvidiaL4` không grant → âm thầm chạy T4 | Grant bắt buộc; cell đầu in "requested vs actual" |
| A82 | ~10 % phiên RTX/L4 không có GPU mà vẫn COMPLETE; fallback T4 (4 vCPU) làm job nặng CPU chạy rất chậm | `gpu_guard` exit 97 → push lại. Dự án này bỏ hẳn tier T4 (người dùng 10/12/2026) |
| A91a/A94a | Tài khoản yeshenhi 4/4, mxuanquy 6/6 phiên RTX/L4 không có GPU; bản T4 chạy > 5 h không xong | Theo dõi sức khoẻ GPU từng tài khoản; tài khoản xấu rút khỏi mọi việc GPU (`gpu_excluded`) |
| A83/A90 | Giới hạn 2 phiên GPU/tài khoản (RTX+L4 chung) → ~60 push fail khi 7 agent tranh slot | Sổ slot chung khoá `fcntl` cho mọi dispatcher của mọi agent |
| A93/A97/A99f | Hết hạn mức 30 GPU-giờ/tuần giữa đợt → 151 job không push được | Ghi sổ GPU-giờ; kiểm hạn mức trước khi mở phiên; hết hạn mức → chuyển sang CPU |
| A98 | Job ước 150 phút thật 560–720 phút → bị giết ở 12 h, không ghi gì | Ghi kết quả chính trước phần phụ; checkpoint; canary đo thời gian cấu hình mới |
| A84 | Cùng model, L4 vs RTX cho descriptor khác (cos ≥ 0.990) | Một phép so sánh dùng một phần cứng |
| R18 | "FP32" trên L4 thật ra là TF32 | Đặt FP32 thật; BF16/TF32 chỉ qua cổng kiểm |
| R16/A61 | Tăng độ phân giải giữ batch → CUDA OOM; OOM bị coi là unit hỏng → 291 unit vào `failed/` trong 30 s | Batch ∝ 1/(h·w), dò lại; OOM → chia đôi batch và thử lại |
| A29/R3 | OpenCV ném lỗi trên cặp suy biến → chết cả chunk | `try/except` quanh mọi lời gọi RANSAC/PnP |
| R9 | Smoke trên T4 kẹt hàng đợi > 25 phút | Smoke trên phần cứng đích, tập nhỏ |
| R10/k09 | Mount dataset 200 GB → +17 phút khởi động (tính toán chỉ 8.45 phút) | Chỉ mount cái cần |
| A31/A71 | Script > ~1 MiB → HTTP 400 mọi tài khoản | Payload lớn → dataset; registry rỗng |
| A74 | Không export `SP` → mọi lệnh fail nhưng được ghi "pushed" (68 phiên ma); sau đó thiếu module → mọi job chết | Từ chối chạy thiếu `SP`; push chỉ tính khi có `successfully`; trong 5 phút kiểm một kernel thật sự chạy |
| A70 | Poll dày → status endpoint bị chặn theo IP; lỗi 429 đọc thành FAILED → 9 phiên trùng | Chỉ parse dòng status; cổng API chung 1.5 s + cooldown 90 s |
| A75 | Dataset private ghim cả đợt vào một tài khoản (45–60 phút thay vì 20) | Dataset public từ đầu; hỏi/làm ngay thay vì chịu chậm (D37) |
| A78 | Mount version cũ khi version mới còn xử lý; README làm lệch layout | Chờ `ready`, liệt kê từ tài khoản dùng |
| A85 | Dataset mặc định private; tar giữ thư mục gốc; ~5 000 file output → 429; `/kaggle/tmp` ≠ `/kaggle/working` | `--public`; kiểm layout; gom output; `shutil.move` |
| A89 | `kernels output` tải 2/12 thư mục mà không báo lỗi | `--file-pattern`; đối chiếu danh sách job |
| A93 | Kernel COMPLETE dù job fail | Kiểm `rc` trong manifest khi import |
| R6 | Upload qua symlink → zip rỗng 22 B | Hardlink; kiểm size/số file |
| R7 | Timeout 120 s cắt upload lớn | `KAG_TIMEOUT` ≥ 1800 s |
| R8 | Kernel ERROR không mount được | Chỉ dùng kernel COMPLETE |
| A94c | `datasets metadata --update isPrivate=false` không có hiệu lực (403 từ tài khoản khác) | Kiểm từ tài khoản khác; dự phòng: chạy ở tài khoản chủ |

## Điều phối / container

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| A73 | Pilot 20–60 ô giao cho 2 agent chạy cục bộ (4 vCPU, ước 1–3 h) trong khi 95 phiên Kaggle rảnh; người dùng phát hiện | > 2 ô → Kaggle (D36); brief agent phụ đúng quy tắc từ đầu |
| R20 | Phiên CPU chỉ 2 job / 4 vCPU; tăng luồng BLAS không nhanh hơn | Song song tiến trình; `làn × ipar = vCPU` |
| R15 | 2 job lớn chung phiên 30 GB → OOM rc −9 | Job nặng chạy solo |
| A92 | Worker fork bị OOM kill → `Pool` treo vĩnh viễn, 13 phiên treo > 9 h | Phát hiện worker chết, chạy lại với nửa số worker; heartbeat 10 phút; `oom_score_adj` |
| A57 | Học chi phí từ wall-time song song như tuần tự → ước thấp 2× | Quy đổi về tuần tự |
| A81 | Job vượt giới hạn phiên → planner crash | `Infeasible` → chuyển lên VM 48 vCPU |
| A76 | Orchestrator đóng băng danh sách tài khoản ở lần chạy đầu → chỉ 5/20 phiên được push | Đặt tài khoản trước lần chạy đầu; sửa file state |
| A30/R4 | Container restart giết job cục bộ | Job > 10 phút không chạy cục bộ; job cục bộ phải resumable |
| A79/A86/A99g | Giới hạn 5 giờ dừng cả 7 agent; restart giết mọi orchestrator cục bộ (Kaggle vẫn chạy); 3 restart/24 h; mất 2–4 h dispatch | Mọi trạng thái trên đĩa; resume bằng một lệnh; hẹn giờ check-in sau khi reset giới hạn |
| A67/A93/A94b | Mất chat / container mới → mất scratchpad: token, feature bank ~19 GB, artifact `.npz` | Artifact giữ trên Kaggle dataset/output; script tái dựng spec từ kernel đã chạy |
| A80/A97 | Đĩa local 100 % → orchestrator chết, output bị cắt âm thầm | Kiểm đĩa trước dispatch/collect; xoá staging ngay |
| A91c/A53 | Merge đồng thời mất dòng / nhân bản dòng | Khoá file; khoá dòng theo id; `.merged` |
| A97 | Hai orchestrator cho cùng một đợt đua nhau | Một đợt một orchestrator |
| A77 | `git add -A` cuốn code dở của agent khác vào commit khoá đợt | `git add` theo đường dẫn; chỉ build từ commit đã xem diff |
| A36/R21 | 195 run mang `git_commit = "nogit"` | Ghi `build_commit` + `code_sha` lúc build |
| R17 | Chờ bằng `pgrep -f <mẫu>` khớp chính nó → chờ mãi | Chờ theo PID hoặc file cờ |
| R14 | Poller lặp sự kiện cũ; merge tay quên commit | `.merged`; `collect.sh` tự merge + commit + push |
| A88 | Canary 3 phiên bắt 2 bug trước đợt đầy đủ; scorer in "GO 0/0" trên tập rỗng | Luôn canary + known-answer check cho scorer |
| A95 | Bộ lọc đường dẫn khớp nhầm thư mục mask → dữ liệu rác, không lỗi | Bộ lọc chính xác; known-answer check (so chỉ số với số đã biết) |
| A99 | Typo tên dataset, `np.diff(None)`, tràn số `exp` giết job | Canary phủ mọi loại dataset / cấu hình; tính trong log-domain |
| A90 | Giả định 2 fold mỗi ô, thực tế có ô 3 fold → thêm một đợt | Đọc cấu trúc từ dữ liệu, không giả định |
| A68 | VM AMD trên Kaggle: `np.logspace` khác 1 ulp so với local | Không so float bằng `==` giữa các máy |
| A65 | L4 phụ thuộc một cuộc thi có hạn chót | Kế hoạch GPU trước hạn; canary `gpu_probe` trước mỗi đợt; phương án dự phòng là grant RTX khác (`arc-prize-2026-arc-agi-3` + `docker_image`), KHÔNG phải T4; hết cách → báo người dùng |
| — | Ước đoán thời gian thực sai | Luôn kiểm `date -u` thay vì đoán |
