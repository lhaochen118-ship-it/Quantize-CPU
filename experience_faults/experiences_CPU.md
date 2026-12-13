# Lỗi đã mắc: CPU (gói job, phiên, cost model)

Mỗi dòng là thời gian đã mất thật. Thêm lỗi mới theo mẫu trong `experience_faults/README.md`.

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Sự cố → quy tắc

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| A73 | Pilot 20–60 ô giao cho 2 agent chạy cục bộ (4 vCPU, ước 1–3 h) trong khi 95 phiên Kaggle rảnh; người dùng phát hiện | > 2 ô → Kaggle (D36); brief agent phụ đúng quy tắc từ đầu |
| R15 | 2 job lớn chung phiên 30 GB → OOM rc −9 | Job nặng chạy solo |
| A57 | Học chi phí từ wall-time song song như tuần tự → ước thấp 2× | Quy đổi về tuần tự |
| A81 | Job vượt giới hạn phiên → planner crash | `Infeasible` → chuyển lên VM 48 vCPU |
| A97 | Hai orchestrator cho cùng một đợt đua nhau | Một đợt một orchestrator |

## Danh mục lỗi không tối ưu (KHÔNG được mắc)

| # | Lỗi | Mất gì |
|---|---|---|
| 1 | Mỗi phiên CPU chỉ 2 job trên 4 vCPU | 50 % lõi |
| 2 | Job dài chạy một tiến trình | makespan × 3 |
| 3 | Tăng `OMP_NUM_THREADS` để "nhanh hơn" | không lợi (đo được) |
| 4 | Thứ tự job ngẫu nhiên / theo registry | đuôi dài |
| 5 | Round-robin tài khoản, đẩy tất cả một lúc | hàng đợi lệch, vượt slot |
| 6 | Một job rất ngắn một phiên | 3 phút khởi động cho vài giây việc |
| 7 | Gắn mọi dataset vào mọi phiên | mount chậm |
| 8 | Hai job nặng chung một phiên | OOM, chạy lại |
| 9 | Dùng output kernel riêng tư làm nguồn cho tài khoản khác | job không chạy được |
| 10 | Chờ toàn bộ GPU xong mới chạy CPU | mất chồng lấp |
| 11 | Poll mỗi kernel mỗi phút, nhiều poller | bị chặn API |
| 12 | Đẩy lại tay sau khi container restart | phiên trùng, kết quả trùng |
| 13 | Sửa code lõi khi đợt đang chạy | một đợt hai phiên bản code |
| 14 | Merge tay, quên đánh dấu `.merged` | dòng trùng hoặc thiếu |
| 15 | Mở nhiều phiên L4 x4 cho việc nhỏ | GPU-giờ cho khởi động |
| 16 | Chạy job dài trong container điều phối | mất việc khi restart |
| 17 | Dùng GPU cho việc chỉ cần CPU | tốn hạn mức vô ích |
| 18 | Không kiểm số file sau upload dataset | job thiếu dữ liệu |
| 19 | Phiên thường chiếm slot tài khoản chủ dữ liệu bị ghim | việc bị ghim phải chờ |
| 20 | Nhiều nguồn cùng cấp một thư mục mà chỉ symlink cả thư mục nguồn đầu | nguồn sau bị che → runner phải **hợp nhất theo từng file** |
| 21 | Giả định cấu trúc dữ liệu (ví dụ số fold) thay vì đọc từ dữ liệu | phải chạy thêm đợt (A90) |
| 22 | Đổi `--nitems` của job (dbp 50k → 100k) nhưng giữ `est_min` cũ (164 phút) | thật 558–593 phút (3.5×), suýt chạm giới hạn 12 giờ; khi đổi kích thước phải ước lượng lại theo tỉ lệ đo được (dbp 300k/50k là 1–6.3×), và ưu tiên đẩy các job này sớm nhất |
