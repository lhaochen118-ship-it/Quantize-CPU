# 04. Tối ưu triệt để số giờ chạy CPU / GPU

**Quy tắc (người dùng 10/12/2026):** trước mỗi lần chạy commit sessions, nghĩ mọi phương án tối ưu triệt để số giờ chạy CPU, GPU…, sao cho giảm tối đa thời gian chạy mà vẫn giữ gần như nguyên vẹn độ chính xác và chất lượng nghiên cứu.

Hai đại lượng khác nhau, phải tối ưu cả hai:
- **wall-clock** (bao lâu có kết quả): nhiều phiên song song, cắt đuôi dài;
- **giờ máy** (CPU-giờ, GPU-giờ; GPU bị giới hạn 30 h/tuần/tài khoản): không tính thừa, không khởi động thừa, không dùng GPU cho việc CPU.

## 12 câu phải trả lời trước mỗi đợt

| # | Câu hỏi | Cách giảm |
|---|---|---|
| 1 | Đã có kết quả/đặc trưng trung gian ở dataset nào chưa? | Tái sử dụng (`DATASETS.md`); không tính lại |
| 2 | Việc này có **cần** GPU không? | Không → phiên CPU Kaggle (miễn phí, 5 phiên/tài khoản) |
| 3 | GPU nhỏ (vừa T4)? | `t4_ok` → T4 của tài khoản trong `t4_only` (yeshenhi/mxuanquy; bị loại 10/12, được dùng lại từ 12/12/2026), giữ RTX/L4 cho việc lớn |
| 4 | Có thể thử ý tưởng trên **tập con** trước? | Pilot nhỏ để loại hướng tồi; chỉ chạy đủ cho hướng đã qua pilot |
| 5 | Có thể dừng sớm? | Early stopping / checkpoint; dừng cấu hình đã rõ là kém |
| 6 | Job dài nhất là bao lâu? | Makespan ≥ job dài nhất → tách theo seed/fold/chunk, song song trong job (`pmap`) |
| 7 | Mỗi phiên có dùng hết vCPU/GPU? | `làn × ipar = vCPU`; L4 x4: đủ 4 GPU (`multigpu`); LPT |
| 8 | Có bao nhiêu phiên rất ngắn? | Gom việc ngắn vào một phiên (khởi động 3–6 phút mỗi phiên) |
| 9 | Mount gì? | Chỉ dataset cần (200 GB mount = +17 phút) |
| 10 | Precision? | Nhanh hơn chỉ khi qua cổng kiểm (cos ≥ 0.999, kết quả không đổi); ghi rõ precision thật |
| 11 | Ước lượng thời gian có từ số đo không? | `kaggle_ops/costs.py` (học từ `observed.jsonl`); job mới → canary đo trước |
| 12 | Kết quả có lưu để tái sử dụng? | Dataset public (`06_DATASET_TAI_SU_DUNG.md`) |

## Quy tắc giữ chất lượng

- Mọi rút gọn (tập con, ít seed, precision thấp) phải được **so với bản đầy đủ** trên một mẫu nhỏ và ghi sai khác vào `positive_findings` / `negative_findings`.
- Rút gọn làm đổi kết luận → không dùng.
- Kết quả cuối cùng luôn chạy bằng cấu hình đã kiểm chứng.

## Công cụ có sẵn

- `kaggle_ops/plan.py`: chia job thành phiên, mặc định `eps = 0` (makespan nhỏ nhất). `--l4` đưa job CPU rất nặng lên VM 48 vCPU của phiên L4.
- `kaggle_ops/orchestrate.py`: lấp slot trống ngay khi rảnh, retry, resume.
- `kaggle_ops/gpu_dispatch.py`: nhân bản job chậm (straggler > 2 × trung vị), bản xong trước thắng.
- Đường ống GPU → CPU chồng lấp (`after`): CPU bắt đầu ngay khi output GPU cần cho nó xong, không chờ cả đợt GPU.
