# Lỗi đã mắc: chia luồng / song song

Mỗi dòng là thời gian đã mất thật. Thêm lỗi mới theo mẫu trong `experience_faults/README.md`.

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Sự cố → quy tắc

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| R20 | Phiên CPU chỉ 2 job / 4 vCPU; tăng luồng BLAS không nhanh hơn | Song song tiến trình; `làn × ipar = vCPU` |
| A92 | Worker fork bị OOM kill → `Pool` treo vĩnh viễn, 13 phiên treo > 9 h | Phát hiện worker chết, chạy lại với nửa số worker; heartbeat 10 phút; `oom_score_adj` |

| Ngày | Lỗi | Quy tắc |
|---|---|---|
| 10/12/2026 (W1r) | `orchestrate.py` coi lỗi push "Maximum batch CPU session count of 5 reached" như lỗi tài khoản → thêm vào `avoid` **vĩnh viễn** cho phiên đó. Khi tài khoản bị kernel ngoài wave chiếm (smoke, kernel `cq-*` của hướng C), mỗi phiên chưa đẩy đều thử rồi thất bại lần lượt: hàng trăm lệnh push hỏng liên tiếp → Kaggle **rate limit** API; còn slot giải phóng sau đó bị bỏ phí | Lỗi "Maximum batch" = tài khoản **đầy tạm thời**, không phải hỏng: tạm nghỉ tài khoản đó `FULL_RETRY_S` = 5 phút (`full_until`), không đưa vào `avoid`. Test: `test_external_full_account_retried` |
| 10/12/2026 (W1r) | Lập kế hoạch wave thật bằng ước lượng đoán trước khi có số đo smoke: job T2I ước 30 phút (thật ~13 phút) ≥ `LONG_MIN` 20 → planner cho **mỗi job một phiên** → 170 phiên cho 75 slot, 97 phiên phải xếp hàng | Chạy smoke (mỗi loại job một bản) **trước** khi `plan`, rồi đưa số đo vào `est_min`/`mem_gb`. Job ngắn RAM thấp → gói 4 job/phiên (4 lane). Job có thể > 2 h → tách theo trục độc lập (ví dụ BTQ theo ngân sách bit) để mỗi phiên ngắn. Khi đã chạy dở: sửa `state_<wave>.json` (chỉ phiên `planned`) rồi resume |
| 10/12/2026 (W1r) | Hạ chu kỳ poll xuống 2–5 phút cho ~70 phiên đang chạy (cộng push + tải output) → Kaggle rate limit 2 lần trong 20 phút; một lần tải output bị cắt (thư mục rỗng, `cpu_manifest.json missing`) | Ngân sách API: tổng lệnh/phút (poll + push + collect) ≤ ~20. Với N phiên chạy: chu kỳ poll ≥ N / 12 phút (70 phiên → ≥ 6 phút trung bình; đang dùng 3–7 phút + `--max-polls-per-min 12`). Đổi chu kỳ poll = đổi tải API: tính trước rồi mới đổi |
