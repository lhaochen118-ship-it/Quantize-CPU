# Positive: song song CPU, gói job, planner

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 11–12/2026 | Song song **tiến trình**: 4 tiến trình 64.7 s vs tuần tự 203 s (3.1×), kết quả **giống hệt từng bit** | Phiên CPU Kaggle 4 vCPU, job numpy | HMM core, `experience_good/experiences_parallel.md` |
| 12/2026 | Planner (LPT + phiên solo cho job dài + song song trong job + lấp slot): 126.4 phút / 122 phiên / 14 tài khoản → 65.5 phút / 39 phiên / 4 tài khoản | Đợt E18+E37 thật | HMM core, `experience_good/experiences_CPU.md` |
| 12/2026 | VM 48 vCPU / 189 GB của phiên L4 chạy được ~44 tiến trình CPU: chỗ rẻ nhất cho job CPU rất nặng (W6a: plan hỗn hợp ngắn hơn CPU-only) | Đợt W6a | HMM core D26/D28 |
| 12/2026 | Mô hình chi phí học từ số đo (quy về thời gian tuần tự) dự báo đủ tốt để lập kế hoạch | observed.jsonl | HMM core A57 |
| 11/2026 | Tách job theo seed cắt đuôi dài 61 → ~20 phút | Phiên GPU/CPU | nhánh hmm-navigation-5 |
