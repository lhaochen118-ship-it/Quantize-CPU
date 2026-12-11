# Positive: song song CPU, gói job, planner

| Ngày | Phát hiện | Điều kiện đo | Nguồn |
|---|---|---|---|
| 11–12/2026 | Song song **tiến trình**: 4 tiến trình 64.7 s vs tuần tự 203 s (3.1×), kết quả **giống hệt từng bit** | Phiên CPU Kaggle 4 vCPU, job numpy | HMM core, `experience_good/experiences_parallel.md` |
| 12/2026 | Planner (LPT + phiên solo cho job dài + song song trong job + lấp slot): 126.4 phút / 122 phiên / 14 tài khoản → 65.5 phút / 39 phiên / 4 tài khoản | Đợt E18+E37 thật | HMM core, `experience_good/experiences_CPU.md` |
| 12/2026 | VM 48 vCPU / 189 GB của phiên L4 chạy được ~44 tiến trình CPU: chỗ rẻ nhất cho job CPU rất nặng (W6a: plan hỗn hợp ngắn hơn CPU-only) | Đợt W6a | HMM core D26/D28 |
| 12/2026 | Mô hình chi phí học từ số đo (quy về thời gian tuần tự) dự báo đủ tốt để lập kế hoạch | observed.jsonl | HMM core A57 |
| 11/2026 | Tách job theo seed cắt đuôi dài 61 → ~20 phút | Phiên GPU/CPU | nhánh hmm-navigation-5 |
| 10/12/2026 | Gói 4 job core T2I/phiên (4 lane × 1 luồng, ~6 GB/job) → 18 phiên ~20 phút thay vì 72 phiên solo | w1r, phiên CPU Kaggle 30 GB | [TR 16:16]; `experience_good/experiences_agent_workflow.md` |
| 10/12/2026 | Vòng 2: plan 287 phiên, makespan ước 297 phút; thực tế đủ 300/300 job trong khoảng ≤ 3,5 giờ với orchestrator lấp slot | 18 tài khoản × 5 slot | HANDOFF_OPERATIONS §11.3 [TR 21:23, 23:58] |
| 10/12/2026 | Chi phí thật thấp hơn ước đoán nhiều: w1r core dbp ~36 phút (ước 153), job T2I ~13 phút (ước 30); RAM đỉnh core dbp 15.4 GB | w1r | HANDOFF_OPERATIONS §11.3 [TR 16:26]; `experience_faults/experiences_parallel.md` |
