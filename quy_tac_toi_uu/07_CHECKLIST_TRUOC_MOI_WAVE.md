# 07. Checklist bắt buộc trước mỗi wave (người dùng 10/12/2026: "lỗi đã mắc tuyệt đối không lặp lại")

Mỗi dòng là một lỗi **đã xảy ra**, kèm nguồn trong `experience_faults/`. Phải đánh dấu đủ trước khi chạy `orchestrate`.

| # | Kiểm tra | Lỗi gốc |
|---|---|---|
| 1 | `export SP=…`; `kaggle_ops/config.json` → `cpu_priority` khớp tài khoản người dùng cấp; `excluded` chứa mọi tài khoản bị cấm (hiện: mxuanquy, yeshenhi) | A74; 10/12 (tài khoản bị cấm) |
| 2 | Smoke **trên dữ liệu thật**, mỗi loại job một bản thu nhỏ, đều rc = 0, trước khi `plan` | W1r |
| 3 | `est_min`/`mem_gb` lấy từ smoke/`observed.jsonl`, không đoán. Job ngắn, RAM thấp → 4 lane/phiên; job có thể > 2 h → tách theo trục độc lập | W1r (170 phiên 1 job) |
| 4 | Job chỉ dùng BLAS (không `par.pmap`) → gói có `__init__` nhân luồng theo `JOB_PAR` | experiences_parallel (BLAS) |
| 5 | Ngân sách API ≤ ~20 lệnh/phút: poll 3–7 phút, `--max-polls-per-min 12`; không chạy 2 orchestrator cùng lúc | W1r (rate limit ×2) |
| 6 | Tài khoản đầy vì kernel ngoài wave (smoke, hướng C) chỉ bị tạm nghỉ 5 phút, không vào `avoid` | W1r (push storm) |
| 7 | Orchestrator chạy tách (`setsid nohup`), log + state trong `$SP/<wave>/`; `KAGGLE_OPS_OBSERVED=$SP/<wave>/observed.jsonl`; commit `observed.jsonl` một lần ở cuối wave | W1r (2 h timeout, file repo bẩn) |
| 8 | Sửa code bằng script: neo cả dòng, `assert` mỗi chuỗi tìm xuất hiện đúng 1 lần, đọc lại vùng vừa sửa | Q1, Q10 |
| 9 | Test giả lập `kaggle_ops/tests/test_sched.py` + unit test của runner pass trước commit | CLAUDE.md |
| 10 | `git grep -nE "KGAT_[A-Za-z0-9]{8,}"` rỗng; `git add` từng đường dẫn; không tên mô hình AI trong repo | CLAUDE.md |
| 11 | Giao thức đánh giá cố định: chọn tham số trên Q_val, báo cáo Q_test; propensity dùng Q_test chỉ là cận trên có nhãn leak | research_plan §53 |
| 12 | Hàng đợi `planned` ≥ số slot; việc vòng sau đã chuẩn bị song song; orchestrator đang sống (`pgrep`) và monitor đã arm (`tail -F`, lọc `rc != 0`) | 08_KHONG_DE_SLOT_TRONG; TONG_HOP C1–C3 |
| 13 | Code hướng mới đã qua **review độc lập** (không chỉ smoke rc=0); mọi so sánh có `bits_total` bằng nhau (assert) và cùng tập ứng viên chọn trên val | TONG_HOP A1, B4 (Q20 tái phạm ở W) |
| 14 | Tỉ số / sqrt / log có guard miền; verdict có cờ `evaluable`; tách dữ liệu theo tỉ lệ; mẫu con đã hoán vị; GT tính lại khi query đổi | TONG_HOP A2–A6 (Q22, Q23, P01) |
| 15 | Sửa lớp dùng chung → smoke lại mọi hướng import nó; smoke có dbp (d=1536) và synth d lớn | TONG_HOP B1–B2 (Q16, Q21) |
| 16 | Phiên chèn tay đúng schema (`acc=None`…), ghi atomic, có backup; kiểm tra token và `git commit` là hai lệnh tách rời, sau đó kiểm `git ls-remote` | TONG_HOP C4–C5 |
| 17 | Mọi số sắp báo cáo đã lưu trong `research_plan/results_data/` và ghi rõ smoke/full, trước/sau review | TONG_HOP D1–D4 |
