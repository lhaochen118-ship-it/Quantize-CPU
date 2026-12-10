# CLAUDE.md: hướng dẫn cho agent làm việc trên repo này

## Thứ tự đọc (chỉ mở file liên quan việc đang làm; xem bảng mục lục trong README mỗi thư mục)

1. `quy_tac_toi_uu/` — **bắt buộc**. Tối thiểu: `00_QUY_TAC_VANG.md` và file 01–06 khớp loại việc.
2. `experience_faults/experiences_<chủ đề>.md` — lỗi đã mắc, để không lặp lại.
3. `experience_good/experiences_<chủ đề>.md` — cách làm đã kiểm chứng.
4. `positive_findings/`, `negative_findings/` — sự thật đã đo (cái gì hiệu quả / không hiệu quả).
5. `DATASETS.md` — dataset/kết quả đã có trên Kaggle: **import về, không tính lại**.
6. `kaggle_ops/README.md` — công cụ điều phối (CPU, GPU, dataset).

Chủ đề dùng chung cho mọi thư mục: `GPU`, `CPU`, `parallel` (chia luồng), `accounts` (chia tài khoản, token), `dataset_api`, `code`, `agent_workflow`; findings thêm `kaggle_platform`, `precision`, `research`.

## Bắt buộc mỗi phiên

- **Tự động ghi bài học ngay khi phát hiện** (không chờ người dùng nhắc, không chờ cuối phiên):
  - lỗi → `experience_faults/experiences_<chủ đề>.md` (mẫu trong README thư mục);
  - cách làm hay hơn → `experience_good/experiences_<chủ đề>.md`;
  - kết quả đo được → `positive_findings/` hoặc `negative_findings/` (có điều kiện đo + nguồn);
  - quy tắc mới người dùng chốt → `quy_tac_toi_uu/`.
- Token Kaggle (`KGAT_…`) chỉ ở `$SP/secrets/accounts.tsv`; không bao giờ commit/in/log/dán. `grep -rn KGAT_` trước mỗi commit.
- Không tự chấp nhận luật cuộc thi thay người dùng.
- Việc nặng (> 2 ô hoặc > 10 phút) đẩy lên Kaggle, không chạy trên container của agent.
- Chạy test giả lập (`kaggle_ops/README.md`, mục Test) trước khi commit code điều phối.
- `git add` từng đường dẫn cụ thể; không đưa tên mô hình AI vào repo.
