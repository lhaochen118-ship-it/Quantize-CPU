# 06. Quy trình làm việc cho agent

## 1. Đầu phiên

1. Đọc theo thứ tự: `AGENTS.md` (nếu có) → hand-off mới nhất → `STATE.md` (giai đoạn, 3 việc tiếp theo, blocker) → thư mục `experience/` này.
2. Kiểm `date -u`; kiểm token đã được cấp lại vào `$SP/secrets/accounts.tsv` chưa (token không theo container); `export SP=...`.
3. Kiểm dung lượng đĩa trống.
4. Kiểm trạng thái các đợt còn dở (file state trên đĩa / Kaggle) trước khi đẩy gì mới — resume, không push lại tay.

## 2. Cổng trước mỗi đợt (gate)

1. Test cục bộ PASS (test lõi + test bộ lập lịch + test runner).
2. `git status` của code lõi sạch; ghi commit của đợt (một đợt = một commit).
3. Mọi nguồn dữ liệu của job là dataset **public** đã `ready` và đã liệt kê được từ tài khoản sẽ dùng (hoặc job được ghim đúng chủ).
4. Ước lượng: `plan.py` in makespan; job dài có `ipar > 1`; GPU: ước lượng wall + GPU-giờ so với hạn mức còn lại.
5. GPU: kernel đầu tiên của builder mới → `kernels pull -m` kiểm `machine_shape` + `competition_sources`; guard bật kiểm tên GPU.
6. **Canary 2–3 ô** trên Kaggle (đúng phần cứng đích) + known-answer check trên scorer, rồi mới chạy đợt đầy đủ.
   (Dự án trước còn có bước review độc lập bởi 2 agent cho đợt quan trọng.)
7. Orchestrator chạy nền, state trên đĩa, log riêng; đặt danh sách tài khoản **trước** lần chạy đầu.
8. Trong **5 phút** sau khi phát động: xác nhận MỘT kernel tồn tại và log cho thấy job đang chạy (không chỉ orchestrator ghi "push").

## 3. Sau mỗi đợt

1. `collected` = tổng phiên, `failed` = 0 (hoặc đã xử lý: lỗi hạ tầng → chạy lại y hệt; lỗi code → sửa + đợt mới).
2. Mọi kết quả có `build_commit` + `code_sha` của đợt; `rc = 0` trong manifest.
3. Đối chiếu số kết quả đã merge với danh sách job (bắt tải thiếu âm thầm).
4. So vài ô với run cũ cùng cấu hình (phải trùng).
5. Bảng / hình sinh lại bằng script từ registry, **không gõ tay số liệu**. Mỗi số có run_id hoặc nguồn.
6. Ghi GPU-giờ vào sổ; cập nhật hand-off / STATE / FINDINGS / DECISIONS / ISSUES; commit + push.

## 4. Bằng chứng

- Mức bằng chứng: [V] đo thật, [S] cài đặt + test/mô phỏng, [P] pilot, [R] ghi chép từ nguồn khác, [H] ước lượng, [L] tài liệu.
- Không tune trên tập test; quy tắc quyết định khoá thành code trước khi chạy; không chấm kết quả dở dang.
- Job fail vì hạ tầng → chạy lại **y hệt**.

## 5. Hand-off

- Hand-off mới **thay thế** bản cũ (bản cũ chuyển vào `handoff/archive_YYYY-MM-DD/`); không nối thêm "Part A / Part B"
  (giảm ~50 % lượng phải đọc cho phiên mới).
- Nội dung: 1 trang điểm mới; thí nghiệm; kết quả tích cực và tiêu cực; quyết định; ô chưa chạy và vì sao; bài học vận hành;
  trạng thái + lệnh resume; 3 việc tiếp theo.
- Sổ tài nguyên (GPU-giờ, phiên CPU theo tài khoản) và manifest SHA-256 của file chuẩn.

## 6. Nhiều agent

- Brief agent phụ cùng bộ quy tắc ngay từ đầu: chạy Kaggle mặc định, CLI theo từng ô, kiểm ≤ 2 ô cục bộ.
- Mỗi agent tài khoản CPU riêng; slot GPU qua sổ chung có khoá; một cổng API chung. Dự án trước kết luận **tối đa 2 agent** song song.
- Khi agent khác đang sửa code chung: `git add` theo đường dẫn, không `git add -A`.

## 7. Vòng tự động (khi người dùng giao chạy tự động)

- code → chạy → đọc kết quả → ý tưởng mới → lặp, không hỏi lại từng bước; protocol vẫn áp dụng.
- Khi chạm giới hạn 5 giờ: tạm dừng, hẹn check-in sau khi reset (scheduled task / send_later), không dựa vào tiến trình nền
  (bị giết khi restart). Chờ nền tối đa ~2 h.

## 8. Quy tắc tốc độ của người dùng

- D28: các phương án cho kết quả giống hệt → chọn phương án nhanh hơn.
- D37: không âm thầm chọn đường chậm để khỏi hỏi; thao tác một lệnh làm nhanh hơn → làm ngay (trong quyền) hoặc hỏi ngay.
- D38: (a) mixed plan VM 48 vCPU / phiên 4 vCPU mặc định; (b) straggler > 2 × trung vị → nhân bản; (c) tự nối stage;
  (d) kiểm một kernel chạy trong 5 phút; (e) tái dùng hạ tầng đã kiểm chứng thay vì viết lại.
- Tên thư mục dùng ASCII (không dấu, không khoảng trắng) để tránh lỗi shell và Kaggle.
