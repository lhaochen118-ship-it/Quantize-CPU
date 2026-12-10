# Cách làm hay: code điều phối và kiểm chứng

- **Test giả lập Kaggle với đồng hồ giả** (10/12/2026): `FakeKaggle` mô phỏng hàng đợi, NO_GPU, sai GPU, giới hạn 2 phiên/tài khoản, lỗi code; đồng hồ giả chạy hàng chục giờ mô phỏng trong vài giây. Mọi quy tắc điều phối (vòng RTX×5 → L4×5 → RTX, T4 tràn, fill-first) đều có test. Code: `kaggle_ops/tests/test_gpu_dispatch.py`, `test_sched.py`.
- **Preflight trước khi tốn tài nguyên** (10/12/2026): stage kernel như khi push thật, rồi kiểm metadata/grant/guard/compile/kích thước. Chạy một lần trước lần push đầu và sau 5 lần RTX thất bại. Lợi ích: code hỏng bị bắt với 0 giờ GPU. Code: `gpu_dispatch.preflight`.
- **Trạng thái ghi nguyên tử + resume bằng cùng một lệnh**: `os.replace` từ file tạm; chạy lại lệnh thì gắn lại phiên đang chạy, không push trùng. Đã sống sót 3 lần container restart/24 h ở HMM. Code: `orchestrate.atomic_json`, `gpu_dispatch.Dispatcher`.
- **Chính sách nằm trong `config.json`, không hard-code**: tài khoản, T4-only, thời gian chờ, số lần thử, cổng API. Đổi quy tắc không phải sửa code. Code: `kaggle_ops/accounts.py`.
- **Sửa file an toàn bằng script**: hàm `rep(a, b)` với `assert a and a in s`; mọi thay thế xong mới ghi file; script lưu trong scratchpad để chạy lại (xem `experience_faults/experiences_code.md` Q1, Q3).
- **Tách tài liệu bằng script theo tiêu đề** thay vì chép tay: không sót đoạn nào; mục chưa phân loại làm script báo lỗi (`KeyError`) thay vì bị bỏ âm thầm (dùng khi sắp xếp lại repo 10/12/2026).
- **Known-answer check** cho scorer/bộ lọc trước đợt thật (A88, A95).
- **Ghi `build_commit` + `code_sha`** vào mỗi kết quả (A36).
