# 06. Lưu dataset và kết quả tái sử dụng thành Kaggle dataset PUBLIC

**Quy tắc (người dùng 10/12/2026):**
- Lưu tất cả dataset và kết quả có thể tái sử dụng thành Kaggle dataset **public** trên tài khoản `nhatlong1103`. Nếu tài khoản này bận thì lưu sang `yuan1103`.
- Các tài khoản khác chỉ cần import (mount) về, nhờ vậy giảm thời gian chạy.

## Cái gì phải lưu

- Dữ liệu đã tiền xử lý, đặc trưng / embedding trích ra, checkpoint mô hình, model đã quantize.
- Kết quả trung gian mà bước sau dùng lại.
- Bảng kết quả cuối mỗi đợt.
- **Không** lưu: token, file tạm, thứ tái tạo được trong < 1 phút.

## Cách làm (một lệnh)

```bash
python3 -m kaggle_ops.publish_dataset <thư_mục> <slug> --title "Tiêu đề 6-50 ký tự" --note "nội dung, đợt, commit"
```

Công cụ tự làm các việc sau (mỗi việc là một bài học cũ):
- `--public` ngay khi tạo. Dataset private không mount được từ tài khoản khác (A85a, A75: chậm 45–60 phút).
- Thử `nhatlong1103` trước. "Bận" (rate limit, lỗi máy chủ, timeout, không có token) thì chuyển sang `yuan1103` (`config.json: dataset_owners`).
- Dùng hardlink, không symlink (symlink → zip rỗng 22 B). Thư mục con được upload bằng `-r zip`.
- Kiểm trước khi upload: title 6–50 ký tự (title sai thì upload hỏng **sau khi** đã đẩy hết dữ liệu), slug ≥ 5 ký tự; cảnh báo nếu tên file có `+` hoặc có file `.zip` (Kaggle tự giải nén).
- Chờ `ready` rồi đếm số file trên Kaggle. Lỗi 499 có thể vẫn tạo ra dataset, nên phải đếm.
- **Cùng nội dung (sha256) đã đăng rồi → không upload lại**, trả về dataset cũ.
- Ghi một dòng vào `DATASETS.md` (danh mục ở gốc repo). Agent phải đọc danh mục này **trước** khi tính lại thứ gì.

`--dry-run` chỉ kiểm tên/title, tính sha256 và cho biết nội dung đã có chưa.

## Quy ước tên

- slug: `qa-<loại>-<tên>-<phiên bản>`, ví dụ `qa-feat-imagenet-val-v1`, `qa-res-w3`. Chỉ dùng `a-z 0-9 -`.
- Kernel dùng dataset: `"dataset_sources": ["nhatlong1103/qa-feat-imagenet-val-v1"]`.
  - Chỉ mount dataset cần: mount 200 GB làm khởi động chậm thêm 17 phút.
- Output của một kernel mà tài khoản khác cần ngay → đặt kernel **public** (`gpu_dispatch --public`, `build.py --public`) và mount bằng `kernel_sources`. Như vậy không phải tải về rồi đăng lại.

## Lưu ý

- Mỗi lệnh upload/status đều đi qua cổng API chung (tính vào giới hạn theo IP). Upload tuần tự, không song song nhiều thư mục.
- Thay nội dung một dataset → version mới. Kernel phải chờ `ready` mới mount (A78).
- Chưa kiểm live sau khi viết (10/12/2026): lần đầu dùng hãy xem log, đối chiếu số file.
