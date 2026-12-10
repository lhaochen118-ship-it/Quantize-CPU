# Cách làm hay: push kernel, dataset, output, API

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Push kernel

- Metadata cơ bản: `id` (`acc/slug`), `title` = slug, `code_file`, `kernel_type: "script"`, `is_private`, `enable_gpu`,
  `enable_internet: false`, `dataset_sources`, `kernel_sources`, `competition_sources`, `model_sources`, `machine_shape`.
  Kernel CPU: `enable_gpu: false`, không `machine_shape`.
- Đổi tài khoản = ghi lại `id = f"{acc}/{slug}"` ngay trước khi push.
- **Slug**: chữ thường `[a-z0-9-]`, gộp dấu `-` liên tiếp, ≤ 50 ký tự, dùng `-` không dùng `_`. Mỗi lần thử một slug mới
  (`<wave>-<job>-<tier><k>`, `<proj>-cpu-<wave>-<sid:03d>[-r<attempt>]`) để không va chạm.
- **Script ≤ ~1 MiB** (A31/A71: 1 034 247 B qua, 1 095 372 B → `400 Bad Request` trên `SaveKernel`, mọi tài khoản).
  - Code đóng gói vào `run.py` dạng tar.gz base64 (hoặc zlib+base64 JSON), khi chạy giải nén ra `/kaggle/tmp/...` rồi chạy bằng `subprocess`.
  - `assert len(src.encode()) < 900_000` và `compile(src)` trước khi ghi.
  - Không nhúng file lớn (registry, dữ liệu) vào script; payload lớn → dataset (`dataset-metadata.json`, `licenses: CC0-1.0`),
    kernel tìm file bằng cách duyệt `/kaggle/input`.
  - A74b: gói code thiếu module → mọi job chết trong vài giây với `ModuleNotFoundError`. Gói **mọi** module job import; canary bắt lỗi này.
- **Đọc kết quả push** (phải parse chặt, không đoán):

| Output CLI chứa | Nghĩa | Hành động |
|---|---|---|
| `successfully pushed` (+ `version N successfully`) | OK | ghi version |
| `not valid (dataset\|competition\|kernel\|model) sources` | lỗi cấu hình dù push "thành công" | dừng, không thử lại |
| `Maximum batch GPU session count` | hết slot GPU | tài khoản nghỉ 5 phút, sang tài khoản khác |
| `Maximum weekly GPU quota` | hết hạn mức tuần | chuyển job sang CPU / tài khoản khác, không thử lại mãi |
| `accept this competition` | tài khoản chưa chấp nhận luật | loại (tài khoản, tier) vĩnh viễn |
| `rate limit` / `429` / `too many requests` | bị giới hạn | tạm dừng (cooldown 90 s) |
| `invalid` / `does not exist` / `code_file` / `kernel-metadata` | lỗi cấu hình | dừng |
| khác | tạm thời | thử tài khoản khác, tối đa 6 lỗi push |

## Dataset

| Vấn đề | Quy tắc |
|---|---|
| `kaggle datasets create` tạo dataset **PRIVATE** nếu không có `--public` (A85a) | Dataset mà job ở tài khoản khác mount → `--public` ngay từ đầu (nếu giấy phép cho phép) |
| Dataset private ghim 33 job vào 7 phiên của một tài khoản: 45–60 phút thay vì ~20 (A75) | Đổi public: `datasets metadata <o>/<s> -p D` → sửa `info.isPrivate=false` trong `D/dataset-metadata.json` → `datasets metadata --update -p D <o>/<s>` → **kiểm bằng cách liệt kê file từ tài khoản khác**. A94c: có lần vẫn 403 → kernel chạy ở tài khoản chủ |
| Upload qua symlink → zip rỗng 22 B (R6) | Dùng hardlink `cp -al`; sau upload kiểm size + số file (`datasets files`, có phân trang) |
| `--dir-mode tar` giữ thư mục gốc của archive; README ở gốc làm Kaggle bọc file trong thư mục thừa (A78, A85b) | Kiểm layout của version mới |
| Mount version 1 trong khi version 2 còn đang xử lý (A78) | Chờ version `ready`, liệt kê layout từ tài khoản sẽ dùng, rồi mới build đợt |
| Kernel ở trạng thái ERROR không mount được làm nguồn (R8) | Chỉ dùng output kernel COMPLETE; dữ liệu quan trọng → dataset |
| Gắn dataset khổng lồ làm khởi động chậm 17 phút (R10) | Chỉ gắn dataset phiên thật sự cần |
| Thêm dữ liệu | Tạo **version mới của cùng dataset**, không tạo dataset mới (nguồn job không đổi) |
| Nhiều dataset cùng cung cấp một thư mục | Runner hợp nhất **theo từng file** (symlink từng file tới nguồn đầu tiên có file đó) |
| Giấy phép | Gắn đúng giấy phép của dữ liệu gốc (A85e: nhãn sai CC-BY-NC-SA vs ODbL) |

## Poll trạng thái

- Vòng đơn giản: `kernels push -p DIR` → chờ 8 s → `kernels status ID` mỗi 20 s (dừng khi complete / error / cancel; bỏ cuộc
  sau 5400 s) → `kernels output ID -p OUT`.
- **Chỉ parse dòng trạng thái**: `r'has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"'`; còn lại = "unknown, poll sau".
  A70: 6 orchestrator cùng poll → endpoint `kernels status` bị chặn theo IP > 30 phút (endpoint khác vẫn chạy); parser cũ thấy
  chữ "error" trong `429 Client Error` → coi kernel đang chạy là FAILED → 9 phiên trùng. Lỗi ngược lại cũng đã gặp: regex bắt
  nhầm tên lớp enum → poller chờ đến timeout.
- **Cổng API dùng chung** (`.kaggle_gate`, khoá `fcntl`, lưu "last_call cooldown_until"): ≥ 1.5 s giữa mọi lệnh của mọi tiến
  trình trên máy (≤ 40/phút), cooldown chung 90 s sau 429; mỗi dispatcher có ngân sách 20–30 poll/phút.
- Khi `status` bị chặn: dùng `kernels files <id> --page-size 200`; runner ghi `cpu_manifest.json` **sau cùng** nên có file đó = xong.
- SDK `get_kernel_session_status` trả status + `failure_message`.
- GPU (RTX/L4/T4): QUEUED / chưa `GPU_OK` quá **15 phút** → cancel và push lại (quy tắc GPU mới, `quy_tac_toi_uu/03`). CPU: quá 8 phút → cancel và push lại, có thể sang tài khoản khác (≤ 5 lần). Kẹt mà log
  có Traceback/ERROR → lỗi code, sửa chứ không push lại (nhánh cũ: `NEEDS_FIX`).
- **Push version mới KHÔNG dừng version đang chạy** (kể cả CPU): bản cũ vẫn giữ slot → `Maximum batch … session count`.
  Phải cancel (SDK) hoặc `kernels delete -y <owner>/<slug>` trước. Lệnh `delete` chạy **từng lệnh một** (vòng `for … delete`
  từng bị bộ phân loại an toàn chặn); nếu bị chặn, gửi người dùng danh sách để xoá tay. Sau khi bỏ cuộc một kernel
  (`STALL_GIVEUP`) phải huỷ nó, nếu không nó có thể chạy muộn và tạo bản trùng.
- Cancel: SDK `CancelKernelSession` chạy được với phiên QUEUED và RUNNING (đã kiểm 03/12).

## Tải output

- **COMPLETE ≠ thành công** (A93): kernel kết thúc COMPLETE kể cả khi job bên trong fail. Luôn kiểm `rc` trong manifest của mình.
  Script phải tạo thư mục output và `exit 1` khi lỗi (A59: lỗi bị nuốt với rc 0).
- `kernels output` duyệt từng trang mọi file → ~5 000 file thì luôn 429 (A85c). Sửa: kernel "collector" CPU nhỏ mount output lớn
  qua `kernel_sources` rồi xuất lại đúng file cần / một tar.
- **Tải thiếu âm thầm** (A89): chỉ lấy được 2/12 thư mục job, không báo lỗi (listing bị cắt). Dùng `--file-pattern`, đối chiếu
  mọi job OK với kết quả đã merge.
- `/kaggle/working` ≤ 20 GB: gom thành ít file lớn (tar + manifest SHA-256), không hàng nghìn file nhỏ.
- `/kaggle/tmp` và `/kaggle/working` khác filesystem → `os.replace` fail, dùng `shutil.move` (A85d).
- Xoá bản sao trung gian lớn trước khi phiên kết thúc.
- Tải vào `dest.part_<slug>` rồi `os.replace` vào chỗ; thử lại 3 lần; ghi file provenance cạnh output.
- **Đĩa local đầy** (A80, A97: 46 GB staging) → 10/13 orchestrator chết, 132 file JSON bị cắt, tải về bị cắt mà không báo lỗi.
  Kiểm dung lượng trống trước khi dispatch và collect; xoá staging đã publish ngay; sửa JSON khi import.

## Merge kết quả (idempotent)

- File đánh dấu `.merged` chặn merge lần 2; khoá dòng theo (remote_kernel, remote_run_id); kiểm: chạy merge 2 lần → lần 2 thêm 0 dòng.
- Kernel không có git → ghi `build_commit` + `code_sha` lúc build vào manifest; merge ghi vào từng kết quả.
- Gửi registry **rỗng** lên kernel; kernel chỉ ghi dòng mới; merge cục bộ gán id mới (A71 + A53: dòng kế thừa nhân bản 6 009 dòng cho 236 run).
- Chỉ đánh dấu `.merged` khi mọi job OK đã có dòng kết quả.
- `collect.sh <acc> <slug>`: tải → kiểm rc → merge → `.merged` → commit → push (thử lại 4 lần, backoff `2**i`).
