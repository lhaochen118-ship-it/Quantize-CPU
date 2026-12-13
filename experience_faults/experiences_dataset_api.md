# Lỗi đã mắc: dataset, output, API Kaggle

Mỗi dòng là thời gian đã mất thật. Thêm lỗi mới theo mẫu trong `experience_faults/README.md`.

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Sự cố → quy tắc

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| R10/k09 | Mount dataset 200 GB → +17 phút khởi động (tính toán chỉ 8.45 phút) | Chỉ mount cái cần |
| A31/A71 | Script > ~1 MiB → HTTP 400 mọi tài khoản | Payload lớn → dataset; registry rỗng |
| A70 | Poll dày → status endpoint bị chặn theo IP; lỗi 429 đọc thành FAILED → 9 phiên trùng | Chỉ parse dòng status; cổng API chung 1.5 s + cooldown 90 s |
| A75 | Dataset private ghim cả đợt vào một tài khoản (45–60 phút thay vì 20) | Dataset public từ đầu; hỏi/làm ngay thay vì chịu chậm (D37) |
| A78 | Mount version cũ khi version mới còn xử lý; README làm lệch layout | Chờ `ready`, liệt kê từ tài khoản dùng |
| A85 | Dataset mặc định private; tar giữ thư mục gốc; ~5 000 file output → 429; `/kaggle/tmp` ≠ `/kaggle/working` | `--public`; kiểm layout; gom output; `shutil.move` |
| A89 | `kernels output` tải 2/12 thư mục mà không báo lỗi | `--file-pattern`; đối chiếu danh sách job |
| A93 | Kernel COMPLETE dù job fail | Kiểm `rc` trong manifest khi import |
| R6 | Upload qua symlink → zip rỗng 22 B | Hardlink; kiểm size/số file |
| R7 | Timeout 120 s cắt upload lớn | `KAG_TIMEOUT` ≥ 1800 s |
| R8 | Kernel ERROR không mount được | Chỉ dùng kernel COMPLETE |
| A94c | `datasets metadata --update isPrivate=false` không có hiệu lực (403 từ tài khoản khác) | Kiểm từ tài khoản khác; dự phòng: chạy ở tài khoản chủ |

## Bổ sung từ nhánh cũ: API bị chặn theo IP

_Nguồn: HMM-Develop nhánh `hmm-2nd-idea` + `hmm-navigation-5` (28/10–11/11/2026)._


| Ngày | Chuyện gì xảy ra | Hậu quả |
|---|---|---|
| 01/11 ~11:45 | 59–80 tiến trình `run_kernel.py`, mỗi cái poll 30 s (≈ 2 lệnh/s từ một IP) | Mọi lệnh trả `You have been rate limited`, kể cả với tài khoản mới. 10 tài khoản coi như "bị giới hạn": chỉ chờ kernel đang chạy xong, không đẩy kernel mới |
| 03/11 12:31 và 13:02 | Kéo hàng chục output (mỗi `results.tar` 0.3–0.6 GB) cùng lúc với nhiều vòng `datasets status` song song trên 9 tài khoản | Bị chặn lại ngay sau khi hết 30 phút nghỉ |

Cấu hình đã dùng sau đó:
- `central_monitor.py`: `--gap 15` (giãn ×1.5 tới 120 s khi bị chặn) và `--backoff 600`.
- Người dùng chốt ("chỉ 1–2 luồng kẻo bị ban", 01/11): `--gap 60 --run-poll 1800 --backoff 1800`, tức ≤ 1 lệnh/phút và nghỉ 30 phút.
- Sau một đợt lớn: kéo output cách nhau ≥ 45 s. Mỗi lần bị chặn thì bớt 1 tài khoản nhận kernel mới.

So với nhánh core (12/2026): cổng chung 1.5 s (≤ 40 lệnh/phút cho **mọi** tiến trình cộng lại) vẫn chạy ổn trong 01–08/12.

**Quy tắc cho dự án này:**
- 1.5 s là **giới hạn trên** của tốc độ, không phải mục tiêu.
- Bị chặn một lần → tăng `api_min_gap_s` lên 15–60 s.
- Không chạy vòng `status` song song trên nhiều tài khoản.
- Tải output lớn phải tuần tự và giãn cách.
- `kaggle_ops` đã làm sẵn: cổng chung, cooldown **gấp đôi mỗi lần bị chặn liên tiếp** (90 s → tối đa 30 phút), giãn cách chỉnh trong `config.json`.

## Bổ sung từ nhánh cũ: push / huỷ / log kernel


- **Push version mới không dừng version đang chạy** (kể cả CPU). Bản cũ vẫn giữ slot.
- Huỷ: nhánh cũ chỉ có `kaggle kernels delete -y <owner>/<slug>`. Nhánh core có SDK `CancelKernelSession` (đã kiểm 03/12): dùng cách này trước.
- `delete` chạy **từng lệnh một**. Vòng lặp xoá hàng loạt từng bị bộ phân loại an toàn chặn ("Unverifiable Deletion Scope"). Nếu bị chặn, gửi người dùng danh sách để xoá tay.
- Sau `STALL_GIVEUP` phải huỷ kernel, nếu không nó có thể chạy muộn và tạo bản trùng.
- Nhánh cũ không xem được log khi kernel đang chạy. Quy tắc "RUNNING mà im 60 phút → restart" đã **giết hai kernel khoẻ** (28/10).
  - Nhánh core có `GetKernelSessionLogsStream` cho kernel đang chạy.
  - Quy tắc: không huỷ kernel RUNNING chỉ vì chưa có output.
- Ngưỡng kẹt hàng đợi do người dùng đặt:
  - 30/10: 10 phút, tối đa 3–4 lần.
  - 01/11: 8 phút cho L4/CPU, tối đa 5 lần.
  - Kẹt mà log có Traceback/ERROR → `NEEDS_FIX` (sửa code), không đẩy lại.
  - Nhánh cũ còn có bước tự chuyển 2×T4. **Dự án này không làm vậy**: việc lớn chỉ quay vòng RTX ↔ L4; T4 chỉ cho job `t4_ok`.
- `Maximum batch GPU session count of 2` dù mình không chạy gì trên tài khoản đó = tài khoản đang bị phiên khác dùng → bỏ qua tài khoản 15 phút (nhánh core: 5 phút).
- `Maximum weekly GPU quota of 30.00 hours` → bỏ qua tài khoản 7 ngày.
- Tài khoản dùng chung với phiên khác thường có kernel lạ (`zc-*`, `vicoqa-*`, `vprspace-*`). **Không đụng vào**; chỉ dùng slot còn trống.
- Slug phải dài ≥ 5 ký tự (`tk-1` → `Title must be at least five characters`).

## Bổ sung từ nhánh cũ: dataset, upload, tải


- **Dataset code theo từng tài khoản:**
  - Hai lần cập nhật cùng lúc trên một tài khoản sẽ đè version của nhau → cập nhật tuần tự.
  - Phải chờ `datasets status` = `ready` trước khi push kernel. Nếu không, kernel mount **version code cũ** và cờ mới bị bỏ qua mà không báo lỗi.
  - Cách kiểm: in khoá phiên bản code ra JSON đầu ra.
  - Bỏ qua upload khi hash code không đổi.
  - Chuyển kernel sang tài khoản khác thì phải đồng bộ code trước.
  - (`kaggle_ops/cpu_runner` nhúng code vào script nên tránh được cả nhóm lỗi này; còn ≤ 1 MB.)
- **Giới hạn tên:**
  - Dataset: title 6–50 ký tự, subtitle 20–80 ký tự. Title quá dài thì upload hỏng **sau khi** đã đẩy hết dữ liệu (4.4 GB).
  - Tên file log > 255 ký tự → `OSError: File name too long`.
- **Lỗi upload:**
  - `499 Client Error` nhưng dataset vẫn được tạo → luôn đếm số file sau khi upload.
  - Kaggle bỏ ký tự `+` khỏi tên file.
  - Kaggle **tự giải nén zip** khi upload.
  - Nhiều tiến trình publish dùng chung một thư mục stage sẽ đè nhau.
  - Tốc độ upload khoảng 18 MB/s.
- **Tải:**
  - Tải nguyên dataset bằng một lệnh, không dùng hàng trăm lệnh từng file (dễ bị chặn).
  - Danh sách file dài cần phân trang (`page_token`).
  - Tải ẩn danh dataset public **trả 404 từ 11/11** → không dựa vào cách này.
- **Kernel có internet:**
  - Một kết nối HTTP tới S3 khoảng 15 MB/s; 16 kết nối Range khoảng 138 MB/s; 32 kết nối tụt về 60 MB/s.
  - `curl | tar` có thể treo vô hạn.
- **Không cho kernel tự đăng dataset bằng token**: token sẽ phải nằm trong kernel, là rủi ro lộ token.
- **Output:**
  - Monitor phải chép mọi file trung gian cần cho phân tích sau. Lần thiếu đã phải tải lại 39 `results.tar`.
  - Collector của đợt cũ có thể ghi đè kết quả đợt mới → mỗi đợt một thư mục riêng.

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| D10 (10/12/2026) | `publish_dataset` tạo gate API ở `$SP/orch/.kaggle_gate`, còn orchestrator đang chạy dùng `<--scratch>/.kaggle_gate` (`$SP/w1/k`): hai gate riêng, nên "gate dùng chung theo IP" không còn dùng chung (lần đầu còn lỗi `FileNotFoundError` vì thư mục chưa có) | Mọi công cụ gọi Kaggle khi orchestrator đang chạy phải trỏ **cùng thư mục gate**: `publish_dataset --scratch <scratch của orchestrator>`; kiểm `ls <scratch>/.kaggle_gate` trước khi chạy |
| D11 (10/12/2026) | `datasets create` 1.4 GB thành công nhưng CLI chỉ in thanh tiến trình (không có "success/created") → `publish` coi là thất bại, upload lại sang owner thứ hai → **2 bản trùng** (nhatlong1103 và yuan1103) | Sau `create`/`version`, hỏi `datasets status`: ready/pending = đã lên, không thử owner khác. Test hồi quy trong `kaggle_ops/tests/test_publish_dataset.py` |
- **`kaggle datasets files` chỉ trả 20 file mỗi trang** (13/12): `publish_dataset.py` in "first page lists 201" dễ hiểu nhầm. Muốn xác nhận đủ file phải lặp `--page-token` (lấy từ dòng `Next Page Token = …`) tới hết; `nhatlong1103/qsa-perquery-npz` cần 13 trang để đếm đủ 255 file.
