# 07. Bổ sung từ nhánh `hmm-2nd-idea` và `hmm-navigation-5` (28/10 → 11/11/2026)

Hai nhánh này **cũ hơn** nhánh `hmm-core-localization` (27/11 → 08/12) mà các file 01–06 lấy làm nguồn. File này chỉ ghi những
gì **mới** hoặc **khác** so với 01–06. Khi hai nguồn mâu thuẫn, ưu tiên nguồn mới hơn (01–06), trừ khi ghi rõ khác.

Viết tắt đường dẫn nguồn:
- **2I** = nhánh `hmm-2nd-idea`
- **N5** = nhánh `hmm-navigation-5` (bao trùm nav 1–4)

Ở cả hai nhánh không có `kernel-metadata.json` nào được commit (metadata do script sinh ra), và không có chuỗi nào giống token.

## 1. API bị chặn theo IP: thận trọng hơn mức 1.5 s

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

## 2. Kernel: push, huỷ, log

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
  - Nhánh cũ còn có bước tự chuyển 2×T4. **Dự án này bỏ bước đó.**
- `Maximum batch GPU session count of 2` dù mình không chạy gì trên tài khoản đó = tài khoản đang bị phiên khác dùng → bỏ qua tài khoản 15 phút (nhánh core: 5 phút).
- `Maximum weekly GPU quota of 30.00 hours` → bỏ qua tài khoản 7 ngày.
- Tài khoản dùng chung với phiên khác thường có kernel lạ (`zc-*`, `vicoqa-*`, `vprspace-*`). **Không đụng vào**; chỉ dùng slot còn trống.
- Slug phải dài ≥ 5 ký tự (`tk-1` → `Title must be at least five characters`).

## 3. GPU (chỉ những gì còn áp dụng khi không dùng T4)

- L4 thật (đo 30/10–07/11):
  - 4 × L4 23 GB, 48 vCPU, RAM 188–197 GB, `/kaggle/working` 20 GB, torch 2.11 + CUDA 13.
  - Kiểm GPU thật bằng `torch.cuda.get_device_properties(i).name` cho mọi `i` (guard đã làm việc này).
- Grant và tên `machine_shape`: xem `02_GPU_RTX_L4.md` §1. Tóm tắt:
  - `NvidiaL4x4` là tên sai; đúng là `NvidiaL4`.
  - Kernel có grant L4 không có internet.
  - Bộ RTX cũ (`arc-prize-2026-arc-agi-3` + `docker_image` BYOD) là phương án dự phòng.
- Hàng đợi có lúc chậm:
  - 31/10: L4 QUEUED > 20 phút sau 4 lần đẩy lại.
  - RTX từng xếp hàng 21 phút.
  - Phiên GPU thứ hai trên cùng tài khoản hay QUEUED lâu hơn phiên thứ nhất.
- Tài khoản chưa xác minh số điện thoại không được cấp GPU → chạy `gpu_probe` cho mỗi tài khoản mới.
- Tài khoản `mucnokieu`: GPU hay bị người khác dùng → nhánh cũ chỉ dùng tài khoản này cho CPU.
- Sức chứa đo được:
  - Một phiên L4 (189 GB) chạy tối đa 12 job Boreas 8448 chiều; 23 job → OOM rc −9.
  - Một phiên CPU 30 GB chạy tối đa 2 job (1 job khi bản đồ lớn).
  - Nên đo RAM đỉnh bằng **chính job thật** trước đợt lớn.
- Chạy lại cùng job trên GPU khác bản cũ ≤ 0.004 mỗi run. Cache float32 so với float64 lệch ở biên ngưỡng. Với dự án quantize: ghi rõ precision và so sánh trên cùng phần cứng.
- Lịch sử tài khoản có L4 / hết quota (30/10 → 11/11) chỉ để tham khảo; trạng thái hiện tại phải đo lại bằng `gpu_probe`.
  - Ngày 05/11, 16 tài khoản cùng hết quota tuần.
  - Quota tuần là nút cổ chai thật khi chạy nhiều đợt L4 liên tiếp.

## 4. Token và tài khoản

- Nhánh cũ lưu mỗi token một file (`~/.kaggle/tok_<username>`, chmod 600). Nhánh core gom về `$SP/secrets/accounts.tsv`; dùng cách mới.
- **Ghi token vào `~/.bashrc` bị sandbox từ chối.** Không thử lại.
- Biết token thuộc tài khoản nào: `KAGGLE_API_TOKEN=<tok> kaggle config view`, chạy trong wrapper, không in token.
  - Tên hiển thị khác username (ví dụ "CaoTienMinh" là `caotienminh1`) → luôn lấy username từ `config view`.
- Kiểm token còn sống: `kag.sh <acc> kernels list --mine --page-size 1`.
- Chính sách số tài khoản thay đổi nhiều lần trong nhánh cũ: 4 → 8 → 10 tài khoản. Mỗi lần bị chặn API thì bớt 1 tài khoản. Một số tài khoản được giữ riêng cho người dùng (`reserved_accounts.txt`).
  - **Dự án này: hỏi người dùng danh sách và giới hạn trước đợt đầu** (`kaggle_ops/config.json`).
- Dataset dùng chung được đăng dưới một tài khoản chủ (nhánh cũ: nhatlong1103). Cuộc thi có luật "one account" thì chỉ nộp bài từ một tài khoản.
- Tài khoản chưa chấp nhận luật cuộc thi thì không gắn được dữ liệu của cuộc thi đó.

## 5. Dataset, upload, tải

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

## 6. Container, tiến trình, git

- **Dừng tiến trình:**
  - `pkill -f <mẫu>` khớp cả shell của chính mình (exit 144). Dùng `pgrep -f "[r]un_x.py"` hoặc PID cụ thể.
  - Dừng bằng PID của tiến trình **python**, không phải vỏ bash (từng có hai monitor ghi cùng một state).
  - `cd X && cmd &` chỉ đổi thư mục trong subshell → dùng đường dẫn tuyệt đối.
  - `rm` với biến → `"${M:?}"`.
- **Monitor:**
  - Monitor chết vì `ProxyError … IntrospectToken` nhưng vẫn ghi `DONE:error` dù kernel còn RUNNING. Lỗi mạng của chính mình không được coi là trạng thái kernel.
  - Lập lịch poll phải hỏi kernel quá hạn lâu nhất trước. Ưu tiên tài khoản của lần gọi trước làm 21 kernel không được hỏi trong 50 phút.
- **Giới hạn của agent:**
  - Tác vụ nền có trần khoảng 2 giờ.
  - Waiter chờ một đợt đã dừng sẽ chờ mãi.
  - `… | tail -20` mất hết output khi job bị `timeout` giết → ghi thẳng ra file log với `flush=True`.
- **Container:** 4 CPU, 15 GB RAM. Sau khi khởi động lại phải cài lại các gói pip đã cài thêm. Ghi tên đợt đang chạy vào file trạng thái để resume.
- **Git:**
  - Không force-push. Hai phiên push cùng branch → `git fetch` và merge/rebase trước khi push.
  - `os.walk` không theo symlink thư mục → `followlinks=True`.
  - Nhiều job cùng tạo symlink trong `/tmp` → mỗi tiến trình dùng `tempfile.mkdtemp()` riêng.

## 7. Vòng tự động dài (AUTOLOOP, 04–05/11)

Người dùng giao "tự chạy tiếp 12 tiếng". Mẫu đã dùng:
- File trạng thái `handoff/AUTOLOOP.md`. **Mọi lần thức dậy** (tin hẹn giờ hoặc container khởi động lại) đọc file này trước và cập nhật sau mỗi bước.
- Tự đánh thức bằng tin nhắn hẹn giờ khoảng mỗi 2 giờ.
- Đăng ký thí nghiệm, commit và push **trước** khi chạy tập kiểm tra.
- Ngừng đẩy đợt mới khi không đợt nào kịp xong trước hạn.
- Trong lúc GPU chạy, CPU chuẩn bị dữ liệu cho bước kế tiếp.
- Container khởi động lại lúc 00:05; monitor chạy lại từ state, không mất kernel nào.

## 8. Quy tắc người dùng bổ sung (nhánh cũ)

- 03/11: code xong phải tự rà lại code + công thức và **chạy thử đầu-cuối** trước khi chạy thật.
- Thăm dò bằng chính job thật của đợt trước khi chạy đợt lớn: đo thời gian mỗi đơn vị dưới tải đầy, RAM đỉnh, so GPU với CPU.
- Tách job theo seed để cắt đuôi dài (61 → ~20 phút).
