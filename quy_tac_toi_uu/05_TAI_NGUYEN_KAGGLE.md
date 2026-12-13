# 05. Tận dụng triệt để tài nguyên Kaggle miễn phí

**Quy tắc (người dùng 10/12/2026):**
- Mỗi tài khoản chạy cùng lúc **2 phiên GPU commit + 5 phiên CPU commit**. 40 tài khoản = 80 phiên GPU + 200 phiên CPU cùng lúc. Tài nguyên này miễn phí: tận dụng triệt để.
- **Đẩy hết tác vụ lên CPU Kaggle.** Chỉ tác vụ bắt buộc phải chạy bằng CPU của Claude mới để lại cho CPU Claude.
- **Lấp đầy các phiên CPU và GPU của một tài khoản trước**, hết chỗ mới lấp sang tài khoản mới.
- Tài khoản `mxuanquy` và `yeshenhi`: bị loại ngày 10/12/2026, người dùng cho dùng lại ngày 12/12/2026 (CPU vòng 4); `kaggle_ops/config.json` → `excluded` giờ rỗng. Tài khoản bị cấm sau này vẫn liệt kê ở đó; `accounts.granted()` lọc bỏ chúng cho mọi loại phiên (CPU, GPU, dataset).

## Cái gì chạy ở đâu

| Chạy trên CPU của Claude (container) | Chạy trên Kaggle |
|---|---|
| Viết/sửa code, đọc tài liệu | Mọi tính toán thật: thí nghiệm, đánh giá, tiền xử lý, sinh dữ liệu |
| Test đơn vị nhỏ, giả lập (`kaggle_ops/tests`) | Canary 2–3 ô và đợt đầy đủ |
| Điều phối: `plan` / `orchestrate` / `gpu_dispatch` / `collect` | Mọi việc > 2 ô hoặc > ~10 phút (D36) |
| Tổng hợp kết quả nhỏ, vẽ bảng | Gom/merge kết quả lớn (phiên CPU riêng) |

Lý do: container chỉ có 4 vCPU và có thể khởi động lại bất cứ lúc nào (mất job đang chạy). Trong khi đó Kaggle có hàng trăm phiên rảnh.

## Lấp đầy từng tài khoản (fill-first)

- Thứ tự tài khoản: `kaggle_ops/config.json: cpu_priority`, sau đó các tài khoản có token còn lại theo thứ tự trong `accounts.tsv`.
- `orchestrate.py` (CPU) và `gpu_dispatch.py` (GPU) chọn tài khoản theo thứ tự đó, lấy tài khoản đầu tiên còn slot trống. Tài khoản 1 đủ 5 CPU + 2 GPU rồi mới sang tài khoản 2. Có test khẳng định điều này (`test_mixed_fill_first`).
- Planner mặc định `plan_eps = 0`: chọn makespan nhỏ nhất, dùng bao nhiêu phiên/tài khoản cũng được.
  - Tuỳ chọn cũ (`eps > 0`, "ít tài khoản nhất trong 5 % makespan") chỉ dùng khi người dùng yêu cầu tiết kiệm tài khoản.
- Phiên GPU rảnh mà không còn việc GPU → dùng VM 48 vCPU của phiên L4 cho việc CPU rất nặng (`plan --l4`). Phiên này tốn hạn mức GPU nên chỉ dùng khi nó rút ngắn makespan.

## Giới hạn thật cần tôn trọng

| Giới hạn | Giá trị | Hệ quả |
|---|---|---|
| Phiên CPU / tài khoản | 5 (4 vCPU, ~30 GB RAM, 12 h) | `cpu_slots` |
| Phiên GPU / tài khoản | 2 (RTX + L4 + T4 + "CPU trên VM L4" cộng chung) | `gpu_slots`, sổ slot chung `$SP/gpu_slots.json` |
| GPU-giờ / tuần / tài khoản | 30 (L4 x4 = 4 GPU-giờ mỗi giờ) | Ghi sổ trong `gpu_ledger.jsonl` |
| **API Kaggle theo IP** | ≤ 40 lệnh/phút cho **mọi** tiến trình (cổng 1.5 s); đầu tháng 11 bị chặn 30+ phút khi ~2 lệnh/s | Với 280 phiên, **API là nút cổ chai**: poll thích nghi, chỉ poll phiên đang chạy, tải output tuần tự |
| Container điều phối | 4 vCPU, có thể restart | Mọi trạng thái trên đĩa, resume bằng một lệnh |

Với 40 tài khoản: tối đa 280 phiên chạy cùng lúc. Cổng API 40 lệnh/phút nghĩa là mỗi phiên chỉ được poll khoảng 7 phút một lần. `orchestrate` đã poll thích nghi (phiên dài thì poll thưa). Đừng chạy thêm poller riêng.

## Trước đợt lớn

1. Xác nhận danh sách tài khoản + thứ tự với người dùng (`config.json`). Token do người dùng tự đặt vào `$SP/secrets/accounts.tsv`.
2. `gpu_probe` trên pool GPU (grant, tên GPU, tài khoản T4).
3. Canary 2–3 ô trên CPU Kaggle.
4. Lập kế hoạch → chạy → collect tự động.

## Luật người dùng chốt ngày 12/12/2026
- **Tài khoản Hoa Viên** (vhonghoavin, elisevo, seeksnap, vohoanghoavien): GPU chỉ dùng vào **thứ Sáu**; CPU không giới hạn, dùng thoải mái.
- **Tài khoản được giao "chỉ CPU"** (nhannguyen24, nhtgiangc, dangnguyenngoc, internswe, nhtnguyn1234, anhho99, bundau123, trnthm12, duykhangh, thnhnhtmonster, longnguyen999): không chạy GPU.
- **Khi người dùng đặt hạn**: tính số tài khoản tối thiểu cần giữ để kịp hạn (cộng dự phòng). Trả phần thừa, gửi **tên + token ngay trong khung chat** nếu người dùng yêu cầu, kèm giờ job cuối cùng của mình trên tài khoản đó chắc chắn xong. Tài khoản đã trả không nhận job mới; job đang chạy để chạy xong rồi thu kết quả.
- Tài khoản người dùng lấy lại thì không dùng nữa, kể cả khi token vẫn còn trong file, trừ khi người dùng cho lại.
- **tn7012** có nguy cơ lỗi (người dùng cảnh báo): Kaggle chỉ cho 1 phiên CPU và phiên đó cũng QUEUED.
- **Ít token nhất mà không giảm chất lượng** (người dùng 12/12): không theo dõi định kỳ dày đặc; dùng tác vụ lên lịch để tự khởi động lại; tổng hợp một lần khi gần xong.
