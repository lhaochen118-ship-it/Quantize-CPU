# 02. Code tối ưu nhất có thể và chính xác tuyệt đối

**Quy tắc (người dùng 10/12/2026):**
- Trước mỗi lần chạy code, kiểm tra kỹ để code tối ưu nhất có thể, không sót chỗ nào chưa tối ưu.
- Code phải chính xác tuyệt đối, không được có bất kỳ lỗi nào.

Không ai "hứa" được code không lỗi. Cách đạt được là **cổng kiểm bắt buộc**: code chỉ được chạy thật khi đã qua mọi cổng dưới đây. Cổng nào không áp dụng thì ghi lý do.

## Cổng 1: đúng (trước khi chạy bất cứ gì tốn tài nguyên)

1. **Đọc lại diff** của chính mình, từng dòng. Tìm: biến sai tên, off-by-one, chia cho 0, `None`, đơn vị (giây/phút, GB/GiB), dtype.
2. **Biên dịch**: `python3 -m py_compile <file>`. Kernel GPU: `gpu_dispatch` tự chạy **preflight** (compile + metadata + grant + guard + kích thước) trước lần push đầu.
3. **Test có đáp án biết trước** (known-answer): trường hợp nhỏ tính tay / bằng cách khác. Scorer phải được thử trên dữ liệu có đáp án (A88: scorer in "GO 0/0" trên tập rỗng).
4. **Test biên**: rỗng, 1 phần tử, rất lớn, NaN/inf, trùng, thiếu file.
5. **Test giả lập hạ tầng** cho code điều phối: `kaggle_ops/tests/` (FakeKaggle + đồng hồ giả). Thêm test cho mọi quy tắc mới (ví dụ test vòng RTX×5 → L4×5).
6. **Song song phải giống hệt tuần tự**: so kết quả `pmap` với vòng `for` trên tập nhỏ (từng bit).
7. **Canary 2–3 ô trên phần cứng đích** trước đợt đầy đủ; trong 5 phút xác nhận kernel tồn tại và log đang chạy.
8. Không so float bằng `==` giữa máy khác nhau (A68); dùng dung sai có lý do.
9. Đọc cấu trúc dữ liệu từ dữ liệu, không giả định (A90: số fold).
10. Lỗi phải **lộ ra**, không bị nuốt: không `except: pass`; job lỗi phải có `rc ≠ 0` và log; kiểm `rc` trong manifest, không tin trạng thái COMPLETE của Kaggle (A93).

## Cổng 2: tối ưu (trước khi chạy đợt thật)

Đi qua bảng; mỗi dòng trả lời "đã làm" hoặc "không áp dụng vì …".

| Hạng mục | Câu hỏi |
|---|---|
| Thuật toán | Có cách độ phức tạp thấp hơn? Có tính lại thứ đã tính (cache / memo / dataset tái sử dụng)? |
| Vector hoá | Vòng lặp Python trên mảng lớn → numpy/torch? |
| I/O | Đọc file một lần? Tránh hàng nghìn file nhỏ (gom lại)? Chỉ mount dataset cần? |
| Song song | Song song **tiến trình** (`pmap`), không luồng BLAS; `làn × ipar = vCPU`; GPU: dùng đủ mọi GPU của phiên (`multigpu`) |
| Bộ nhớ | RAM đỉnh đã đo? Batch theo VRAM (∝ 1/(h·w))? Cache có trần (30 % VRAM)? |
| Precision | FP32 thật mặc định; BF16/TF32/FP16 chỉ khi qua cổng kiểm (cos ≥ 0.999, kết quả không đổi). T4: không bf16 (bị giả lập, chậm ~7×) |
| Thời gian chạy | Ước lượng bằng `kaggle_ops/costs.py`, cộng dự phòng; job > vài giờ có checkpoint |
| Khởi động | Gom việc nhỏ vào một phiên (khởi động ~3 phút/phiên CPU, 4 phút + mount/phiên GPU) |

## Cổng 3: tái lập

- Ghi `build_commit` + `code_sha` vào mỗi kết quả; một đợt = một commit; không sửa code lõi khi đợt đang chạy.
- Seed cố định và ghi lại.

## Khi phát hiện lỗi

Ghi ngay vào `experience_faults/experiences_<loại>.md` (mẫu trong README của thư mục đó), kèm quy tắc chống tái phạm. Nếu là cách sửa hay → `experience_good/`.
