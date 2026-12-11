# 08. Không để slot trống: hết một phiên thì đẩy job mới vào NGAY

Người dùng chốt (11/12/2026): "Hết 1 phiên thì đẩy job mới vào ngay. Ko được chờ xong hết mới đẩy, lãng phí thời gian."

Nhắc lại các yêu cầu trước đó: "Mỗi khi 1 phiên chạy xong thì đẩy ngay phiên mới vào"; "CPU là miễn phí".

## Quy tắc
1. **Hàng đợi không bao giờ cạn.**
   - Số phiên `planned` trong state luôn ≥ tổng số slot của các tài khoản được phép (18 acc × 5).
   - Khi `planned` sắp cạn, chèn ngay đợt kế: smoke của vòng sau, job full đã review, seed bổ sung, dataset bổ sung.
2. **Chồng lấn các vòng, không làm tuần tự.**
   - Khi vòng N còn khoảng 30% phiên, code của vòng N+1 phải đã review xong và smoke Kaggle phải đang chạy.
   - Hướng nào đã review và smoke sạch thì chèn job full của hướng đó ngay, không chờ cả họ.
   - Cũng không chờ cả vòng.
3. **Không chờ "xong hết" mới đẩy.** Orchestrator tự lấp slot khi một phiên xong. Việc của người điều phối là đảm bảo luôn có job sẵn để lấp.
4. **Orchestrator phải luôn sống.**
   - Sau mọi restart container/worker, hoặc khi thấy log im lặng > 15 phút: `pgrep`, khởi động lại, kiểm có dòng `push`.
   - Monitor phải được re-arm liên tục (mỗi 30 phút).
5. **Job dự phòng để lấp slot.** Khi không còn job mới đã review, dùng việc có giá trị chắc chắn:
   - thêm seed (seed 1, 2) cho các hướng KEEP;
   - chạy các hướng KEEP trên dataset mới (deep, hpq);
   - chạy lại các hướng bị nghi lỗi sau khi đã sửa.
6. **Chỉ chạy song song những gì đã đủ điều kiện.**
   - Lấp slot không phải lý do để chạy code chưa smoke.
   - Smoke Kaggle (50k) được chạy song song với review. Job full chỉ chạy sau review + smoke.

## Lỗi gốc
- 108 phiên chờ slot trong khi nhiều slot trống (plan kém).
- Vòng 2 xong hết, vòng 3 chưa sẵn, nên slot bỏ trống.
- Orchestrator chết 2 lần sau restart.

Xem thêm: `experience_faults/experiences_TONG_HOP.md`, mục C1 và C3.
