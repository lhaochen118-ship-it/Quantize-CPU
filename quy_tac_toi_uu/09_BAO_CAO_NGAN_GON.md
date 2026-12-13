# 09. Báo cáo cho người dùng: ngắn gọn, chỉ điều cần biết

Người dùng chốt (13/12/2026): "lần sau in log ra ngắn gọn, dễ hiểu thôi. Tôi chỉ cần biết khi bạn gặp vấn đề về kẹt hàng đợi, môi trường, cần cấp quyền, cần accept rule kì thi,... Hoặc là kết quả mỗi hướng đạt bao nhiêu % tốt, bao nhiêu % xấu, có pass hay ko? khi đã chạy xong?"

## Chỉ nhắn người dùng khi
1. **Bị chặn và cần người dùng xử lý:**
   - kẹt hàng đợi;
   - lỗi môi trường;
   - cần cấp quyền hoặc token;
   - cần chấp nhận luật cuộc thi;
   - cần thêm tài khoản.
2. **Một hướng đã chạy xong:**
   - bao nhiêu % ô (dataset × bit × seed) tốt hơn baseline, bao nhiêu % xấu hơn, bao nhiêu % hoà (theo CI ghép cặp);
   - gate PASS hay FAIL.

## Hình thức
- Vài dòng, ngôn ngữ thường.
- Không kể tiến độ từng bước, không dán log.
- Chi tiết để trong file của repo (`research_plan/STATUS_R5.md`, `RESULTS_*.md`). Trong chat chỉ ghi đường dẫn.
