# STATUS — cập nhật 2026-12-10

- **Phạm vi:** chỉ các hướng chạy bằng CPU (D-004). Hướng GPU do khung chat khác xử lý.
- **Hướng:** B (chính, query-aware vector quantization), C (phụ, c_Q của lưới lượng tử fixed-rate trong GPTQ). A đã dừng.
- **Chi tiết và việc tiếp theo:** `HANDOFF_WORK.md` §8 và `HANDOFF_RESEARCH.md`.

## Việc ngay
1. B: thu kết quả E2 DBpedia (kiểm H3), ghép MSMARCO và chạy E2 MSMARCO (kiểm H2 lần 2).
2. C: thu E2/E4; giải thích GPTQ b4 tệ hơn RTN b4 trên Qwen3-0.6B.
3. Quyết định giữ hay đóng C sau khi có PPL của MSE-clip/LUT (chờ Long).
