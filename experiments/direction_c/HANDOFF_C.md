# Hướng C — trạng thái chuyển giao (2026-12-10 10:25 UTC)

## Quyết định của Long
- Chạy A, B, C song song trên các tài khoản Kaggle của teammates (Long đồng ý). Không lưu token ở bất kỳ đâu.
- 08:46 UTC: cổng dừng của Tiered Waterfilling kích hoạt (R_crit < 1 bit). Long chọn **chuyển C sang nghiên cứu c_Q** (hao hụt vận hành của lưới lượng tử fixed-rate ở 2 bit).

## Code & dữ liệu
- Code: /mnt/project-files/direction-c/ : cq.py (GPTQ fp64 khớp IST-DASLab tới 1e-10; phổ SIC/KLT, R_crit; Tiered GPTQ; E4 c_Q), test_cq.py (17 test), launch.py (build/push/status/pull kernel; token qua env KG_<account>), analyze.py, jobs_w1..w4.json, report.md (bảng tự sinh).
- Dataset public: https://www.kaggle.com/datasets/nhatlong1103/cq-ptq-tokens (token WikiText-2 test, C4 calib 128x2048 seed 0, C4 val 256x2048; tokenizer Qwen3 và Llama-3; cq.py).
- Model: Qwen/Qwen3-0.6B, Qwen/Qwen3-1.7B, unsloth/Llama-3.2-1B (mirror không gated). Kernel tải model từ HF (internet bật).
- Kaggle: 4 tài khoản huyenco, loinguyentran, Mucnokieu (slug mucnokieu), Mxuanquy (slug mxuanquy). Tối đa 5 phiên CPU/tài khoản. Kernel slug = cq-<tên job>.

## Kết quả
- FP PPL WikiText-2 ctx2048 khớp công bố: Qwen3-0.6B 20.953, Qwen3-1.7B 16.670, Llama-3.2-1B 9.750.
- E1 (3 model): R_crit (5% cột 0 bit) trung vị 0.38–0.48 bit; SIC 1/2log2 AM/GM 0.08–0.19 bit; Haar rotation giảm méo dạng GPTQ ở 98–100% layer mọi mức bit (không có đảo chiều).
- E3 (Qwen3-0.6B, per-layer): Tiered {0,2,3,4} ở 2.5 bit thắng time-sharing ~0.06 bit trung vị; {0,2,4,8} không thắng; tầng 0 vô ích.
- E4 (Qwen3-0.6B, 28 layer): hao hụt so với Gaussian RD ở 2 bit: GPTQ min-max 1.10 bit, MSE-clip 0.62, LUT Lloyd 0.55, tham chiếu Lloyd Gaussian 0.46. Tràn biên do feedback chỉ ~0.1%, scale theo feedback không giúp. => vách 2 bit chủ yếu do chọn scale min-max + sàn scalar fixed-rate.
- E2 PPL Qwen3-0.6B g128: RTN b4 25.69, b3 103.1; GPTQ b4 26.00, b3 53.76, b2 50763; GPTQ+Haar b4 22.27, b3 35.02, b2 31577; Tiered{0,2,4,8}@2.13 96393.
- Bất thường CHƯA kiểm chứng: GPTQ b4 (26.00) tệ hơn RTN b4 (25.69) trên Qwen3-0.6B dù méo dạng từng layer thấp hơn 3.4x. Đang chạy đối chứng: Llama-3.2-1B GPTQ b4/b3 và Qwen3-0.6B GPTQ b4 có đo thêm PPL C4 (kiểm tra lệch miền C4->WikiText).

## Việc đang chạy (ETA ~11:00–13:00 UTC)
- E2 Qwen3-0.6B: tiered0248-R2.5, tiered0234-R2.14, tiered0234-R2.5; gptq_mse b2,b3; gptq_lut b2,b3; e2c4 gptq b4 (PPL WikiText + C4).
- E2 Llama-3.2-1B: gptq b4, b3, gptq_mse b2, gptq_lut b2.
- E4: Qwen3-1.7B (4 phần), Llama-3.2-1B (4 phần).
- Hàng đợi chưa đẩy (jobs_w4.json, account null): l1b gptq_mse b3, gptq b2, rtn b4; q06 gptq_mse/gptq_lut b2 Haar; e2c4 q06 rtn b4 và fp.

## Bước tiếp
1. Thu kết quả, xác nhận/giải thích GPTQ b4 > RTN (Llama đối chứng, PPL C4).
2. Xem PPL tuần tự với MSE-clip/LUT ở 2–3 bit đóng được bao nhiêu phần vách.
3. Novelty: 2609.37416 (scale sensitivity GPTQ 2–3 bit) đã chiếm phần chọn scale; góc c_Q nhiều khả năng chỉ đủ cho phân tích/negative result. Cần quyết định đóng hay giữ C sau khi có PPL.
