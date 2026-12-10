---
title: "Quantization CPU — NeurIPS Breakthrough Research Master Plan"
subtitle: "Bản hợp nhất với Research Master Plan V1.0 — Phân tích repository, khám phá khoa học, phương pháp đề xuất, kế hoạch thực nghiệm CPU và sổ tay thực thi cho AI Agent"
date: "10/12/2026 · nhánh nguồn `cpu-research` @ `0dcda36`"
toc-title: "Mục lục"
lang: vi
---

<div class="callout">

**Đọc trang này trước (2 phút).**

1. **Hướng chủ đạo:** *Selection-Aware Quantization* cho truy hồi vector. Sai số lượng tử hoá chỉ gây hại ở **biên quyết định top-k**. Phần gây hại chính **không phải mức MSE** mà là **sự phụ thuộc giữa sai số và điểm số** (selection coupling). Từ đó suy ra ba điều:
   - (i) một định luật dự đoán recall từ *sai số tại ngưỡng* σ∂, thay cho MSE;
   - (ii) **clip theo recall** thay cho clip tối ưu MSE;
   - (iii) phương pháp **BTQ (Boundary-Targeted Quantization)**: phân bổ bit **theo từng vector**, dựa trên xác suất vector đó được chọn dưới phân phối query, tính giải tích.
2. **Bằng chứng mới tạo trong phiên này** (Level 1: dữ liệu tổng hợp, chạy thật trên CPU, một seed):
   - **Coupling, không phải MSE, quyết định recall.** Thay sai số thật bằng sai số đã hoán vị giữa các item (cùng MSE, cùng phân phối) đưa recall@10 ở 3 bit của `rand` từ 0.32 lên 0.81 (§12.1).
   - **σ∂ dự đoán recall tốt hơn MSE.** Qua 52 cấu hình quantizer, σ∂ cho Spearman 0.99 với recall, còn MSE chỉ 0.67; ở 3–4 bit MSE còn xếp hạng *ngược* (§12.2).
   - **Clip tối ưu MSE là sai cho recall.** Nới clip 2× làm recall@10 ở 3 bit tăng từ 0.32 lên 0.62, dù MSE tăng 2.2× (§12.3).
   - **Phân bổ bit theo item.** Trên dữ liệu chuẩn đơn vị (đã loại confound chuẩn vector), 2 bit trung bình phân bổ theo propensity đạt recall 0.76, so với 0.36 khi lượng tử đều 2 bit và 0.575 khi đều 3 bit (§12.4b).
   - **Dither trừ không giúp** — bị bác bỏ ở Level 1.
3. **Thay đổi trung thực so với repo.**
   - Định lý "trung bình hình học / preconditioner" của hướng B **phần lớn đã bị chiếm**: Matrix 2611.40712; WUSH 2512.00956 và WUSH-KV 2609.38121; công thức fidelity là công thức Alberti cổ điển.
   - Hiện tượng "MSE ≠ recall" **đã được báo cáo** (2609.09854 và các bài liên quan).
   - Ý tưởng cấp bit theo tần suất truy vấn **đã được thử và thất bại** trong IVF-TQ (2605.17415, phụ lục).
   - Phần còn mở: cơ chế (coupling do clip), định luật σ∂ ở dạng định lượng, propensity *giải tích*, và cấp phát Σ_q/Σ_x cho rotation quantizer.
4. **Bản hợp nhất.** Tài liệu này đã được hợp nhất với *Research Master Plan V1.0 — "Quantization Beyond Average Distortion"* (30 trang, người dùng cung cấp). **Phần VII** đối chiếu hai kế hoạch: chỗ hội tụ (cả hai cùng nghi clip là cơ chế), chỗ bất đồng và thí nghiệm phân xử, pilot âm của V1.0 (trọng số biên theo *chiều* không thắng), kiểm toán mã đã kiểm lại, protocol chặt hơn của V1.0 và cổng hợp nhất G0 → G1 ∥ G★1. Phần VII **thay thế** §23, §29, §32, §34 và §42 khi có khác biệt. V1.0 được đính nguyên văn ở phụ lục cuối file.
5. **Không có kết quả nào trong tài liệu này là kết quả trên dữ liệu thật mới**; mọi số liệu thật đều lấy từ repo (E1 T2I, hướng C) và được ghi rõ nguồn. Phần tiếp theo là kế hoạch để Agent chạy trên Kaggle CPU.

</div>

## Quy ước mức bằng chứng (dùng xuyên suốt)

| Nhãn | Ý nghĩa | Điều kiện dùng |
|---|---|---|
| **[VF]** Verified Finding | Đã đo, có dữ liệu thô trong repo hoặc chạy lại được trong phiên này | Có đường dẫn file/script |
| **[PE]** Preliminary Evidence | Đo một lần, một dataset/seed, hoặc chỉ có bảng tổng hợp (dữ liệu thô không trong nhánh) | Phải nêu giới hạn |
| **[TP]** Theoretical Prediction | Suy ra từ mô hình toán; có thể đã kiểm bằng mô phỏng | Nêu giả định |
| **[RH]** Research Hypothesis | Giả thuyết kiểm chứng được, chưa có bằng chứng trực tiếp | Có tiêu chí bác bỏ |
| **[SI]** Speculative Idea | Ý tưởng chưa có cơ sở định lượng | Không dùng làm claim |
| **[RF]** Refuted | Đã bị bác bỏ bằng số | Nêu thí nghiệm bác bỏ |
| **[OQ]** Open Question | Câu hỏi mở | — |

Nguồn trích dẫn: `repo:<đường dẫn>` = file trong nhánh `cpu-research`; `sim:<file>` = mô phỏng chạy trong phiên này (mã trong `research_plan/sims/` của nhánh bàn giao); `arXiv:<id>` = đã xác minh tồn tại qua arXiv API trong phiên này (trừ khi ghi `[chưa xác minh]`).
