# 00 — Tổng quan chương trình nghiên cứu Quantization hướng tới NeurIPS

> Tài liệu điều phối cấp cao nhất. Một AI Research Agent nên đọc file này đầu tiên, sau đó đọc
> `06_agent_operating_manual.md` để biết cách vận hành vòng lặp nghiên cứu.

---

## 1. Tuyên bố sứ mệnh

Không tối ưu một con số benchmark. Mục tiêu là tìm **một câu hỏi đúng** trong Quantization:
một câu hỏi mà (i) cộng đồng đang trả lời sai hoặc chưa trả lời, (ii) có thể trả lời bằng lý thuyết
và thí nghiệm kiểm chứng được, (iii) câu trả lời thay đổi cách người ta lượng tử hoá mô hình
trong thực tế.

Một công trình đạt chuẩn NeurIPS trong lĩnh vực này cần đủ **ba trụ**:

| Trụ | Câu hỏi reviewer sẽ hỏi | Bằng chứng cần có |
|---|---|---|
| **Insight** | "Paper này dạy tôi điều gì mà tôi chưa biết?" | Một hiện tượng được đo, giải thích bằng cơ chế, có dự đoán định lượng kiểm chứng được |
| **Method** | "Phương pháp có xuất phát từ insight, hay chỉ là kết hợp mẹo?" | Phương pháp suy ra từ insight; ablation chứng minh từng thành phần cần thiết |
| **Evidence** | "Kết quả có đúng ngoài 2 model Llama và WikiText không?" | Nhiều họ model/quy mô/tác vụ/định dạng số/phần cứng; đo latency, bộ nhớ, năng lượng thật |

## 2. Bản đồ tài liệu

| File | Nội dung | Khi nào dùng |
|---|---|---|
| `00_overview.md` | Sứ mệnh, kiến trúc quy trình, lộ trình, cổng quyết định | Đọc đầu tiên |
| `01_survey.md` | Khảo sát 5 lăng kính: paper, nhóm nghiên cứu (Qualcomm / ex-VinAI), repo mã nguồn mở, thực tiễn triển khai, liên ngành. Bản đồ lĩnh vực cuối năm 2026, các khoảng trống | Giai đoạn 1, quay lại mỗi khi cần cập nhật |
| `02_topic_selection.md` | 10 đề tài ứng viên, phân tích nguyên nhân gốc, chấm điểm đa tiêu chí, xếp hạng, chọn hướng chính + dự phòng | Giai đoạn 2 |
| `03_deep_dives/*.md` | Chương trình nghiên cứu chuyên sâu cho từng hướng được chọn: toán, giả thuyết, phương pháp, thí nghiệm kill/go | Giai đoạn 3 |
| `04_experimental_protocol.md` | Chuẩn thực nghiệm A*: model, dữ liệu, baseline, tái lập, đo hiệu năng, thống kê | Giai đoạn 3–4 |
| `05_paper_and_release.md` | Viết paper chuẩn NeurIPS, repo mã nguồn mở, tích hợp hệ thống, tự phản biện | Giai đoạn 5 |
| `06_agent_operating_manual.md` | Vòng lặp nghiên cứu, nhật ký, cổng quyết định, xử lý thất bại, kỷ luật tài nguyên | Suốt dự án |
| `templates/*.md` | Thẻ giả thuyết, thẻ thí nghiệm, nhật ký quyết định, checklist reviewer | Suốt dự án |

## 3. Kiến trúc quy trình: không tuyến tính, có cổng quyết định

```
                 ┌──────────────────────────────────────────────────────────────┐
                 │                 SỔ TRI THỨC (knowledge base)                 │
                 │  paper notes · gap list · hypothesis cards · results · logs  │
                 └──────────────────────────────────────────────────────────────┘
                        ▲            ▲              ▲             ▲
                        │            │              │             │
  ┌──────────┐   G1   ┌─┴────────┐ G2 ┌───────────┐ G3 ┌────────────┐ G4 ┌──────────┐
  │ P1 Khảo  │──────▶│ P2 Chọn  │───▶│ P3 Đào sâu │───▶│ P4 Thực    │───▶│ P5 Paper │
  │ sát      │        │ đề tài   │    │ & phát triển│    │ nghiệm A*  │    │ + Repo   │
  └──────────┘        └──────────┘    └────────────┘    └────────────┘    └──────────┘
       ▲                   ▲                │  ▲              │                │
       │                   │   bác bỏ       │  │ finding bất  │  reviewer      │
       │                   └────────────────┘  │ ngờ          │  giả lập chỉ   │
       └───────── khoảng trống mới / bị scoop ─┴──────────────┘  ra lỗ hổng ───┘
```

**Năm vòng lặp lồng nhau** (chi tiết ở `06_agent_operating_manual.md`):

1. **Vòng giả thuyết (ngày):** giả thuyết → thí nghiệm rẻ nhất có thể bác bỏ nó → cập nhật.
2. **Vòng phương pháp (tuần):** insight → phương pháp → ablation → sửa phương pháp.
3. **Vòng hướng đi (2–4 tuần):** cổng Go / Pivot / Kill dựa trên tiêu chí định lượng định trước.
4. **Vòng tài liệu (liên tục):** theo dõi arXiv hằng tuần; nếu bị "scoop" → kích hoạt quy trình phân biệt hoá (§6).
5. **Vòng phản biện (2 tuần/lần từ P3):** reviewer giả lập đọc bản nháp claim + bằng chứng, chỉ ra điểm yếu.

## 4. Lộ trình thời gian (đề xuất)

Ngày bắt đầu: **2026-12-05**. Mục tiêu chính: **NeurIPS 2027** (hạn nộp dự kiến giữa tháng 5/2027 —
phải xác nhận lại trên trang NeurIPS khi Call for Papers công bố). Mục tiêu dự phòng: ICLR 2028
(khoảng cuối tháng 9/2027), hoặc MLSys 2028 nếu đóng góp nghiêng về hệ thống.

| Tuần | Giai đoạn | Mốc đầu ra | Cổng |
|---|---|---|---|
| W1–W3 (05/12 → 25/12) | P1 Khảo sát | `01_survey.md` cập nhật, ≥60 paper notes, gap list có bằng chứng, 3 baseline chính chạy được | **G1** |
| W3–W5 (→ 08/01) | P2 Chọn đề tài | Bảng chấm điểm, 2 hướng chính + 1 dự phòng, kết quả "pilot 72 giờ" cho mỗi hướng | **G2** |
| W5–W13 (→ 05/03) | P3 Đào sâu | Hiện tượng được xác nhận trên ≥3 họ model; phương pháp v1; lý thuyết phác thảo | **G3** |
| W11–W19 (→ 30/04) | P4 Thực nghiệm A* | Bảng kết quả chính, ablation, scaling, phần cứng, failure cases | **G4** |
| W16–W23 (→ hạn nộp) | P5 Paper + Repo | Bản nộp, appendix, repo công khai (có thể ẩn danh), checklist NeurIPS | Nộp |
| Sau nộp | Rebuttal + mở rộng | Thí nghiệm bổ sung dự đoán trước cho rebuttal, bản camera-ready, tích hợp upstream | — |

P3 và P4 chồng lấn có chủ đích: hạ tầng đánh giá (P4) được dựng song song từ W5 để mọi thí nghiệm
P3 đã đúng chuẩn.

## 5. Cổng quyết định (Decision Gates)

Mỗi cổng có tiêu chí **định lượng, viết trước khi có kết quả** (pre-registration) để tránh tự lừa mình.

**G1 — Kết thúc khảo sát.** Đi tiếp khi:
- ≥ 60 paper đã đọc có ghi chú theo template; ≥ 15 paper 2025–2026 đọc kỹ (phương pháp + thí nghiệm);
- danh sách ≥ 10 khoảng trống, mỗi khoảng trống có ≥ 2 nguồn bằng chứng (paper, issue GitHub, số liệu tự đo);
- tái hiện được ≥ 3 baseline (ví dụ GPTQ, AWQ, QuaRot/SpinQuant) với sai lệch ≤ 0.1 PPL hoặc ≤ 0.5 điểm accuracy so với số báo cáo.

**G2 — Chọn đề tài.** Một hướng được chọn khi:
- tổng điểm ≥ 3.6/5 theo rubric ở `02_topic_selection.md`, không tiêu chí nào < 2;
- tìm kiếm trùng lặp (≥ 3 truy vấn arXiv/Semantic Scholar/OpenReview, Google Scholar "cited by" của 5 paper gần nhất) không thấy công trình trùng > 50% đóng góp;
- **pilot 72 giờ** cho thấy tín hiệu: hiện tượng tồn tại, hoặc phương pháp thô cải thiện ≥ 30% khoảng cách đến FP16 trên 1 cấu hình.

**G3 — Kết thúc đào sâu.** Đi tiếp khi:
- hiện tượng/insight lặp lại trên ≥ 3 họ model (ví dụ Llama, Qwen, Gemma/Mistral) và ≥ 2 quy mô;
- phương pháp v1 thắng baseline mạnh nhất trên cấu hình chính với khoảng tin cậy 95% không chứa 0;
- chi phí suy luận của phương pháp ≤ baseline (hoặc lợi ích chất lượng đủ lớn để bù, đo bằng latency thật).

**G4 — Sẵn sàng viết.** Đi tiếp khi:
- toàn bộ bảng trong "paper skeleton" đã có số; mọi claim trong abstract có thí nghiệm hỗ trợ;
- reviewer giả lập không còn điểm yếu mức "reject" chưa được trả lời.

Nếu một cổng không đạt: xem §7 "Phương án khi kết quả không đạt kỳ vọng".

## 6. Quy trình khi bị "scoop" (có paper trùng ý tưởng xuất hiện)

1. Đọc paper đó trong 24 giờ, viết bảng so sánh claim-by-claim.
2. Phân loại: (a) trùng hoàn toàn, (b) trùng phương pháp nhưng khác insight/phạm vi, (c) trùng bề mặt.
3. (c): tiếp tục, thêm paper vào related work + baseline. (b): chuyển trọng tâm sang phần khác biệt
   (thường là lý thuyết, phạm vi định dạng số/phần cứng, hoặc tác vụ dài) và chạy họ làm baseline.
   (a): kích hoạt hướng dự phòng đã chọn ở G2; giữ lại hạ tầng và các finding phụ.
4. Ghi vào `decision_log.md`.

## 7. Phương án khi kết quả không đạt kỳ vọng

| Tình huống | Chẩn đoán trước | Hành động |
|---|---|---|
| Hiện tượng không tái hiện | Có phải do cấu hình (bit, group size, model) quá dễ? | Đẩy về chế độ khó hơn (W3, W4A4, ngữ cảnh dài, reasoning); nếu vẫn không có → Kill, ghi "negative result" |
| Phương pháp không thắng baseline | Bug? Baseline được tune kỹ hơn? Mục tiêu tối ưu sai? | Kiểm tra bằng oracle (ví dụ dùng nhãn FP16 thật); nếu oracle cũng không thắng → giả thuyết sai → quay lại P3 |
| Thắng nhưng biên rất nhỏ | Đo nhiễu (seed, calibration set) | Tăng số seed; nếu vẫn nhỏ → định vị lại đóng góp thành phân tích/insight hoặc kết hợp với lợi ích hiệu năng |
| Thắng về accuracy nhưng chậm | Overhead online (rotation, codebook, mixed precision) | Thiết kế lại để overhead gộp được vào trọng số (fusion), hoặc viết kernel; nếu không → định vị cho bối cảnh bộ nhớ là nút thắt |
| Bị scoop | §6 | §6 |
| Hết tài nguyên | Ưu tiên lại theo giá trị thông tin/chi phí | Thu hẹp phạm vi model lớn, giữ đa dạng họ model ở quy mô nhỏ–trung |

## 8. Nguyên tắc nghiên cứu (không thương lượng)

1. **Câu hỏi trước, thí nghiệm sau.** Mỗi thí nghiệm có thẻ (template) ghi câu hỏi, giả thuyết, kết quả dự đoán, và kết quả nào sẽ làm đổi quyết định. Không có thẻ → không chạy.
2. **Thí nghiệm rẻ nhất có thể bác bỏ.** Bắt đầu với model 0.5–1.5B, 128 mẫu, 1 GPU. Chỉ mở rộng khi tín hiệu rõ.
3. **Baseline mạnh, tune công bằng.** Mỗi baseline được tune với cùng ngân sách như phương pháp của mình. Dùng code chính thức khi có.
4. **Đo cái người dùng thật quan tâm.** Accuracy trên tác vụ (không chỉ perplexity), latency end-to-end, bộ nhớ đỉnh, năng lượng, và với reasoning: *chi phí trên mỗi câu trả lời đúng*.
5. **Trung thực về giới hạn.** Failure cases là một phần đóng góp, không phải thứ để giấu.
6. **Tái lập được.** Mọi số liệu trong paper truy được về commit + config + seed + log.
7. **Không chạy theo trend.** Một hướng "nóng" chỉ được chọn nếu nó qua rubric; độ nóng làm *tăng* rủi ro bị scoop.
