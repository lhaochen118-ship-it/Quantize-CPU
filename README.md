# Quantize-CPU: nghiên cứu Quantization chỉ chạy bằng CPU (mục tiêu NeurIPS 2027)

Repo này chỉ giữ các hướng nghiên cứu **chạy được hoàn toàn trên CPU** (cloud container 4 vCPU và phiên CPU của Kaggle).
Các hướng cần GPU đã được tách ra và do một khung chat khác xử lý riêng (xem mục "Đã tách ra").

👉 **Đọc trước:** [`HANDOFF_WORK.md`](HANDOFF_WORK.md) (việc đang chạy, tài khoản, dataset, bước tiếp theo) và
[`HANDOFF_RESEARCH.md`](HANDOFF_RESEARCH.md) (giả thuyết, findings, số liệu).

👉 **Hướng B, nghiên cứu lượng tử hoá biết query (mới nhất, 13/12/2026):** đã chạy xong 4 vòng × 100 hướng, đang tạm dừng. Đọc [`research_plan/HANDOFF_RESEARCH.md`](research_plan/HANDOFF_RESEARCH.md) §11 (kết quả cuối vòng 4, hướng đề xuất), [`research_plan/RESULTS_R4.md`](research_plan/RESULTS_R4.md) và [`research_plan/HANDOFF_OPERATIONS.md`](research_plan/HANDOFF_OPERATIONS.md) §17–§19 (vận hành Kaggle).

## Các hướng giữ lại (CPU)

| Hướng | Nội dung | Trạng thái | Code / kết quả |
|---|---|---|---|
| **B (chính)** | Phép biến đổi + cấp phát bit theo cả phân phối query (Σ_q) và dữ liệu (Σ_x) cho vector quantizer dựa trên phép xoay (RaBitQ / TurboQuant / SAQ) trong ANN | E1 Text-to-Image 1M **positive** (+5 đến +9 điểm recall@10 ở 2–4 bit); E2 DBpedia và MSMARCO đang chạy | [`experiments/vector_search/`](experiments/vector_search/) |
| **C (phụ)** | Từ Tiered Waterfilling (giả thuyết gốc bị bác bỏ) sang c_Q: hao hụt của lưới lượng tử fixed-rate trong GPTQ, model ≤ 1.7B chạy trên CPU | E1/E3 negative cho giả thuyết gốc; E4 c_Q và E2 PPL đang chạy; chờ quyết định giữ hay đóng | [`experiments/direction_c/`](experiments/direction_c/), lý thuyết nền [`docs/03_deep_dives/A_tiered_waterfilling.md`](docs/03_deep_dives/A_tiered_waterfilling.md) |
| A (đã dừng) | GPTQ = Babai mở rộng sang PTQ nhiều layer | Dừng vì không còn novelty; không chạy thí nghiệm | Chỉ ghi chép trong `HANDOFF_RESEARCH.md` |

## Đã tách ra (cần GPU, khung chat khác xử lý)

Các tài liệu dưới đây đã được bỏ khỏi repo này. Bản gốc vẫn còn trên nhánh `research/query-aware-vector-quant` (tài liệu nghiên cứu) và `query-aware` (công cụ GPU):

| Tài liệu đã bỏ | Nội dung | Lý do |
|---|---|---|
| `docs/RESEARCH_PLAN.md`, `.pdf` | FORQ: calibration on-policy cho reasoning LLM | Cần GPU (H100) |
| `docs/03_deep_dives/B_trajectory_anatomy.md` | Giải phẫu quỹ đạo reasoning model lượng tử hoá | Khoảng 2,000–3,000 GPU-giờ |
| `docs/03_deep_dives/C_npu_one_step.md` | Lượng tử hoá generator one-step (diffusion) | 400–800+ GPU-giờ |
| `docs/02_topic_selection.md`, `docs/07_idea_bank.md` | 10 đề tài và 24 ý tưởng vòng 2, mọi ước lượng chi phí tính theo GPU-giờ | Danh mục ý tưởng GPU |
| `handoff/` (V9.0), `integration/`, `sources/` | Chương trình cũ 12 bước: pilot LLM SEA-PTQ / PGRE / CNRG (Bước 5 "BLOCKED cho LLM/GPU") và bảng ghép nguồn | Pilot GPU |
| `state/budget.md` | Ngân sách GPU-giờ | Không dùng GPU |
| `kaggle_ops/gpu_dispatch.py`, `gpu_guard.py`, `gpu_probe/`, `multigpu/`, test GPU; `quy_tac_toi_uu/03_QUY_TAC_GPU.md`; `experiences_GPU.md`, `findings_GPU.md` | Công cụ, quy tắc và bài học GPU (bản gốc trên nhánh `query-aware`) | Chỉ dùng cho GPU |

## Công cụ và quy tắc vận hành (CPU)

Agent đọc [`CLAUDE.md`](CLAUDE.md) trước. Công cụ điều phối Kaggle chỉ còn phần CPU; phần GPU nằm ở nhánh `query-aware`.

| Đường dẫn | Nội dung |
|---|---|
| `CLAUDE.md` | Thứ tự đọc và quy tắc bắt buộc cho agent |
| `quy_tac_toi_uu/` | Quy tắc tối ưu bắt buộc: token, code, giờ chạy, tài nguyên Kaggle, dataset |
| `experience_faults/`, `experience_good/` | Lỗi đã mắc và cách làm đã kiểm chứng, chia theo chủ đề |
| `positive_findings/`, `negative_findings/` | Phát hiện đo được: cái gì hiệu quả, cái gì là ngõ cụt |
| `DATASETS.md` | Dataset public trên Kaggle (`nhatlong1103`, `yuan1103`) để import, không tính lại |
| `kaggle_ops/` | Kế hoạch phiên CPU, orchestrator, runner CPU, `pmap`, publish dataset, test giả lập |

## Cấu trúc repo

```
CLAUDE.md, DATASETS.md                 ← hướng dẫn agent, danh mục dataset
kaggle_ops/, quy_tac_toi_uu/           ← công cụ điều phối CPU, quy tắc bắt buộc
experience_*/, *_findings/             ← bài học và phát hiện đã đo
HANDOFF_WORK.md, HANDOFF_RESEARCH.md   ← trạng thái hiện tại (đọc trước)
experiments/
  vector_search/   ← hướng B: qvs/ (core, methods), run_e1*.py, kaggle/ (kernel CPU), results/, tests/
  direction_c/     ← hướng C: cq.py, test_cq.py, launch.py, jobs_w*.json, report*.md
docs/              ← khảo sát (01, 01b), protocol (04), paper (05), sổ tay agent (06), deep dive Tiered Waterfilling
state/             ← STATUS, decision_log, gaps, watch_queries, hypotheses/, experiments/, papers/
templates/         ← mẫu thẻ giả thuyết, thí nghiệm, paper note, checklist
hmm_experience/    ← bài học vận hành Kaggle nhiều tài khoản từ dự án HMM-Develop (tham khảo)
```

Lưu ý: `docs/00_overview.md` và `docs/01_survey.md` vẫn nhắc tới các file đã tách ra ở trên; xem chúng trên nhánh `research/query-aware-vector-quant` nếu cần.
