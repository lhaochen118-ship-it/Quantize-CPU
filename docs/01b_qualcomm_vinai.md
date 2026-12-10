# 01b — Lăng kính "nhóm nghiên cứu": Qualcomm AI Research và Qualcomm AI Research Vietnam (ex-VinAI)

> Cập nhật 2026-12-05. arXiv ID đã được đối chiếu qua arXiv API; venue lấy từ comment arXiv, trang hội nghị và trang
> publication của Qualcomm. `[unverified]` = chưa chắc chắn.

## 1. Qualcomm AI Research — mạch nghiên cứu Quantization

### 1.1 Nền tảng (2019–2024)
| Paper | Venue · arXiv | Ý tưởng | Còn để ngỏ |
|---|---|---|---|
| Data-Free Quantization (CLE + bias correction) | ICCV'19 · 1906.04721 | Cân bằng kênh giữa các lớp; hiệu chỉnh bias giải tích | Giả định ReLU/BN; không xử lý outlier của transformer |
| AdaRound | ICML'20 · 2004.10568 | Học hướng làm tròn bằng loss cục bộ từ Hessian | Mục tiêu cục bộ theo lớp |
| Bayesian Bits | NeurIPS'20 · 2005.07093 | Cổng gấp đôi số bit theo kiểu residual; **hợp nhất mixed precision với pruning** | Chưa mở rộng cho LLM → **liên quan trực tiếp đến hướng A (tầng 0 bit = pruning)** |
| White paper NN quantization | 2106.08295 | Pipeline chuẩn: activation per-tensor, weight per-channel | Trước thời LLM |
| Transformer quantization challenges | EMNLP'21 · 2109.12948 | Outlier trong residual stream của BERT | Scale theo nhóm không khớp phần cứng per-tensor |
| Overcoming Oscillations in QAT | ICML'22 oral · 2203.11086 | Dao động quanh biên làm tròn; dampening + freezing | Chưa nghiên cứu cho LLM 2-bit |
| FP8: power of the exponent | NeurIPS'22 · 2208.09225 | Phân chia exponent/mantissa tối ưu phụ thuộc outlier | Chỉ mô phỏng |
| FP8 vs INT8 | 2303.17951 | FP8 tốn diện tích/công suất phần cứng hơn; INT8 thường đủ | **Mâu thuẫn với việc Hexagon thế hệ mới hỗ trợ FP8** |
| Mixed-precision PTQ thực tiễn; QBitOpt | 2302.05397; 2307.04535 | Cấp phát bit theo ràng buộc phần cứng | Chỉ CNN/BERT |
| Pruning vs Quantization | NeurIPS'23 · 2307.02973 | Quantization thắng trừ khi nén cực mạnh | Chưa xét kết hợp sparse + low-bit |
| Quantizable Transformers | NeurIPS'23 · 2306.12929 | Clipped softmax / gated attention loại bỏ outlier | Cần pretrain lại (Gated Attention của Qwen thắng best paper NeurIPS'25 trên cùng ý tưởng) |
| Softmax bias correction | 2309.01729 | Softmax 8-bit cho SD1.5 / OPT-125M | Model nhỏ; chưa thử 4/16-bit, ngữ cảnh dài |
| GPTVQ | ES-FoMo'24 · 2402.15319 | GPTQ mở rộng sang VQ | Chi phí tra codebook trên NPU |
| LR-QAT | ES-FoMo'24 · 2406.06385 | QAT low-rank; QAT 7B dưới 21GB | Weight-only |
| SHiRA | NeurIPS'24 · 2406.13175 | Adapter thưa 1–2% để chuyển đổi nhanh | Tương tác với base đã lượng tử hoá còn mở |

### 1.2 Giai đoạn 2025–2026
| Paper | Venue · arXiv | Ý tưởng | Giới hạn (từ văn bản) |
|---|---|---|---|
| FPTQuant | ICML'26 · 2506.04985 | Transform bảo toàn hàm, gộp được (pre-RoPE Q/K, V, scale residual); static W4A8KV8 / W4A4KV4 | Chỉ đo trên RTX 3080 Ti, chỉ prefill; không có INT16; residual chưa lượng tử hoá; không có phần cứng di động |
| STaMP | ICLR'26 · 2510.26771 | DWT/DCT **theo trục chuỗi**, giữ 64 token đầu ở 8 bit | Scale per-token **động**; không bàn về decode/tính nhân quả; đo trên A100 |
| HadaNorm | ES-FoMo'25 · 2506.09932 | Mean-centering + Hadamard cho DiT W4A4 | Chỉ PixArt |
| CAT: Concentration–Alignment Transforms | ICML'26 · 2603.04359 | SQNR = tập trung × căn chỉnh weight–activation | Activation động; transform online tốn kém |
| **LLVQ (Leech lattice VQ)** | **NeurIPS'26** · 2603.11021 | Lattice Leech 24 chiều, không lưu codebook; "spherical GPTQ"; vượt QuIP#/QTIP | Weight-only; kernel GPU; **chi phí giải mã trên NPU chưa biết** |
| SQuAT | 2610.31412 | QAT lattice-VQ shape–gain (E8) | Chưa thử on-device |
| Unified Hessian-guided PTQ | 2610.40345 | Mục tiêu nhạy đầu ra dạng Fisher, tối ưu đồng thời range, transform và rounding | Chưa có chi phí phần cứng, chưa mixed precision |
| RelaxQAT | 2611.27056 `[affiliation inferred]` | Giảm dần bit trong QAT để thoát vùng phẳng ở ≤ 2 bit | Chưa có đánh giá on-device |

### 1.3 Công trình về băng thông bộ nhớ / on-device (đặt ra ràng buộc)
DIP (MLSys'25), Cache-conditional MoE (TMLR'25), KeyDiff (NeurIPS'25), QuoKA (ICLR'26), InfiniPot-V (NeurIPS'25), OmniDraft (NeurIPS'25),
KaVa (ICLR'26), Efficient Reasoning on the Edge (2603.16867), Reasoning as Compression (NeurIPS'26), linearization
(Turnout, The Key to Going Linear (NeurIPS'26), Attention Surgery (CVPR'26), MobileWan (NeurIPS'26)), PKM memory sparsity (2611.37471).
Qualcomm có 30 paper tại NeurIPS 2026; chỉ LLVQ là về quantization. Demo TinyEdit trên 8 Elite Gen 5 chạy W8A16.

### 1.4 Công cụ và phần cứng
- **AIMET**: AdaRound, SeqMSE, CLE, AdaScale, OmniQuant, SpinQuant, QAT; **LPBQ** (scale theo khối được ép về lưới per-channel để dùng được kernel per-channel).
  **Blockwise/per-channel chỉ áp dụng cho weight; activation là per-tensor, tĩnh.**
- **Qualcomm AI Hub**: int16, w8a16 (khuyến nghị), w4a8, w4a16. Quantization trên Hub còn ở mức Beta.
- **Snapdragon 8 Elite Gen 5 (Hexagon NPU)**: hỗ trợ **INT2, INT4, INT8, INT16, FP8, FP16, kể cả mixed precision** (theo product brief).
  → **INT2 và FP8 là đích phần cứng mới**; mixed precision INT2/INT4/INT8 chạy native, rất hợp với hướng A (tiered waterfilling).

## 2. Qualcomm AI Research Vietnam (ex-VinAI)
- Qualcomm mua lại MovianAI (mảng GenAI của VinAI) ngày 2025-04-01; TS. Bùi Hải Hưng gia nhập Qualcomm.
- **Không tìm thấy paper quantization nào** của nhóm trong giai đoạn 2023–2026. Đòn bẩy hiệu năng của nhóm là **distillation one-step/few-step** và adaptation nhẹ:
  - Nhóm Anh Tran / Cuong Pham / Khoi Nguyen / Rang Nguyen: SwiftBrush (CVPR'24), SwiftBrush v2 (ECCV'24), SwiftEdit (CVPR'25), NASA (ICCV'25), Shortcut models (NeurIPS'25), PixelRush & InverFill (CVPR'26), FlashControl (NeurIPS'26).
  - Quan Dao / Hao Phung: Wavelet Diffusion (CVPR'23), DiMSUM (NeurIPS'24), Self-Corrected Flow Distillation (AAAI'25), Improved LCM (ICLR'25).
  - Toan Tran: Mixture-of-Control (NeurIPS'26), Selective Sinkhorn Routing cho SMoE, Neural ODE Transformers (ICLR'25).
- **Còn để ngỏ:** các generator one-step chưa từng được lượng tử hoá hay đánh giá dưới ràng buộc NPU. TinyEdit dùng W8A16 nên quantization chỉ được làm lúc triển khai, chưa được nghiên cứu.

## 3. Mạch Qualcomm đang theo đuổi
1. Transform bảo toàn hàm: DFQ → FPTQuant → HadaNorm → CAT → STaMP → Unified Hessian PTQ (từ heuristic sang lý thuyết SQNR/Fisher).
2. VQ/lattice không codebook: GPTVQ → LLVQ → SQuAT (2–3 bit cho decode bị giới hạn băng thông).
3. QAT rẻ và ổn định: Oscillations → LR-QAT → SQuAT → RelaxQAT.
4. Loại outlier tận gốc (Quantizable Transformers).
5. Decode bị giới hạn DRAM: DIP, cache-conditional MoE, KV eviction, linearization.
6. Reasoning trên thiết bị: adapter, budget forcing, KaVa.
7. Định dạng số: FP8 (2022–23), nay thêm INT2/FP8 trên Hexagon.

## 4. Khoảng trống để làm "follow-up vượt trội"
| # | Khoảng trống | Gắn với paper | Đề xuất |
|---|---|---|---|
| Q1 | Transform cho activation **per-tensor tĩnh** | STaMP, CAT dùng activation động; FPTQuant chỉ đo prefill trên GPU | Mục tiêu transform dẫn xuất cho lỗi INT8/INT16 per-tensor tĩnh (thêm số hạng range giữa các token vào phân rã SQNR của CAT); đo trên Hexagon |
| Q2 | Transform chuỗi nhân quả cho decode | STaMP | DWT theo khối nhân quả; nén năng lượng kiểu STaMP cho KV cache |
| Q3 | Bộ cấp phát **đa định dạng** theo chi phí phần cứng (INT2/4/8/16, FP8) | Bayesian Bits, QBitOpt, Unified Hessian | **→ Hướng A**: tiered waterfilling với các tầng native của Hexagon |
| Q4 | INT2 vô hướng vs lattice VQ trên NPU (token/Joule) | LLVQ, SQuAT, RelaxQAT | So sánh năng lượng; đặt hướng A làm đối trọng "native INT" cho LLVQ |
| Q5 | Đường attention + residual hoàn toàn integer | FPTQuant, softmax bias correction | Sửa "no-op head" hậu kỳ bằng fine-tune low-rank |
| Q6 | KV eviction + KV quantization đồng thời | KeyDiff, QuoKA, InfiniPot-V | Điểm eviction đồng thời quyết định scale tĩnh INT4/INT8 cho KV |
| Q7 | **Lượng tử hoá generator one-step** (tài sản của nhóm VN) | SwiftBrush, SwiftEdit, FlashControl | Score distillation có ý thức lượng tử hoá: student one-step W4A8 tĩnh học từ teacher FP (không có timestep nên scale cố định được — rất hợp NPU) |
| Q8 | Nhiễu lượng tử hoá trên chuỗi suy luận dài on-device | Efficient Reasoning on the Edge, KaVa | **→ Hướng B** (quỹ đạo dài) |
| Q9 | Adapter trên base đã lượng tử hoá với scale tĩnh | SHiRA, LR-QAT | Scale tĩnh bất biến với adapter |
| Q10 | **Công suất**, không chỉ tốc độ | FPTQuant (3080 Ti), STaMP (A100) | Đường Pareto năng lượng/token trên Hexagon (AI Hub profiling) |
