# 01 — Khảo sát lĩnh vực Quantization (cập nhật 2026-12-05)

> **Trạng thái:** khảo sát vòng 1, tổng hợp từ 5 nhánh tìm kiếm song song (paper, low-precision training,
> KV/reasoning/MoE/diffusion, hệ thống & lý thuyết, Qualcomm/ex-VinAI) và kiểm tra trùng lặp có chủ đích.
> **Quy ước độ tin cậy:** mục không đánh dấu = đã xác minh arXiv ID/venue; `[snip]` = chỉ từ đoạn trích công cụ tìm kiếm;
> `[unverified]` = chưa xác minh; `(1-tác giả)` = preprint một tác giả, bằng chứng yếu.
> Agent **phải xác minh lại** mọi mục `[snip]`/`[unverified]` trước khi trích dẫn trong paper.
> Số liệu là số tác giả tự báo cáo, theo giao thức riêng của từng paper.

---

## 0. Phương pháp khảo sát (để agent lặp lại hằng tuần)

| Lăng kính | Nguồn | Truy vấn/thao tác |
|---|---|---|
| Paper | arXiv (cs.LG, cs.CL, cs.AR), OpenReview (ICLR/ICML/NeurIPS), papers.cool, Semantic Scholar | Từ khoá theo chủ đề (§2–§7); "cited by" của 10 paper nền tảng |
| Nhóm nghiên cứu | Qualcomm AI Research, Qualcomm AI Residency VN (ex-VinAI), IST Austria (Alistarh), MIT Han Lab, Cornell (De Sa), MIT LIDS (Polyanskiy), Meta, NVIDIA, AMD, Google | Trang publication, GitHub tổ chức (`quic`, `IST-DASLab`, `mit-han-lab`, `Cornell-RelaxML`) |
| Repo mã nguồn mở | vLLM, SGLang, TensorRT-LLM, llm-compressor, GPTQModel, torchao, ModelOpt, AutoRound, llama.cpp, MLX, ExecuTorch, AIMET | Release notes, issues gắn nhãn quantization, benchmark, kernel |
| Thực tiễn | Model card của model phát hành sẵn low-bit, blog kỹ thuật (LMSYS, vLLM, NVIDIA, AMD), diễn đàn | Nhu cầu chưa được đáp ứng, lỗi triển khai |
| Liên ngành | Lý thuyết thông tin (rate–distortion, lattice), xử lý tín hiệu (dither, sigma-delta), điều khiển/hệ động lực, imitation learning, interpretability | Tìm "lý thuyết đã có nhưng thực hành chưa dùng" |

---

## 1. Bản đồ lĩnh vực cuối 2026 — 10 nhận định chiến lược

Đây là phần quan trọng nhất của khảo sát: nó cho biết **đâu là vùng bão hoà, đâu còn đất**.

1. **Weight-only 4-bit, xét theo mục tiêu từng lớp, gần như đã chạm giới hạn lý thuyết thông tin.**
   WaterSIC (2603.04956) chỉ cách giới hạn rate–distortion khoảng 0.255 bit. GPTQ kết hợp random rotation cách WaterSIC ≤ 0.1 bit
   (2605.13768); trung vị chỉ 0.04 bit trên 96 Hessian thật (2611.01669). LLL lattice reduction thêm ≤ 0.003 bit.
   → **Không nên** làm "thuật toán làm tròn tốt hơn" cho W4 theo mục tiêu từng lớp. Phần thất thoát còn lại nằm ở:
   (i) **sai lệch mục tiêu** (từng lớp ≠ toàn mô hình ≠ toàn quỹ đạo sinh), (ii) **chế độ rate thấp ≤ 3 bit**,
   (iii) **activation/KV/state**, (iv) **ràng buộc định dạng phần cứng**.
2. **FP4 (MXFP4/NVFP4) không tự động tốt hơn INT4.** NVFP4 ≈ INT4 + Hadamard; NVINT4 + Hadamard vượt NVFP4 (2510.25602).
   Có 4 nhóm độc lập đồng thuận rằng rotation toàn cục có hại hoặc trung tính với NVFP4, còn rotation theo khối giúp MXFP4
   (MR-GPTQ 2509.23202, BRQ 2511.04214, DuQuant++ 2604.17789, AMD 2611.32873). Mảng này đã đông người.
3. **Model ngày càng được phát hành sẵn ở định dạng low-bit**: gpt-oss (MXFP4), Kimi K2 Thinking (INT4 QAT), Gemma 3 QAT,
   Nemotron 3 (NVFP4 pretraining), DeepSeek-V4 (FP4 expert + FP8 `[snip]`). Câu hỏi mới vì thế là **chuyển đổi định dạng**,
   **lượng tử hoá sâu hơn từ checkpoint đã low-bit**, và **fine-tune/RL trên checkpoint low-bit**. PTQ áp lên BF16 không còn là kịch bản duy nhất.
4. **Reasoning và test-time compute đổi thước đo.** Chi phí thật bằng số token × chi phí mỗi token. Bằng chứng về "lạm phát chuỗi suy luận"
   (token inflation) **mâu thuẫn nhau** (2606.25519 và 2606.00206 có; 2504.04823 không có ở mức nhẹ; 2612.01177 không đáng kể ở 3 bit).
   Chưa ai đo đồng thời accuracy, số token, thời gian thực và năng lượng dưới cùng một SLO.
5. **On-policy calibration/distillation cho model lượng tử hoá đã đông người từ tháng 9 đến 11/2026:**
   ONPTQ (2609.36828), OPD (2609.26708), OnQ (2610.29378), OnlineQAT (2610.09346), cùng closed-loop calibration cho VLA (2611.30178).
   Một phát hiện đáng chú ý của ONPTQ: hiệu chuẩn trên quỹ đạo của model dense chỉ **trì hoãn điểm rẽ nhánh đầu tiên** (khoảng 3.5 token),
   gần như **không làm giảm độ phân kỳ sau điểm rẽ**. Đây là câu đố chưa có lời giải.
6. **KV cache đã bão hoà về số lượng paper**, nhưng **sụp đổ trên chuỗi suy luận dài vẫn chưa được giải thích**:
   TurboQuant-MSE K3V2 đạt 0 điểm trên AIME trong khi vẫn tốt trên LongBench và NIAH (2606.24033). Đóng góp QJL của TurboQuant
   bị nhiều bản tái hiện bác bỏ. Các proxy offline không dự đoán được chất lượng end-to-end (2610.05685, 2608.09412).
7. **Hybrid linear-attention (Gated DeltaNet, Mamba-2)**: recurrent state rất nhạy cảm (4-bit state mất khoảng 1 nat). Mảng này đã có
   DAMP (2608.27513), dither (2609.39185), nghiên cứu bf16 state (2611.12127) và 2609.30950. Đang đông lên nhanh.
8. **Chế độ ≤ 3 bit là một "pha" khác.** ParetoQ cho thấy biểu diễn được học lại ở ≤ 2 bit; "computation collapse" (2604.19884)
   mô tả mạch tính toán gãy. Định lý tuyến tính HIGGS chỉ đúng ở 3–8 bit. Phương pháp mạnh nhất ở 2 bit (QTIP, AQLM, PV-Tuning,
   CurveTQ) đều dùng VQ hoặc trellis, **không chạy trên tensor core INT/FP chuẩn**, hoặc cần fine-tune.
   Lý thuyết rate thấp được chính các tác giả WaterSIC nêu là **vấn đề mở**.
9. **Khoảng cách giữa paper và triển khai thật vẫn lớn**: VQ/trellis thiếu batched GEMM; rotation online tốn chi phí; tốc độ của W4A16
   rơi xuống < 1× khi batch > ~128; GPTQ 4-bit thậm chí tiêu tốn **nhiều năng lượng mỗi token hơn** FP16 ở 32B `[snip]`;
   độ chính xác MXFP4 của AMD được đo bằng emulation.
10. **Đánh giá vẫn bị perplexity chi phối**: flip rate tới 13.6% trong khi accuracy chỉ đổi 0–2% (2407.09141); ngữ cảnh dài mất tới 59% ở 4 bit
    (2505.20276); chỉ khoảng 51% feature SAE sống sót dù PPL tốt (2606.03002).

---

## 2. Lăng kính 1 — Paper: PTQ cho LLM

### 2.1 Weight-only: hậu duệ GPTQ và lý thuyết
| Công trình | Venue / arXiv | Ý tưởng | Giới hạn → cơ hội |
|---|---|---|---|
| GPTAQ (GPTQv2) | ICML'25 · 2504.02692 | Hiệu chuẩn bất đối xứng: khớp với đầu ra của model FP | Vẫn là proxy theo lớp |
| Qronos | ICLR'26 · 2505.11695 | Luân phiên sửa lỗi quá khứ và khuếch tán lỗi về sau | Chủ yếu Llama-3; vẫn cục bộ theo lớp |
| GPTQ = Babai nearest plane | ICLR'26 · 2507.18553 | Diễn giải hình học; biến thể không clipping | Cận lỗi chỉ đúng khi không clipping |
| How much does random rotation help GPTQ | 2611.01669 | Khoảng cách tới WaterSIC: trung vị 0.04 bit; LLL ≤ 0.003 bit | **Đóng hướng "lattice reduction cho GPTQ"** |
| WaterSIC | 2603.04956 | Reverse waterfilling theo cột + mã hoá entropy | Mã độ dài thay đổi, **không ánh xạ được sang định dạng phần cứng**; rate thấp yếu (Llama-3.2-1B 2 bit: PPL 16.19 so với 9.76) |
| High-rate quantized MatMul I/II | 2601.17187, 2605.13768 | Giới hạn thông tin cho phép nhân ma trận; rate thấp "cần nghiên cứu thêm" | **Lý thuyết rate thấp đang mở** |
| YAQA | ICML'26 · 2505.22988 | Hessian Kronecker của KL toàn mô hình | Chi phí sketch; chưa ai tái hiện độc lập |
| GuidedQuant | ICML'25 · 2505.07004 | Mục tiêu từng lớp có trọng số gradient của loss cuối | — |
| QEP | NeurIPS'25 · 2504.09629 | Lan truyền và bù lỗi giữa các lớp | — |
| HIGGS | NAACL'25 · 2411.17525 | Định lý tuyến tính: PPL tăng ≈ Σ MSE từng lớp; quy hoạch động cấp phát bit | Chỉ kiểm chứng ở 3–8 bit |
| SINQ | ICML'26 · 2509.22944 | Scale hai trục chuẩn hoá bằng Sinkhorn, không cần calibration | — |
| any4 | ICML'25 · 2507.04610 | LUT 16 giá trị học được cho mỗi hàng | Không dùng được tensor core FP4 |
| D²Quant | NeurIPS'26 · 2602.02546 | Scale kép cho down_proj ở 2 bit | Khoảng cách tới FP vẫn lớn |

### 2.2 Vector / trellis / lattice (chế độ ≤ 3 bit)
QuIP# (2402.04396), AQLM (2401.06118), QTIP (2406.11235), GPTVQ (2402.15319, Qualcomm), VPTQ (2409.17066), PV-Tuning (2405.14852),
Q-Palette (NeurIPS'25, 2509.20214), GLVQ (NeurIPS'25, 2510.20984), NestQuant (ICML'25, 2502.09720), CurveTQ (2610.09212).

Số tham chiếu: Llama-3-8B 2-bit, WikiText-2 (ctx 8192): QTIP 7.33, QuIP# 7.84, BF16 5.54. Llama-3-70B: QTIP 4.97, BF16 2.59.

**Giới hạn chung:** chỉ thắng ở chế độ giải mã (memory-bound); không có kernel batched trên tensor core; kết quả mạnh nhất thường có fine-tune.

### 2.3 Weight + activation (W4A4 / W4A8)
QuaRot, SpinQuant, DuQuant, FlatQuant (ICML'25; Llama-3-8B W4A4 PPL 6.90–6.98 so với FP16 6.14), OSTQuant (ICLR'25), KurTail,
ResQ (ICML'25: không gian con PCA 1/8 giữ 8 bit), PrefixQuant, FPTQuant (Qualcomm, 2506.04985), ButterflyQuant, DartQuant (NeurIPS'25),
SingleQuant, 2609.21450.

**Mâu thuẫn:** "SOTA" năm 2026 (7.20–7.24) lại kém FlatQuant (6.90). Baseline lệch ±0.7 PPL giữa các paper → **benchmark không so sánh được với nhau**.

### 2.4 Microscaling FP4
MR-GPTQ (ICLR'26, 2509.23202), Four Over Six (2512.02010), RaZeR (2501.04052), AMXFP4 (2411.09909), MicroMix (ICLR'26, 2508.02343),
BRQ (2511.04214), DuQuant++ (2604.17789), LATMiX (2602.17681), INT vs FP (ICML'26, 2510.25602), AMD MXFP4 (2611.32873),
Great Inversion (2608.25188: làm phẳng trong nhóm và tập trung năng lượng là hai mục tiêu **đối nghịch** dưới shared-scale).

### 2.5 Mixed precision / any-precision
SliM-LLM, EvoPress, MatQuant, MatGPTQ (2602.03537), BitStack, Any-Precision LLM, DP-LLM, MoBiQuant.
**Gap:** cấp phát bit chưa ý thức về định dạng (format × rotation × rounding chưa được tìm kiếm chung); chi phí của ràng buộc "tiền tố" trong nested quantization ở 2–3 bit chưa được đo.

---

## 3. Lăng kính 1 (tiếp) — Low-precision training, QAT, scaling laws

| Chủ đề | Công trình chính | Điểm mở |
|---|---|---|
| FP8/FP4 training | DeepSeek-V3 FP8; Quartet (NeurIPS'25); FP4 All the Way (NeurIPS'25); NVIDIA NVFP4 12B/10T (2509.25149); TetraJet-v2 (ICML'26); Quartet II (ICML'26); MXFP4 trên MI355X (2605.09825); ALTO (2610.32229); Full-Stack FP4 (2607.04422) | Stochastic rounding và RHT **mâu thuẫn** giữa các paper; FP4 hoàn toàn chỉ được chứng minh ≤ 2B; NVIDIA vẫn giữ khoảng 16% số lớp ở BF16 |
| Scaling laws | Precision (ICLR'25), Undertrained (ACL'25), Unified (NeurIPS'25), QAT scaling (ICML'26), Compute-optimal QAT (ICLR'26) | PTQ không thích ứng theo mức over-train; các định luật dừng ở ~2B |
| Bit tối ưu | ParetoQ (2–3 bit, weight-only) và QuEST (W4A4 Pareto) | Chưa có định luật thống nhất cho W/A/KV/gradient |
| Ternary | BitNet b1.58 2B4T, BitNet v2, Tequila (ICLR'26), Sparse-BitNet | Không có model ternary > 4B huấn luyện nghìn tỉ token |
| Outlier | Massive activations, Super weight, Quantizable Transformers (Qualcomm), Gated Attention (NeurIPS'25), OSP (Muon + single-scale RMSNorm), 2603.05498 | Chưa ai kết hợp kiến trúc không outlier với FP4 training để bỏ RHT/lớp BF16 |
| Model gốc low-bit | gpt-oss, Kimi K2, Gemma 3 QAT, Nemotron 3, DeepSeek-V4 | Fine-tune/RL native low-bit chưa ổn định; **chuyển đổi định dạng chưa có nghiên cứu sai số**; GSQ (NeurIPS'26, 2604.18556) đưa INT4 xuống 2 bit |

---

## 4. Lăng kính 1 (tiếp) — KV cache, reasoning, MoE, diffusion, SSM

- **KV:** KIVI, KVQuant, CQ, QJL, PolarQuant (hai paper trùng tên), TurboQuant (ICLR'26), CommVQ, AQUA-KV, SQuat, KVTuner, NSNQuant, QuantSpec, ThinKV (ICLR'26), Block-GTQ (2606.24033), "Spend bytes on breadth" (2610.05685, 1-tác giả), KVDiagnosis (2608.09412), RoLaQ và NVFP4-MLA (MLA latent).
- **Reasoning:** Quantization Hurts Reasoning? (2504.04823), Quantization Meets Reasoning (ICLR'26, 2505.11574), Quantization Inflates Reasoning (2606.25519), Meta "think longer" (2606.00206), QWER (2612.01177, 1-tác giả), Reasoning-QAT (2601.14888), ReQAT (ICML'26, 2606.15682: lỗi tập trung vào token entropy thấp như chữ số và toán tử), OPD/OnQ/OnlineQAT/ONPTQ.
- **RL với rollout lượng tử hoá:** QeRL (ICLR'26), Jet-RL (2601.14243), FP8 RL toàn pipeline (2609.22870). Mức độ nghiêm trọng của sai lệch huấn luyện–rollout **còn tranh cãi**.
- **MoE:** QMoE, MoEQuant (ICML'25), MxMoE (ICML'25), EAQuant, VSRAQ (2606.05688: giữ quyết định top-k quan trọng hơn khớp logits), ProQuant (2610.30779), GSQ. **Chưa có nghiên cứu có bình duyệt** cho MoE cỡ frontier ở 2–3 bit trên tác vụ reasoning/agentic.
- **Diffusion/VLM:** SVDQuant/Nunchaku (ICLR'25), ViDiT-Q, Q-DiT, QVGen, OrbitQuant (2607.02461), MBQ (CVPR'25), VLMQ, VEQ. Metric bỏ sót hiện tượng nhấp nháy theo thời gian (temporal flicker).
- **SSM/hybrid:** Quamba/Quamba2, MambaQuant, "Why GDN survives 4-bit" (2609.04098), 2611.38968, DAMP, LDD dither, Lost in Rounding (2611.12127).
- **Agentic:** Mix-Quant (2605.20315) lượng tử hoá prefill nhưng giữ decode chính xác; Nemotron Ultra NVFP4 mất 2.5 điểm trên Terminal Bench. **Thiếu benchmark lượng tử hoá cho agent nhiều lượt.**

---

## 5. Lăng kính 2 — Nhóm nghiên cứu: Qualcomm AI Research và Qualcomm AI Residency VN (ex-VinAI)

> Xem chi tiết ở `01b_qualcomm_vinai.md` (cập nhật khi có kết quả khảo sát chuyên sâu).

Mạch nghiên cứu nhất quán của Qualcomm từ 2019 đến 2026 là **lượng tử hoá cho phần cứng tĩnh trên thiết bị**:
DFQ (ICCV'19) → AdaRound (ICML'20) → Bayesian Bits (NeurIPS'20) → White paper (2021) → Oscillations in QAT (ICML'22) →
FP8 (NeurIPS'22) → Pruning vs Quantization (NeurIPS'23) → Quantizable Transformers (NeurIPS'23) → GPTVQ (2024) →
LR-QAT (ICML'24) → FPTQuant (2025) → STaMP (sequence transform). Bộ công cụ: AIMET, Qualcomm AI Hub.

**Ràng buộc on-device định hình bài toán:** scale activation tĩnh (thường per-tensor), activation INT8/INT16,
weight INT4/INT8, ít hỗ trợ scale động theo token, giải mã bị giới hạn bởi băng thông bộ nhớ, ngân sách công suất.
Những ràng buộc này làm **phần lớn phương pháp GPU-centric (rotation online, scale động per-token, VQ) không chuyển giao được** — đây là một khoảng trống thực tế lớn.

---

## 6. Lăng kính 3 — Repo mã nguồn mở và nút thắt hệ thống

| Hệ thống | Hỗ trợ | Nút thắt đã ghi nhận |
|---|---|---|
| llm-compressor | GPTQ/AWQ/SmoothQuant/SpinQuant; W8A8, W4A16, NVFP4, MXFP4 | MXFP4 kèm activation chưa được hỗ trợ cho compressed-tensors; lượng tử hoá attention còn thử nghiệm |
| GPTQModel | Nhiều định dạng nhất; Marlin/Machete/ExLlama/BitBLAS | Quy ước zero-point lệch nhau giữa các công cụ → checkpoint dễ vỡ |
| torchao | INT4, 8da4w, MX/NVFP4 (prototype), QATConfig | NVFP4 suy luận mới ở mức prototype; tăng tốc phụ thuộc vào việc chọn lớp |
| ModelOpt / TensorRT-LLM | NVFP4, FP8, INT4 AWQ, SVDQuant, AutoQuantize | NVFP4 chỉ chạy trên Blackwell; KV NVFP4 ràng buộc W/A FP8 |
| AutoRound | INT2–8, FP8, MX/NVFP4; xuất GGUF | MXFP4 "no real kernels" |
| bitsandbytes | NF4/FP4/LLM.int8 | Dequant mỗi lượt forward; chậm 2× so với kernel LUT (2604.02556) |
| llama.cpp | k-quants, i-quants (lưới E8), imatrix, MXFP4, NVFP4 `[unverified]` | Hướng dẫn chọn định dạng dựa trên giai thoại và PPL (2601.14277); fork ik_llama có kiểu trellis |
| vLLM / SGLang | Marlin, Machete, CUTLASS FP8/NVFP4, MoE MXFP4 | Marlin chỉ đạt 30–40% băng thông trên A800; W4A16 < 1× khi batch > 128; kernel MoE low-bit không phục vụ tốt cả prefill lẫn decode |
| Kernel | Marlin, Machete, FLUTE, BitBLAS, T-MAC, QServe, LiquidGEMM, HadaCore, CUTLASS SM100 FP4 | VQ thiếu batched GEMM; kernel W4A8 bị giới hạn bởi bước dequant |

**Phê bình phương pháp đánh giá:** "Give Me BF16 or Give Me Death" (ACL'25): FP8 không mất mát, INT8 mất 1–3%, W4A16 ≈ W8A8 INT. "Accuracy is not all you need" (NeurIPS'24): flip rate. Ngữ cảnh dài (2505.20276). Phân tích feature SAE (2606.03002).

---

## 7. Lăng kính 4 & 5 — Thực tiễn và liên ngành

**Vấn đề thực tiễn (theo mức đau):**
1. Chi phí mỗi câu trả lời đúng của model reasoning: cần một thước đo end-to-end, không chỉ tốc độ mỗi token.
2. Phân mảnh định dạng: MXFP4, NVFP4, INT4, FP8 E4M3, UE8M0 phân tán trên Hopper/Blackwell/MI355/NPU. Cần chuyển đổi định dạng có kiểm soát sai số.
3. On-device: scale tĩnh, giải mã bị giới hạn băng thông, công suất.
4. MoE: kernel low-bit, expert hiếm khi được kích hoạt, quyết định routing bị lật.
5. Agent nhiều lượt và ngữ cảnh dài: lỗi tích luỹ.

**Liên ngành — lý thuyết đã có, thực hành chưa dùng:**
| Lý thuyết | Trạng thái | Cơ hội |
|---|---|---|
| Rate–distortion cho MatMul, reverse waterfilling | Có ở rate cao, cần mã hoá entropy | **Hiện thực hoá bằng các tầng định dạng phần cứng; lý thuyết rate thấp** |
| Lattice / trellis | Độ chính xác cao nhưng thiếu kernel | Giải mã lattice native trên Blackwell |
| Dither / sigma-delta / error feedback | Có cho recurrent state | Dither có seed cho trọng số và KV; error feedback trong vòng lặp tự hồi quy |
| Imitation learning (compounding error) | Đã dùng cho on-policy distillation | **Lý thuyết** về độ nhạy của quỹ đạo: vì sao rẽ nhánh có hại hay vô hại |
| Hệ động lực / Lyapunov | TQS cho time-series (2606.13300); TASQ cho diffusion | Cấp phát bit theo hệ số khuếch đại của vòng lặp cho LLM reasoning |
| Interpretability (SAE, circuits) | Sống sót của feature, computation collapse | Lượng tử hoá bảo toàn feature/mạch |
| Optimal transport | Sliced-Wasserstein ở bit thấp | Mục tiêu theo phân phối đầu ra toàn mô hình |

---

## 8. Danh sách khoảng trống (gap list) — đầu vào cho `02_topic_selection.md`

| ID | Khoảng trống | Bằng chứng | Mức đông đúc (12/2026) |
|---|---|---|---|
| GAP-01 | Chế độ ≤ 3 bit trên **định dạng phần cứng chuẩn**: thiếu lý thuyết và phương pháp | 2605.13768 (rate thấp "cần nghiên cứu thêm"), WaterSIC 2-bit yếu, QTIP/VQ không có tensor core, HIGGS chỉ đúng 3–8 bit, ParetoQ | Trung bình |
| GAP-02 | Giải thích và dự đoán **suy giảm theo chiều dài quỹ đạo** (reasoning, agent): vì sao rẽ nhánh có hại | ONPTQ (độ phân kỳ sau rẽ nhánh không đổi), mâu thuẫn về token inflation, proxy offline thất bại | Cao về phương pháp, **thấp về lý thuyết/chẩn đoán** |
| GAP-03 | Chi phí mỗi câu trả lời đúng dưới SLO thật (accuracy × token × latency × năng lượng) | 2606.25519 vs 2612.01177; năng lượng GPTQ 32B | Trung bình |
| GAP-04 | Lượng tử hoá cho **agent nhiều lượt** (benchmark và phân tích) | Mix-Quant, Terminal Bench | Thấp |
| GAP-05 | Chuyển đổi định dạng giữa các checkpoint gốc low-bit (MXFP4 ↔ NVFP4 ↔ INT4 ↔ NPU) | PR của NVIDIA/AMD, không có nghiên cứu sai số | Thấp (nhưng phạm vi khoa học hẹp) |
| GAP-06 | On-device với ràng buộc tĩnh: activation/KV static, W4A8/W4A16, công suất | Ràng buộc Hexagon; FPTQuant, STaMP | Trung bình–thấp |
| GAP-07 | So sánh chuẩn hoá các mục tiêu xuyên lớp (GPTAQ, Qronos, GuidedQuant, YAQA, QEP) + lý thuyết triệt tiêu lỗi | Chưa có so sánh trực tiếp; 2609.11716 | Thấp–trung bình |
| GAP-08 | Kiến trúc/optimizer không outlier kết hợp FP4 training | OSP, Gated Attention, NVFP4 recipe | Thấp nhưng **rất đắt** |
| GAP-09 | MoE cỡ frontier ở 2–3 bit trên reasoning/agent; routing-preserving | MoEQuant, EAQuant, VSRAQ, ProQuant | Trung bình; đắt |
| GAP-10 | Benchmark W4A4 không so sánh được (±0.7 PPL) — cần giao thức chuẩn | §2.3 | Thấp; giá trị cộng đồng cao |
| GAP-11 | Recurrent state của hybrid | DAMP, LDD, 2611.12127 | **Cao — tránh** |
| GAP-12 | On-policy calibration/distillation | ONPTQ, OPD, OnQ, OnlineQAT | **Rất cao — tránh làm phương pháp chính** |
