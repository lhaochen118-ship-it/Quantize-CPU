# Danh sách tài liệu đã khảo sát (arXiv) — đầy đủ

Nguồn: các truy vấn arXiv API trong phiên (lưu tạm ở scratchpad `arx*.xml`, `r*.xml`), đối chiếu lại ngày 2026-12-11.
Cột "đã có trong repo" = mã arXiv đã xuất hiện ở file khác của repo trước lần đối chiếu này.
Lỗ hổng phát hiện: 21/64 bài đã khảo sát nhưng chưa từng được ghi vào repo; bổ sung tại đây.

**Việc phải làm trước khi viết bài:** ~~đọc toàn văn 2110.08919~~ (xong 11/12, rủi ro thấp–vừa, xem bảng) ~~và 2601.09985~~ (xong 13/12, rủi ro thấp, xem bảng), cập nhật mục novelty trong `HANDOFF_RESEARCH.md`.

| arXiv | Tiêu đề | đã có trong repo | Liên quan / việc cần làm |
|---|---|---|---|
| 1004.5529 | High-Rate Vector Quantization for the Neyman-Pearson Detection of Correlated Processes | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2012.11098 | Sublinear Maximum Inner Product Search using Concomitants of Extreme Order Statistics | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2108.00644 | Jointly Optimizing Query Encoder and Product Quantization to Improve Retrieval Performance | **chưa** | JPQ: học chung query encoder + PQ cho retrieval — related work (cần encoder, ta thì không). |
| 2110.08919 | Low-Precision Quantization for Efficient Nearest Neighbor Search (Ko, Keivanloo, Lakshman, Schkufza, Amazon; preprint arXiv 2021, 5 trang) | **đã đọc toàn văn 11/12/2026** | **Rủi ro novelty thấp–vừa (chỉ trùng cách đặt vấn đề).** Lượng tử vô hướng từng chiều, chỉ thử int8 (B=8); khoảng cắt μ±σ từ phân phối Gauss khớp trên item (hoặc max tuyệt đối), giả định các chiều độc lập. Không có phép xoay/cơ sở, không dùng phân phối query, không phân bit theo chiều, không hệ số theo vector, không rerank. Chỉ so với float32 trong HNSWlib/FAISS/NGT (SIFT, GloVe100, PRODUCT60M; Recall@100 giảm 1.7–5.7 điểm); không so PQ/OPQ/ScaNN. Phải trích dẫn như prior art gần nhất về lượng tử vô hướng giữ metric và nêu rõ khác biệt: cơ sở joint từ Σ_q, reverse water-filling có chiều 0 bit, chọn clip theo recall trên Q_val, so cùng bộ nhớ (tính cả side info) với AVQ-PQ/OPQ, chế độ 1–4 bit. |
| 2204.00185 | Distill-VQ: Learning Retrieval Oriented Vector Quantization By Distilling Knowledge from Dense Embeddings | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2401.09350 | Foundations of Vector Retrieval | **chưa** | Sách tổng quan vector retrieval — trích dẫn nền. |
| 2402.18096 | No Token Left Behind: Reliable KV Cache Compression via Importance-Aware Mixed Precision Quantization | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2403.01241 | IntactKV: Improving Large Language Model Quantization by Keeping Pivot Tokens Intact | **chưa** | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2404.00774 | SOAR: Improved Indexing for Approximate Nearest Neighbor Search | **chưa** | SOAR (ScaNN): spilling cho IVF — related work phía index, không cạnh tranh trực tiếp với scalar quantization. |
| 2405.14256 | ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2407.09141 | Accuracy is Not All You Need | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2410.13780 | Optimal Quantization for Matrix Multiplication | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2410.14570 | Understanding the Difficulty of Low-Precision Post-Training Quantization for LLMs | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2411.17525 | Pushing the Limits of Large Language Model Quantization via the Linearity Theorem | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2504.02692 | GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2504.09629 | Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2505.15909 | Is (Selective) Round-To-Nearest Quantization All You Need? | **chưa** | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2506.19505 | AnTKV: Anchor Token-Aware Sub-Bit Vector Quantization for KV Cache in Large Language Models | **chưa** | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2507.18553 | The Geometry of LLM Quantization: GPTQ as Babai's Nearest Plane Algorithm | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2508.04257 | KVSink: Understanding and Enhancing the Preservation of Attention Sinks in KV Cache Quantization for LLMs | **chưa** | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2512.00378 | The Information Theory of Similarity | **chưa** | Rate-distortion cho encoding giữ thứ hạng — liên quan khung lý thuyết (giới hạn bit). |
| 2512.00956 | WUSH: Near-Optimal Adaptive Transforms for LLM Quantization | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2601.09985 | FaTRQ: Tiered Residual Quantization for LLM Vector Search in Far-Memory-Aware ANNS Systems | **có (13/12, bản HTML, phần cuối chỉ có tóm tắt)** | **Rủi ro novelty thấp.** Đo bằng L2 (không phải MIPS): mã PQ thô ở bộ nhớ nhanh + residual ternary (~1.6 bit/chiều, k khác 0 chọn theo từng vector bằng max Σtop-k|e|/√k) đọc từ far memory (CXL), refine dần và dừng sớm. Hiệu chỉnh: OLS tuyến tính toàn cục 4 trọng số trên ~0.3% DB. **Không** dùng query (lập luận residual đẳng hướng, ngược với Σ_q của ta), không xoay/eigenbasis, bit đều, không chọn clip theo Q_val, không có gain ridge theo chiều, không có factor 4-bit, không so cùng bit với SQ cho MIPS. Chỉ trùng: residual trên mã thô (gần BTQ tiers), scalar lưu theo vector, hiệu chỉnh tuyến tính học được. Dùng làm baseline/trích dẫn, không chặn ý tưởng. Dataset Wiki 88M (768-D), LAION 100M. |
| 2601.17187 | High-Rate Quantized Matrix Multiplication I | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2603.04956 | WaterSIC: Information-Theoretically (Near) Optimal Linear Layer Quantization | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2604.18555 | A Note on TurboQuant and the Earlier DRIVE/EDEN Line of Work | **chưa** | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2604.18556 | GSQ: Highly-Accurate Low-Precision Scalar Quantization for LLMs via Gumbel-Softmax Sampling | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2604.19157 | SAW-INT4: System-Aware 4-Bit KV-Cache Quantization for Real-World LLM Serving | **chưa** | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2604.19528 | Revisiting RaBitQ and TurboQuant: A Symmetric Comparison of Methods, Theory, and Experiments | **chưa** | Baseline: RaBitQ thường thắng TurboQuant ở IP-estimation/NN search. Nếu so với TurboQuant thì phải so cả RaBitQ (V06 có rabitq). |
| 2604.19884 | From Signal Degradation to Computation Collapse: Uncovering the Two Failure Modes of LLM Quantization | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2605.02404 | Statistically-Lossless Quantization of Large Language Models | **chưa** | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2605.13768 | High-Rate Quantized Matrix Multiplication II | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2605.19972 | Block-Sphere Vector Quantization | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2605.26266 | Quantized Keys Steal Attention: Bias Correction for KV-Cache Compression in Video Diffusion | **chưa** | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2606.02823 | Qift: Shift-Friendly No-Zero W2 Post-Training Quantization for Rotated W2A4/KV4 LLM Inference | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2606.05688 | Value-and-Structure Alignment for Routing-Consistent Quantization of Mixture-of-Experts Models | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2606.15682 | ReQAT: Achieving Full-Precision Reasoning Accuracy with 4-bit Floating-Point Quantization-Aware Training | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2606.24033 | Block-GTQ: RoPE-Block Rate Allocation for KV-Cache Quantization | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2607.01478 | Boundary-Aware Quantization: Finite-Scale Decision Geometry of Neural Classifiers | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2607.18745 | Contraction-Gauge Preconditioning for Quantized Matrix Multiplication | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2608.02691 | Output-Aware Rotation for INT2 KV-Cache Quantization | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2608.09412 | KVDiagnosis: A Diagnostic Benchmark for KV-Cache Compression in Long-Context Language Models | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2608.11212 | Detecting a Route Flip Is Easier Than Knowing Whether to Fix It: Causal Route-Mediated Damage in Quantized Mixture-of-Experts | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2608.21019 | Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2608.25188 | Transforms for LLM Quantization: The Great Inversion and Format Co-Design | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2609.00364 | Closed Forms and Synthetic Twins: Predicting Approximate Nearest Neighbor Recall from Embedding Statistics | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2609.02155 | Exact Limits of Random Projections for Preserving Geometry: Distance Recovery, Nearest-Neighbor Rankings, and Covariance Shape in Gaussian Models | **chưa** | Giới hạn JL cho xếp hạng NN — lý thuyết liên quan ý 'lỗi chung không đổi thứ hạng' (A08). |
| 2609.11716 | Why Does Post-Training Quantization Work? | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2609.16391 | Where Post-Training Quantization Breaks Text Embedders: A Measured Map Across Four Embedder Families | **chưa** | PTQ của embedder (trọng số), không phải vector — liên quan gián tiếp (ranking-aware objective không transfer). |
| 2609.19880 | D-Quant: Driftable Entropy Coding for KV Cache Quantization | **chưa** | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2609.36828 | Calibrate the Decisions That Change the Future: On-Policy Post-Training Quantization for Multimodal Large Language Models | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2609.37416 | Scale Sensitivity in Low-Bit Post-Training Quantization: Curvature of the Quantization Error Landscape | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2609.38121 | WUSH-KV: KV Cache Quantization with Data-Adaptive Transforms | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2610.05685 | Spend Bytes on Breadth: Precision-Count Trade-offs for Decode-Time KV Compression in Long Chain-of-Thought Reasoning | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2610.14934 | FidelityQ: Preserving Predictive Fidelity in Ultra-Low-Bit Language Model Quantization | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2610.18139 | Revisiting Error Feedback for Model Quantization | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2610.23931 | STLQ: Spatio-Topological Linkage Quantization for Approximate Nearest Neighbor Search | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2611.00486 | Integer-Exact Microscaling: Accurate 4-Bit Weight Formats for INT8 Matrix Units | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2611.01669 | How Much Does Random Rotation Help GPTQ? Sharp Worst-Case Rate Gaps in the High-Rate Regime | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2611.03927 | Modular and Efficient Approximate Nearest Neighbors Search with Vectorium and kANNolo | **chưa** | Thư viện ANN (Rust) — tham khảo hệ thống. |
| 2611.11079 | When Calibration Data Matter in Sub-4-Bit Language Model Quantization | **chưa** | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2611.16478 | One Model, Two Precisions: Does Disagreement Between Quantized Copies Tell You When a Small Model Is Wrong? | **chưa** | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
| 2611.27155 | The Vulnerability Window: Decision Instability in Quantized Reward Models | có | LLM/KV-cache quantization — chỉ là bối cảnh, không cạnh tranh trực tiếp. |
| 2611.40712 | Adapting Graph Construction with Learned Matrices for Cross-Modal Vector Search | có | Liên quan gián tiếp (lý thuyết lượng tử hoá). |
