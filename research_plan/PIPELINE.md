# Pipeline triển khai: Selection-Aware Quantization trên Kaggle CPU

Tài liệu này nối kế hoạch nghiên cứu (`Quantization_CPU_NeurIPS_Breakthrough_Research_Master_Plan.pdf`, Phần VII §47–56) với code và các đợt chạy. Mọi con số thời gian dưới đây là **ước lượng trước khi đo**. Bộ cost model (`kaggle_ops/state/observed.jsonl`) thay chúng bằng số đo sau mỗi phiên.

## 1. Nguyên tắc

| Nguyên tắc | Cách áp dụng |
|---|---|
| Không tính lại cái đã có | T2I-1M và DBpedia-1536 (split + GT) là dataset public của `nhatlong1103`. Job mount trực tiếp (`ds:`), không tải về container. |
| Việc nặng lên Kaggle | Container của agent chỉ chạy unit test và smoke trên dữ liệu tổng hợp nhỏ (< 1 phút/lệnh). |
| Song song bằng tiến trình | Mỗi phiên 4 vCPU. Job dài chạy một mình với 4 luồng BLAS; job ngắn chạy 4 lane × 1 luồng (`kaggle_ops/plan.py`, LPT). |
| Không tốn thời gian thừa | Mỗi job tính moments, GT, top-300 chính xác **một lần**, rồi lặp κ (và nhiều phương pháp với dữ liệu tổng hợp) bên trong. Bảng clip Gauss được cache (`sa_runs/clip_table.json`), tiết kiệm 35 s/job. |
| Giao thức đánh giá cố định | Q_cal = learn[:90k] (moments, propensity); Q_val = learn[90k:91k] (chọn κ / kế hoạch tier); Q_test = test[:2000] (báo cáo). Không chọn tham số trên Q_test. Propensity `oracle_test` dùng Q_test và **chỉ là cận trên có nhãn leak**. |
| Kết quả ghi ngay | Mỗi giá trị κ ghi lại `<tag>.json` + `<tag>.npz` (mảng recall từng query để bootstrap), nên phiên chết giữa chừng vẫn còn phần đã xong. |

## 2. Code

| File | Vai trò |
|---|---|
| `experiments/vector_search/qvs/sa.py` | Thư viện: top-K theo khối GEMM, σ∂, cận union (Cantelli / Markov), phân rã r_gauss / r_perm / r_act, RC-Clip (κ), `iso_geomean_ridge`, `joint_bnd`, propensity giải tích/thực nghiệm, gán tier. Không sửa `core.py` / `methods.py`. |
| `sa_runs/data.py` | Nạp `t2i`, `dbp`, `msm` (khi dataset MSMARCO được công bố) và `synth:<tham số>`; chia split; bảng clip cache. |
| `sa_runs/core_sweep.py` | X2.1 + X2.2 + X2.3 + X7.2 + X2.13 + X6.2 + X7.4 + X7.1 (trục chiều). Một job = (dữ liệu, B, seed, phương pháp[, …]), lặp κ. |
| `sa_runs/btq.py` | BTQ-item X3.1–X3.5, X3.13–X3.14, X1.13. Một job = (dữ liệu, base, κ, seed); 6 mức bit, 13 kế hoạch tier × 16 propensity, cùng 6 mốc uniform. |
| `sa_runs/rhom.py` | Bảng R_hom(σ) theo từng query (dự báo recall từ σ∂). |
| `sa_runs/make_jobs.py` | Sinh JSONL cho từng đợt. |
| `sa_runs/tests/test_sa.py` | 8 unit test: top-K so với brute force; κ = 1 trùng bit-for-bit với code cũ; σ∂ đúng định nghĩa sim1b; bảng clip cache đúng. |

## 3. Các đợt (wave)

### Wave 1 (G0 + G★1): 298 job, plan 172 phiên, makespan dự kiến ~5 h trên 15 tài khoản × 5 slot

| Nhóm | Job | Nội dung | Ước lượng 1 luồng |
|---|---|---|---|
| core T2I-1M | 72 | 9 phương pháp × B ∈ {1,2,3,4} × seed {0,1}; κ ∈ {0.75,1,1.25,1.5,2,2.5,3} | 30 min, 6 GB |
| core DBpedia-890K | 72 | như trên, d = 1536 | 150 min, 20 GB |
| BTQ T2I-1M | 12 | base {iso_identity, rand, joint_qaware} × κ {1,2} × seed {0,1}; ngân sách 1.5 / 2 / 3 bit | 90 min |
| BTQ DBpedia (300k item, GT tính lại) | 12 | như trên | 240 min |
| R_hom | 2 | T2I, DBpedia | 15–25 min |
| Tổng hợp | 128 | ov ∈ {0,.3,.7,1} × aq ∈ {.5,1.5} × lognorm ∈ {0,.5} × rank_q ∈ {full,8} × B {2,3} × seed {0,1}; 7 phương pháp × κ {1,2} mỗi job | 6 min |

Phương pháp: `rand`, `pca_recon`, `pca_qaware`, `joint_qaware`, `iso_identity`, `iso_whiten`, `iso_geomean` (bản gốc, giữ lại để đo ảnh hưởng của lỗi `inv(Sx)` đã audit), `iso_geomean_ridge`, `joint_bnd`.

Smoke trước wave: kernel `yuan1103/qvs-sa-smoke` chạy mỗi loại job một bản thu nhỏ trên dữ liệu thật để kiểm tra đường dẫn mount, RAM và tốc độ. Wave chỉ được đẩy khi smoke có rc = 0 cho cả 4 job.

### Cổng quyết định D-U1 (sau wave 1)

- **Đo**: recall@10 ± CI bootstrap theo query (2000 query; ghép seed).
- **G0 qua** khi κ = 1 tái lập E1 (chênh ≤ 0.005 với `results/` cũ, cùng B / phương pháp).
- **G★1 qua (RC-Clip)** khi κ* chọn trên Q_val cải thiện recall@10 trên Q_test ≥ 0.01 với CI 95% không chứa 0, ở ≥ 2/3 cấu hình B ≤ 3. Nếu không qua, ghi vào `negative_findings/`.
- **σ∂**: Spearman(σ∂, 1 − recall) trên các cấu hình phải vượt Spearman(MSE, 1 − recall) trên cả hai dataset thật. Nếu không, ghi rõ là âm tính.
- **BTQ-item**: propensity giải tích (Q_cal) phải thắng uniform cùng ngân sách và thắng `random`/`norm` với CI không chứa 0. Khoảng cách tới `oracle_test` được báo cáo nguyên trạng.

### Wave 2 (sau D-U1)

- MSMARCO e5-small (1M; khi shard 0 mã hoá xong → `collect_msm.py` → dataset public), chạy lại core + BTQ với κ*, ngân sách đã chọn.
- G1: baseline chính thức (faiss PQ/OPQ, ScaNN, thư viện RaBitQ, SAQ, LeanVec). Cần kernel có internet để cài gói; probe trước một kernel.
- Mở rộng BTQ: kết hợp κ* + joint_bnd + tier; DBpedia đủ 890k nếu RAM cho phép (fp16).
- G5 (LLM, X5.4 / V1-X43 / V1-X44): đọc `direction_c/launch.py` trước. Các tài khoản huyenco / loinguyentran / mucnokieu / mxuanquy đang chạy kernel `cq-*` của hướng C, nên được đặt cuối danh sách ưu tiên.

### Wave 3+

G2–G4, G6 theo §55–56 của kế hoạch, chỉ mở khi cổng trước qua.

## 4. Vận hành

```bash
export SP=/tmp/claude-0/s/<id>/scratchpad
```
```bash
python3 experiments/vector_search/sa_runs/make_jobs.py w1 > $SP/w1/jobs.jsonl
```
```bash
python3 -m kaggle_ops.plan $SP/w1/jobs.jsonl $SP/w1/plan.json
```
```bash
python3 -m kaggle_ops.orchestrate $SP/w1/plan.json $SP/w1/orch --wave w1 --kag $SP/kag.sh --prefix qsa --code kaggle_ops,experiments
```

Orchestrator: ≤ 5 phiên/tài khoản; nếu push thất bại (ví dụ tài khoản đã đầy slot vì hướng C) thì tránh tài khoản đó cho phiên này; retry 1 lần; resume được sau khi container khởi động lại. Kết quả nằm ở `$SP/w1/orch/`. Bảng tổng hợp (`sa_runs/aggregate.py`) đọc mọi `*.json`/`*.npz` và tính CI bootstrap.

## 5. Rủi ro đã biết

- DBpedia core cần ~20 GB RAM (X 5.5 GB + Yh 5.5 GB + tạm). Nếu OOM, orchestrator tách phiên; dự phòng là `--nitems 500000`.
- Ước lượng thời gian chưa đo. Smoke + 10 phiên đầu sẽ hiệu chỉnh cost model.
- `iso_geomean` gốc có thể ra NaN trên DBpedia vì `inv(Sx)`. Nếu vậy, đó là kết quả cần ghi (audit V1.0), không phải lỗi pipeline.
