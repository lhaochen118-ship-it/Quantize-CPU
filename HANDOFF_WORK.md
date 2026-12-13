# HANDOFF CÔNG VIỆC & TIẾN TRÌNH — cập nhật 10/12/2026, ~10:30 UTC (17:30 giờ VN)

> **[Mới nhất] Trạng thái hiện tại (13/12/2026 ~09:30 UTC):** đã chạy xong cả 4 vòng (100 hướng mỗi vòng); kết quả ở `research_plan/RESULTS_R1.md` … `RESULTS_R4.md`, tóm tắt vòng 4 ở `research_plan/HANDOFF_RESEARCH.md` §11. Vòng lặp **TẠM DỪNG** chờ người dùng chọn bước tiếp (đề xuất: HANDOFF_RESEARCH §11.5). Không còn phiên Kaggle nào chạy; orchestrator đã dừng (wave w1r kết thúc, ORCH_EXIT 0); tác vụ tự khởi động lại mỗi giờ đã tắt. Mảng npz theo query: dataset `nhatlong1103/qsa-perquery-npz`.
> File này viết 10/12 và đã cũ; phần vận hành mới nhất ở `research_plan/HANDOFF_OPERATIONS.md` (§17–§19).


> File này để một khung chat mới **tiếp quản ngay**: việc đang chạy, tài khoản nào làm gì, dataset, code ở đâu, quyết định đã có, và việc cần làm tiếp. Nội dung khoa học (giả thuyết, findings, số liệu) nằm ở [`HANDOFF_RESEARCH.md`](HANDOFF_RESEARCH.md).
>
> **Không có token nào trong repo này.** Token Kaggle chỉ được Long dán trong chat; khi chạy thì truyền qua biến môi trường từng lệnh (`KAGGLE_API_TOKEN`, hoặc `KG_<account>` cho `launch.py`). Không bao giờ ghi token ra file, repo hay memory.

---

## 1. Trạng thái tổng quát

| Hướng | Vai trò | Trạng thái | Việc đang chạy |
|---|---|---|---|
| **B** vector search query-aware | **Chính** | E1 qua cổng (positive); E2 đang chạy | Encode MSMARCO 1M passage (5 kernel), E2 DBpedia (4 kernel) |
| **C** PTQ theo layer → c_Q | Phụ | Giả thuyết gốc negative; đã pivot sang c_Q; đang thu số | ~17 kernel E2/E4 + hàng đợi chưa đẩy |
| **A** GPTQ = Babai nhiều layer | – | **Đã dừng** (novelty bị chiếm) | Không có |

Ước lượng tiến độ so với kế hoạch B (~80–95 CPU-h): đã xong E0 một phần (T2I, DBpedia; MSMARCO đang làm), E1, E1b; đang ở cổng E2 (~20 CPU-h đầu).

---

## 2. Quyết định Long đã đưa ra (theo thời gian, 10/12/2026 UTC)

1. **Chọn hướng chính = vector search** (thay xoay ngẫu nhiên trong RaBitQ/TurboQuant bằng biến đổi thích nghi). PTQ theo layer là dự phòng.
2. **Đồng ý góc query-aware** (khác SAQ/ASH: dùng Σ_q và Σ_x, giữ xoay ngẫu nhiên trong khối).
3. **Yêu cầu chất lượng:** code tối ưu và chính xác; kết quả/dataset tái dùng được thì public trên Kaggle `nhatlong1103` (dự phòng `yuan1103`).
4. **Tài khoản Kaggle:** các tài khoản khác là của teammates, họ đã đồng ý cho Long chạy. Long muốn chạy **A, B, C song song** trên các tài khoản đó. (Đã nhắc Long rủi ro Kaggle khoá tài khoản nếu phát hiện một người điều khiển nhiều tài khoản, và khuyên tạo lại token vì token đã dán dạng chữ trong chat.)
5. **Không lưu token** ở bất kỳ đâu.
6. **08:45 — Dừng A, dồn CPU sang B** (4 tài khoản của A chuyển cho B).
7. **08:46 — Chuyển C sang nghiên cứu c_Q** (thay vì dừng hẳn C) sau khi cổng R_crit < 1 bit kích hoạt.
8. Quy tắc chung: hỏi trước khi sửa code repo hoặc mở PR. Ngoại lệ: Long yêu cầu trực tiếp tạo nhánh handoff này (10:20).
9. 10:20 — Long đổi khung chat, yêu cầu 2 file handoff này trên một nhánh đặt tên theo hướng nghiên cứu hiện tại.

---

## 3. Phân bổ tài khoản Kaggle (chỉ tên, KHÔNG token)

| Tài khoản (owner slug) | Hướng | Việc hiện tại |
|---|---|---|
| `nhatlong1103` | B | Chủ các dataset public; kernel `qvs-msm-enc-corpus-*`, `qvs-e2-dbp-b*` |
| `yuan1103` | B | Dự phòng / chạy song song cho B |
| `anderson1202` | B (trước là A) | encode MSMARCO, E2 DBpedia |
| `dinhthinh` | B (trước là A) | encode MSMARCO, E2 DBpedia |
| `hieuho669` | B (trước là A) | encode MSMARCO |
| `huuhien95` | B (trước là A) | encode MSMARCO query (đã xong) |
| `huyenco` | C | kernel `cq-*` |
| `loinguyentran` | C | kernel `cq-*` |
| `Mucnokieu` (slug `mucnokieu`) | C | kernel `cq-*` |
| `Mxuanquy` (slug `mxuanquy`) | C | kernel `cq-*` |

Giới hạn: tối đa **5 batch CPU session đồng thời / tài khoản** (lỗi push "Maximum batch CPU session count of 5"). Kaggle CPU: 4 vCPU (2 core + HT), 32 GB RAM, torch 2.11, transformers 5.20, internet bật.

---

## 4. Job đang chạy (snapshot ~10:25 UTC)

### 4.1 Hướng B (theo thread B)

| Kernel | Tài khoản | Nội dung | Trạng thái / ETA |
|---|---|---|---|
| `qvs-msm-enc-corpus-0` … `-4` | nhatlong1103, yuan1103, anderson1202, dinhthinh, hieuho669 (mỗi tài khoản 1 shard 200K passage) | Encode 1M passage BeIR/msmarco bằng `intfloat/e5-small-v2` → `msm_corpus_{s}.npy` + ids | RUNNING, ETA ~11:00 UTC |
| `qvs-msm-enc-queries-0` | huuhien95 | Encode 510K query | **Xong** |
| `qvs-e2-dbp-b1` … `-b4` | nhatlong1103, yuan1103, anderson1202, dinhthinh | E2 DBpedia OpenAI-1536: 7 phương pháp × 2 seed, mỗi kernel 1 mức bit | RUNNING (lần chạy thứ 3 sau khi sửa lỗi thiếu faiss và lỗi đọc file > 2 GB), ETA ~11:00 UTC |

Output E2: `/kaggle/working/<tag>.json` (list dict: data, B, method, seed, mse, mse_top, pred, ratio, r10, r100, r10_rerank100, nzero_dims, maxbits, sec), dòng cuối log `ALL_DONE`.

### 4.2 Hướng C (theo thread C, chi tiết trong `experiments/direction_c/HANDOFF_C.md` và `jobs_w*.json`)

Kernel slug = `cq-<tên job>` trên owner tương ứng. Đang chạy (ETA 11:00–13:00 UTC):
- E2 Qwen3-0.6B: `e2-q06-tiered0248-R2p5`, `e2-q06-tiered0234-R2p14062`, `e2-q06-tiered0234-R2p5`, `e2-q06-gptqmse-b2/b3-g128-none`, `e2-q06-gptqlut-b2/b3-g128-none`, `e2c4-q06-gptq-b4-g128-none` (PPL WikiText + C4).
- E2 Llama-3.2-1B: `e2-l1b-gptq-b4-g128-none` (Mucnokieu), `e2-l1b-gptq-b3-g128-none` (Mxuanquy), `e2-l1b-gptqmse-b2`, `e2-l1b-gptqlut-b2`.
- E4: Qwen3-1.7B (`e4-q17-L0-7`, `L7-14`, `L14-21`, `L21-28`), Llama-3.2-1B (`e4-l1b-L0-4`, `L4-8`, `L8-12`, `L12-16`).

**Hàng đợi chưa đẩy** (`jobs_w4.json`, `account: null`): `e2-l1b-gptqmse-b3`, `e2-l1b-gptq-b2`, `e2-l1b-rtn-b4`, `e2-q06-gptqmse-b2-g128-haar0`, `e2-q06-gptqlut-b2-g128-haar0`, `e2c4-q06-rtn-b4`, `e2c4-q06-fp`. Cần gán account/owner khi có phiên trống rồi `launch.py push`.

### 4.3 Cách khung chat mới tự lấy kết quả E2 (và các job khác)

Output của kernel Kaggle **vẫn nằm trên Kaggle** sau khi kernel xong, nên chat mới tải lại được, miễn là có token của tài khoản sở hữu (Long dán lại trong chat; chỉ đặt qua biến môi trường cho từng lệnh).

Lệnh chung (kaggle CLI 2.x nhận token dạng KGAT_ qua env):
```bash
pip install -q "kaggle>=1.7"
KAGGLE_API_TOKEN=<token của owner> kaggle kernels status <owner>/<slug>     # RUNNING / COMPLETE / ERROR
KAGGLE_API_TOKEN=<token của owner> kaggle kernels output <owner>/<slug> -p <thư mục>
```

**Hướng B** (bảng đầy đủ: [`experiments/vector_search/kaggle/MANIFEST.md`](experiments/vector_search/kaggle/MANIFEST.md); `run.py` + `kernel-metadata.json` nguyên bản từng kernel ở `experiments/vector_search/kaggle/pushed/`):

| Kernel id (owner/slug) | Output cần tải | Sau khi tải |
|---|---|---|
| `nhatlong1103/qvs-e2-dbp-b1` | `dbp_b1.json` | gộp 4 file thành `e2_dbp.json` (lệnh dưới) |
| `yuan1103/qvs-e2-dbp-b2` | `dbp_b2.json` | như trên |
| `anderson1202/qvs-e2-dbp-b3` | `dbp_b3.json` | như trên |
| `dinhthinh/qvs-e2-dbp-b4` | `dbp_b4.json` | như trên |
| `nhatlong1103/qvs-msm-enc-corpus-0` … `hieuho669/qvs-msm-enc-corpus-4` (owner theo thứ tự nhatlong1103, yuan1103, anderson1202, dinhthinh, hieuho669) | `msm_corpus_{k}.npy` (200000×384 f32), `msm_corpus_{k}_ids.txt` | `kaggle/collect_msm.py` |
| `huuhien95/qvs-msm-enc-queries-0` | `msm_queries_0.npy`, `msm_queries_0_ids.txt` | **phải tải lại**: bản đã tải chỉ nằm trên đĩa container cũ |

Gộp và xem E2 DBpedia (mỗi file là list dict: data, B, method, seed, mse, mse_top, pred, ratio, r10, r100, r10_rerank100, nzero_dims, maxbits, sec; log cuối `ALL_DONE` là xong):
```bash
python - <<'EOF'
import json, glob, collections, statistics as st
rows = sum([json.load(open(f)) for f in sorted(glob.glob("out/dbp_b*.json"))], [])
json.dump(rows, open("e2_dbp.json", "w"), indent=1)
g = collections.defaultdict(list)
for r in rows: g[(r["B"], r["method"])].append(r)
for (B, m), xs in sorted(g.items()):
    print(B, f"{m:14s}", "r10=%.3f" % st.mean(x["r10"] for x in xs), "rr100=%.3f" % st.mean(x["r10_rerank100"] for x in xs), "ratio=%.2f" % st.mean(x["ratio"] for x in xs))
EOF
```
Kiểm H3: `joint_qaware` so với `pca_recon` (SAQ-like) phải chênh trong ±0.5 điểm recall@10, không thua quá 1 điểm. Lưu `e2_dbp.json` vào `/mnt/project-files/vector-search/` (nếu cùng project) và `experiments/vector_search/results/`.

MSMARCO: tải 5 shard + query vào một thư mục, **sửa đường dẫn `src`/`dst` ở đầu `collect_msm.py`** (đang trỏ `/home/user/kk/msm_out`, `/home/user/kup/msm` của container cũ), chạy để ghép 1M×384, chia query (permutation seed 2026: 10K test, 100K learn), tính GT top-100 IP → upload public `nhatlong1103/msmarco-e5small-1m-gt` → tạo kernel E2 bằng `python kaggle/build.py '<cfg>' run.py` với cfg như DBpedia nhưng `base=base.1M.fbin` (sửa đường dẫn `/home/user/qvs/...` trong `build.py` thành `experiments/vector_search/qvs/...`), push với `kernel-metadata.json` như trong `pushed/push_dbp_b*` (đổi id, dataset_sources).

**Hướng C:** slug = `<owner>/cq-<tên job>` (tên job viết thường, ký tự lạ thành `-`, tối đa 50 ký tự), owner theo cột `owner` trong `jobs_w*.json`. Output mỗi kernel: `summary.json` (E2 có PPL), `layers.jsonl`, `arrays_L*.npz`, `DONE`. Cách nhanh nhất:
```bash
cd experiments/direction_c
export KG_huyenco=... KG_loinguyentran=... KG_Mucnokieu=... KG_Mxuanquy=...   # tên biến theo cột account
python launch.py status jobs_w4.json
python launch.py pull jobs_w1.json; python launch.py pull jobs_w2.json; python launch.py pull jobs_w3.json; python launch.py pull jobs_w4.json
python analyze.py          # đọc results/<job>/ → results/report.md (E1, E3, E4, bảng PPL E2)
```
Thư mục `results/` thô chưa có trong nhánh (nằm ở container của thread C), nên cần pull lại đủ cả 4 đợt thì `analyze.py` mới sinh lại toàn bộ báo cáo. Job `account: null` trong `jobs_w4.json` là job chưa đẩy, không có output.

Lưu ý vận hành: vòng lặp nền trong cloud container chết khi turn kết thúc → dùng lịch đánh thức (send_later) để đẩy job hàng đợi và pull kết quả, không dùng sleep/poll trong turn. `pgrep -f "python X"` trong `bash -c` tự khớp chính nó, đừng dùng làm vòng chờ.

---

## 5. Dataset Kaggle public

| Dataset | Nội dung | Trạng thái |
|---|---|---|
| [`nhatlong1103/yandex-t2i-1m-subset-gt`](https://www.kaggle.com/datasets/nhatlong1103/yandex-t2i-1m-subset-gt) | Yandex Text-to-Image: 1M base (200 chiều), query test 10K, learn 100K, GT (CC BY 4.0) | Public |
| [`nhatlong1103/dbpedia-openai1536-split-gt`](https://www.kaggle.com/datasets/nhatlong1103/dbpedia-openai1536-split-gt) | DBpedia OpenAI text-embedding-3-large 1536: 890K base, 100K learn query, 10K test query, GT | Public |
| `nhatlong1103/msmarco-e5small-1m-gt` | MSMARCO 1M passage + query (e5-small-v2, 384 chiều), split test 10K / learn 100K seed 2026, GT top-100 IP | **Chưa tạo** — làm sau khi encode xong |
| [`nhatlong1103/cq-ptq-tokens`](https://www.kaggle.com/datasets/nhatlong1103/cq-ptq-tokens) | Token WikiText-2 test, C4 calib 128×2048 seed 0, C4 val 256×2048 cho tokenizer Qwen3 và Llama-3 (`tokens_qwen3.npz`, `tokens_llama3.npz`) + `cq.py` | Public |

Định dạng vector: `.fbin` (int32 n, int32 d, rồi float32 row-major), GT `.npy` int32 top-100.

---

## 6. Code trong nhánh này

```
experiments/
  vector_search/            ← hướng B
    qvs/core.py             Encoder (lượng tử vô hướng + clip Gaussian, estimator IP), random_orthogonal, eig_desc,
                            allocate_bits (waterfilling), second_moment, predicted_mse, recall_at, read_fbin
    qvs/methods.py          build(method,…): rand, pca_recon, pca_qaware, iso_identity, iso_whiten, iso_geomean,
                            joint_qaware, leanvec_ood_projection (tự cài)
    tests/test_core.py      unit test (pytest)
    run_e1.py, run_e1b.py   E1/E1b trên T2I (chạy local cloud)
    kaggle/                 build.py (ghép core+methods+runner_tail thành script kernel), runner_tail.py (E2 runner),
                            enc_kernel.py (encode MSMARCO e5-small-v2), prep_dbp.py (tải DBpedia parquet),
                            collect_msm.py (ghép shard MSMARCO + GT)
    results/                E1_ket_qua_T2I.md, e1_t2i.json, e1b_t2i.json
  direction_c/              ← hướng C
    cq.py                   GPTQ fp64 (khớp IST-DASLab 1e-10), RTN, phổ SIC/KLT, R_crit, Tiered GPTQ, E1/E2/E3/E4
    test_cq.py              17 unit test
    launch.py               build/push/status/pull kernel Kaggle; token qua env KG_<account>
    analyze.py              sinh report.md
    jobs_w1..w4.json        danh sách job từng đợt (account/owner/tham số)
    report.md               bảng kết quả tự sinh (E1 3 model, E3, E4, E2 một phần)
    report_e1_e3_partial.md báo cáo E1/E3 sớm
    HANDOFF_C.md            handoff riêng của thread C
```

Bản gốc đang được các thread cập nhật nằm ở thư mục dự án dùng chung `/mnt/project-files/vector-search/` và `/mnt/project-files/direction-c/`. **Đường dẫn trong `kaggle/build.py`, `collect_msm.py` là đường dẫn cloud container cũ** (`/home/user/qvs`, `/home/user/kk/...`), phải sửa khi chạy lại.

Cách chạy nhanh:
```bash
# B: test
cd experiments/vector_search && python -m pytest -q tests
# B: tạo script kernel E2 từ cấu hình
python kaggle/build.py '{"tag":"dbp-b2","base":"base.fbin","test":"query.test.10K.fbin","learn":"query.learn.100K.fbin","gt":"gt.ip.top100.query10K.npy","bits":[2],"methods":["rand","pca_recon","iso_whiten","iso_geomean","joint_qaware"],"seeds":[0,1]}' run.py
# C: test và đẩy job (token chỉ qua env)
cd experiments/direction_c && python -m pytest -q test_cq.py
KG_huyenco=... python launch.py push jobs_w4.json <tên job>
python launch.py status jobs_w3.json ; python launch.py pull jobs_w3.json
```
Phụ thuộc: numpy, faiss-cpu (B); torch, transformers (C). Kiểm lúc tạo nhánh (container không có faiss/torch): B 10/11 test đạt, test còn lại chỉ thiếu faiss; C chưa chạy được ở đây (thread C báo 17/17 đạt trên môi trường có torch).
(Tên file trong cấu hình E2 phải khớp tên file thật trong dataset Kaggle; kiểm lại trước khi chạy.)

---

## 7. Tài liệu & nguồn khác

- Báo cáo (Claude Docs): chọn đề tài https://claude.ai/artifact/CqvavwyP74RB7faVkeqfDu · kế hoạch B https://claude.ai/artifact/DWDC9DfTaqiN3s1Km4vkhN · novelty A/B/C https://claude.ai/artifact/Cgo8txBpTy186AsoXmi1d8
- Lý thuyết nền hướng C trong repo: `docs/03_deep_dives/A_tiered_waterfilling.md`.
- Kinh nghiệm chạy Kaggle từ dự án trước: `hmm_experience/`.
- Các thread trong project (nếu mở lại cùng project): "Lập kế hoạch thí nghiệm CPU cho đề tài" (B, đang chạy), "Giải thích vách 2 bit qua hao hụt lưới lượng tử" (C, đang chạy), "Mở rộng GPTQ sang lượng tử hoá nhiều layer" (A, đã đóng), "Kiểm tra novelty" (đã xong).

---

## 8. Việc cần làm tiếp (theo thứ tự ưu tiên)

### Ngay (hôm nay 10/12, sau ~11:00 UTC)
1. **B:** pull 4 kernel `qvs-e2-dbp-b1..b4` → bảng recall@10 / rerank / ratio cho DBpedia; kiểm **H3** (query-aware chênh SAQ-like trong ±0.5 điểm, không thua > 1 điểm).
2. **B:** pull 5 shard encode MSMARCO → chạy `collect_msm.py` (ghép, assert shape 1M×384, split test/learn seed 2026, GT top-100) → upload `nhatlong1103/msmarco-e5small-1m-gt` (public) → chạy E2 MSMARCO (kiểm **H2** lần 2).
3. **C:** pull E2/E4 đang chạy; đẩy 7 job hàng đợi `jobs_w4.json` khi có phiên trống; xác nhận/giải thích GPTQ b4 > RTN b4 (đối chứng Llama + PPL C4).

### Sau đó
4. **B:** so với **code SAQ gốc** (kiểm có repo công khai không) và **LeanVec-OOD** cài chặt; thêm baseline TurboQuant, DASHQuant, ASH, PQ/OPQ/ScaNN theo kế hoạch.
5. **B:** E3 (cận sai số, H4), E4 (số query mẫu, H5), E5 QPS IVF bằng C++ SIMD, E6 ablation; 5 seed + bootstrap CI; thêm dataset (LAION/WebVid CLIP, GIST1M, DEEP1M).
6. **B:** viết định lý (thống nhất RaBitQ/SAQ/whitening/Sphering; trung bình hình học; waterfilling; cận theo khối); đọc 2610.24890.
7. **B:** viết hypothesis card H1–H5 vào `state/hypotheses/` theo template repo (đang thiếu).
8. **C:** quyết định giữ hay đóng C sau khi có PPL của MSE-clip/LUT (thread C đánh giá c_Q nhiều khả năng chỉ đủ cho phân tích / negative result). Nếu đóng: viết báo cáo kết quả âm, trả 4 tài khoản cho B — **cần Long chọn**.

### Câu hỏi đang mở cho Long
- Giữ hay đóng hướng C sau khi có PPL (chưa hỏi chính thức, chờ số).
- Có chạy thêm dataset/baseline tốn CPU lớn (E5 QPS C++, LAION) không.

---

## 9. Gợi ý prompt mở đầu cho khung chat mới

> Đọc `HANDOFF_WORK.md` và `HANDOFF_RESEARCH.md` trên nhánh `research/query-aware-vector-quant` của repo lhaochen118-ship-it/Quantization-AI-, cùng memory dự án. Hướng chính là B (query-aware transform cho RaBitQ/TurboQuant). Tiếp tục từ mục 8 "Việc cần làm tiếp". Token Kaggle tôi sẽ dán lại trong chat; không lưu token vào đâu.
