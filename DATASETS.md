# Kaggle datasets tái sử dụng (PUBLIC)

Danh mục do `kaggle_ops/publish_dataset.py` tự ghi. **Đọc trước khi tính lại bất cứ thứ gì.** Quy tắc: `quy_tac_toi_uu/06_DATASET_TAI_SU_DUNG.md`.

| Dataset | Tiêu đề | sha256[:16] | Số file | Ngày | Nội dung |
|---|---|---|---|---|---|
| `nhatlong1103/msmarco-e5small-1m` | MSMARCO e5-small 1M passages + GT | f3a4b3d6a48daa32 | 8 | 2026-12-10 | 1M MSMARCO passages, e5-small-v2 384-d, learn 100K / test 10K queries, exact IP top-100 GT (kaggle/assemble_msm.py). Duplicate copy also at yuan1103/msmarco-e5small-1m. |
| `nhatlong1103/deep1m-ip-gt` | Deep-1M 96-d + exact IP GT | 9154b823c4456391 | 5 | 2026-12-10 | Deep1B subset: 1M base, 100K learn, 10K public queries, exact IP top-100 GT (experiments/vector_search/kaggle/assemble_deep.py) |
| `nhatlong1103/hotpotqa-bge-1m` | HotpotQA bge-small 1M + exact IP GT | cb0b5b54e09c138e | 8 | 2026-12-11 | BeIR HotpotQA, bge-small-en-v1.5 (CLS, query instruction), first 1M corpus docs, 91k learn / 6852 test queries, exact IP top-100 GT (experiments/vector_search/kaggle/encode_beir.py + assemble_beir.py) |
| `nhatlong1103/qsa-perquery-npz` | QSA per-query recall arrays (npz) | c45130bbd600e386 | 255 | 2026-12-13 | Per-query recall arrays from Kaggle wave w1r (rounds 1-4): AA20 (5 seeds x 5 datasets + dbp), V20, core_*, btq_*. Used for paired / seed-pooled bootstrap CIs in research_plan/RESULTS_R3.md and RESULTS_R4.md. MANIFEST.csv maps file -> session. |
