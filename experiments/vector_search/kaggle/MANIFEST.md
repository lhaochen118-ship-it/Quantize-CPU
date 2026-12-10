# Kaggle jobs hướng B (không chứa token)

Kernel đã push (run.py + kernel-metadata.json nguyên bản: kaggle/pushed/<dir>/):

| Kernel id | Việc | Output trong /kaggle/working | dataset_sources | internet |
|---|---|---|---|---|
| nhatlong1103/qvs-msm-enc-corpus-0 | e5-small-v2 encode BeIR/msmarco corpus hàng 0–199,999 | msm_corpus_0.npy (200000×384 f32, L2-norm), msm_corpus_0_ids.txt | không (tải parquet từ HF) | bật |
| yuan1103/qvs-msm-enc-corpus-1 | hàng 200,000–399,999 | msm_corpus_1.npy, msm_corpus_1_ids.txt | không | bật |
| anderson1202/qvs-msm-enc-corpus-2 | hàng 400,000–599,999 | msm_corpus_2.npy, _ids.txt | không | bật |
| dinhthinh/qvs-msm-enc-corpus-3 | hàng 600,000–799,999 | msm_corpus_3.npy, _ids.txt | không | bật |
| hieuho669/qvs-msm-enc-corpus-4 | hàng 800,000–999,999 | msm_corpus_4.npy, _ids.txt | không | bật |
| huuhien95/qvs-msm-enc-queries-0 | toàn bộ 509,962 query ("query: " prefix) — XONG, đã tải về | msm_queries_0.npy, msm_queries_0_ids.txt | không | bật |
| nhatlong1103/qvs-e2-dbp-b1 | E2 DBpedia, B=1 | dbp_b1.json | nhatlong1103/dbpedia-openai1536-split-gt | bật (pip faiss-cpu) |
| yuan1103/qvs-e2-dbp-b2 | B=2 | dbp_b2.json | như trên | bật |
| anderson1202/qvs-e2-dbp-b3 | B=3 | dbp_b3.json | như trên | bật |
| dinhthinh/qvs-e2-dbp-b4 | B=4 | dbp_b4.json | như trên | bật |

Cfg E2 DBpedia (giống nhau, chỉ khác bits): base=base.890K.fbin, test=query.test.10K.fbin, learn=query.learn.100K.fbin,
gt=gt.ip.top100.query10K.npy, methods=[rand, pca_recon, pca_qaware, joint_qaware, iso_identity, iso_whiten, iso_geomean], seeds=[0,1].
Mỗi dòng JSON: data, B, method, seed, mse, mse_top, pred, ratio, r10, r100, r10_rerank100, nzero_dims, maxbits, sec.
dbp-b* là version 3 (v1 lỗi thiếu faiss, v2 lỗi int32 overflow khi đọc file >2 GB, đã sửa trong qvs/core.py + test).

Tải output: `KAGGLE_API_TOKEN=<token của owner> kaggle kernels output <owner>/<slug> -p <dir>`
- MSMARCO → /home/user/kk/msm_out/, rồi chạy kaggle/collect_msm.py (ghép 5 shard theo thứ tự 0..4, chia query bằng permutation seed 2026: 10K test, 100K learn; tính GT top-100 IP; ghi ra /home/user/kup/msm/) → upload public nhatlong1103/msmarco-e5small-1m-gt → push E2 MSMARCO bằng kaggle/build.py (cfg như DBpedia, đổi base=base.1M.fbin).
- DBpedia E2 json → gộp vào /mnt/project-files/vector-search/e2_dbp.json (chưa có, kernel đang chạy).
Ghép kernel E2: `python build.py '<cfg json>' run.py` (nối qvs/core.py + qvs/methods.py + runner_tail.py).
