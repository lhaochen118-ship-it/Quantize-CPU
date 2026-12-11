# Round-3 implementation brief (shared by the five family helpers)

Repo: /home/user/Quantize-CPU. Run every command FROM THE REPO ROOT as `python -m experiments.vector_search.sa_runs.directions ...`
(data.py puts `experiments/vector_search` on sys.path so `qvs` imports). Outputs go to $JOB_OUT (set it to your scratch dir).
Four other helpers smoke-test at the same time on this machine: prefix every run with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`
and never run more than one smoke process at a time.
Spec of your 20 directions: `research_plan/DIRECTIONS_R3.md` (your family's section, incl. its "keep criterion").
Read first: `CLAUDE.md`, `quy_tac_toi_uu/00_QUY_TAC_VANG.md`, `experience_faults/experiences_code.md` (Q1–Q21).

## What you write
ONE new file `experiments/vector_search/sa_runs/dirs_<x>.py` (x = your family letter, lower case). Do NOT edit any
other repo file (directions.py, dirs_*.py of other families, qvs/*, baselines.py, data.py, make_jobs.py). If a shared
helper is missing, copy it into your file. Do not git commit / push; the coordinator does that.
Module docstring: family title + what it tests. Each direction: `@D("V01", "one-line title")` on `def v01(C):`.
Import pattern (see dirs_r.py): `from .directions import D`, `from qvs.sa import topk, recall_rows, gather_scores, ...`,
`from .dirs_g import subctx` (subctx builds a Ctx over new X/Qc/Qv/Qt, exact GT recomputed),
`from .dirs_m import CTiers`, `from .baselines import AVQPQ, OPQ, eta_of`.

## Ctx API (experiments/vector_search/sa_runs/directions.py; read it)
C.X (n,d f32 items), C.Qc (learn = calibration; use C.Qc[:90000]), C.Qv (1000 val queries = learn[90k:91k]),
C.Qt (test queries, 2000), C.Qall = concat(Qv,Qt), C.nv, C.gt/C.gv (exact top-100 of Qt/Qv), C.mu, C.Sx, C.Sq,
C.ex -> (Iex, Vex) exact top-300 for Qt[:nana], C.enc(method, B, kappa) -> encoder (methods in qvs/sa.py build_any:
e.g. "iso", "rand", "pca_qaware", "joint_qaware"), e.encode(X) -> Yh, e.qmap(Q), e.muf, e.bits,
C.eval_enc(e) -> (metrics, Yh), C.evaluate(I) for top-L indices over Qall (L>=100), C.eval_scores(score_block),
C.topk_generic, C.sigma_b(e, Yh), C.row(**kw) records one result row.
Metrics: r10_val, r10, r100, r1, r10_rerank100.

## Hard rules (each is a fault we already made — do not repeat)
1. Protocol is fixed: choose every knob on Q_val (r10_val), report on Q_test. Never select on Q_test. Label anything
   that touches Q_test as an oracle (`oracle=True`).
2. Row keys `n, d, seed, data, tag` are reserved by C.row (Q14). Use e.g. `nitems`, `dim`.
3. numpy / scipy only; no sklearn, faiss, torch (Q15).
4. Any lookup indexed by bits must clamp to the table (0..8 bits); greedy loops need caps (Q16).
5. Variants of a code change exactly one factor; keep the bit allocation `e.bits` unless the direction is about it (Q18).
6. `recall_rows(found, gt, k)` truncates `found` to k columns. For "true top-k inside a list of L" use an explicit
   per-query intersection (`hits_in` in dirs_n.py) (Q19).
7. Memory-equal comparisons: every arm records `bits_total` per item INCLUDING side info (32 bits per stored float,
   codebooks amortised), and compared arms get the same calibration freedom (Q20).
8. Do not mutate shared classes; read optional attributes with getattr (Q21).
9. Cost: on the full data (t2i n=1M d=200; dbp n=300k d=1536; msm n≈1M d=384; deep n=1M d=96) one direction must
   finish in ≤ ~4 h on 4 CPU cores and ≤ ~24 GB RAM. Chunk anything n×n or n×d×d. If a direction would be heavier,
   subsample (record it in the row) or reduce the grid. Log progress with C.row per arm (rows are dumped as they come).
10. A baseline must be faithful: when a direction compares to PQ/OPQ/AVQ, use baselines.py and the same bytes per item.

## Smoke test (required, report the outcome)
From the repo's usual working dir, for EVERY one of your 20 directions:
  `python -m experiments.vector_search.sa_runs.directions --data synth:d=200,n=20000,mtest=500 --dir <ID> --seed 0`
  and once on a large-d synth (e.g. `synth:d=768,n=10000,mtest=300`) to catch d-dependent bugs,
  and on real data: `SA_DATA=/tmp/claude-0/s/186534442298/scratchpad/dataroot ... --data deep --nitems 50000 --ntest 500`.
(Check data.py for the exact synth syntax; outputs go to $JOB_OUT, set it to a scratch dir
under /tmp/claude-0/s/186534442298/scratchpad/r3smoke_<x>.) Every run must exit rc=0 and the numbers must be
sane (recall in [0,1], the uniform/joint reference reproduces known order of magnitude, a faithful PQ at 1 byte/item
is worse than the 8-bit joint code, etc.). Record wall time per direction at smoke size and give a rough full-data
estimate (scale by n and d) for each.

## Report back (short)
- file written, 20 IDs with one line each on what was implemented and any deviation from the spec (and why);
- smoke table: ID, rc, secs synth, secs deep50k, est. full minutes per dataset, one sanity number;
- anything you could not implement honestly (say so; do not fake a direction).
