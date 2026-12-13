# Chuyển giao vận hành: mọi việc đang chạy, tiến độ, cách tiếp tục (11/12/2026 ~01:30 UTC)

> **Trạng thái hiện tại (13/12/2026 ~09:30 UTC):** đã chạy xong cả 4 vòng (100 hướng mỗi vòng); kết quả ở `research_plan/RESULTS_R1.md` … `RESULTS_R4.md`, tóm tắt vòng 4 ở `research_plan/HANDOFF_RESEARCH.md` §11. Vòng lặp **TẠM DỪNG** chờ người dùng chọn bước tiếp (đề xuất: HANDOFF_RESEARCH §11.5). Không còn phiên Kaggle nào chạy; orchestrator đã dừng (wave w1r kết thúc, ORCH_EXIT 0); tác vụ tự khởi động lại mỗi giờ đã tắt. Mảng npz theo query: dataset `nhatlong1103/qsa-perquery-npz`.


Tài liệu này dành cho một phiên chat mới chưa từng thấy dự án. Đọc kèm:
- `research_plan/HANDOFF_RESEARCH.md`: giả thuyết, suy luận, findings, hướng phát triển.
- `CLAUDE.md`: quy tắc repo, bắt buộc.

Mọi đường dẫn trong file này là tương đối với gốc repo, trừ khi ghi rõ là scratchpad (`$SP`).

---

## 0. Tóm tắt một màn hình

| Hạng mục | Trạng thái |
|---|---|
| Wave 1 (core_sweep / btq / rhom: kiểm định giả thuyết lõi) | Xong. Tổng hợp ở `research_plan/results_data/wave1_aggregate.json` |
| Vòng 1: 100 hướng A–J × {t2i, dbp 300k} | **Xong 160/160** (B02 dbp về 11/12). Báo cáo: `research_plan/RESULTS_R1.md`. Mọi mục MISSING đã có addendum (B03, H05 dbp, J09 t2i được viết bổ sung 11/12) |
| Vòng 2: 100 hướng K–U × {t2i, dbp 300k, msm} | **Xong 300/300.** Báo cáo: `research_plan/RESULTS_R2.md` (có mục giải quyết điểm đáng ngờ) |
| Vòng 3: 100 hướng V–Z (code) | Đủ 5 file `experiments/vector_search/sa_runs/dirs_{v,w,x,y,z}.py`. X đã review và sửa. W đã review, **chưa sửa xong**. V, Y, Z **chưa review**, smoke cục bộ chưa hoàn tất |
| Vòng 3: smoke Kaggle (t2i, dbp, 50k item; 200 job / 40 phiên, note `d3smoke`, sid 756–795) | 35/40 phiên collected (11/12 ~03:20), 5 đang chạy, chưa có rc≠0. Tổng hợp tạm (175 job): `research_plan/results_data/r3smoke.{json,md}` |
| Vòng 3: wave đầy đủ (t2i, dbp, msm, deep, hpq) | Họ **X đã chèn** (100 job, note `d3x`, sid 796–895; lúc 03:20 có 48 running, 30 pushed, 22 planned). V/W/Y/Z chờ review rồi chèn (§12). Builder: `directions_wave3(est, datasets)` gọi từ Python (script `ins_x.py`) |
| Vòng 4 | Chưa thiết kế. Ưu tiên ở `HANDOFF_RESEARCH.md` §7 |
| Dataset mới | `nhatlong1103/deep1m-ip-gt` và `nhatlong1103/hotpotqa-bge-1m`: cả hai PUBLIC, đã đăng ký trong `data.py` (`deep`, `hpq`) |

Yêu cầu thường trực của người dùng (giữ nguyên):
- Chạy **4 vòng × 100 hướng**. Mỗi vòng gồm: tự đánh giá → nghĩ ≥100 hướng chọn lọc ở mức NeurIPS → chạy hết. Sau vòng 4 thì **tạm dừng và báo cáo**.
- Tự chạy, không hỏi.
- CPU Kaggle miễn phí. Acc nào lỗi thì sửa rồi chạy lại. Phiên nào xong thì đẩy phiên mới ngay để không để slot trống.
- Acc `mxuanquy` và `yeshenhi`: cấm từ 10/12, **người dùng cho dùng lại từ 12/12/2026** (đã thêm vào CPU vòng 4).
- Mọi thứ được phép public, kể cả dataset. Người dùng ưu tiên tốc độ ra kết quả.
- Những lỗi đã mắc tuyệt đối không lặp lại (xem `experience_faults/`).
- Quy tắc trung thực: không bịa, không tuyên bố tính mới chưa kiểm chứng, không cherry-pick, báo cáo cả âm tính, không đổi giao thức đánh giá.

---

## 1. Bí mật và tài khoản: KHÔNG có trong repo, phiên mới phải xin lại

- Token Kaggle (`KGAT_…`) của 20 tài khoản nằm ở `$SP/secrets/accounts.tsv`, định dạng `username<TAB>token`, chmod 600. File này chỉ có trong scratchpad của phiên cũ, **không commit**.
  - Phiên mới phải xin người dùng dán lại token, ghi vào `$SP/secrets/accounts.tsv` của phiên mới.
  - Không bao giờ in, log hay commit token.
- Tài khoản đang dùng (18): yuan1103, anderson1202, dinhthinh, hieuho669, huuhien95, nguyenhoa99, nguynduylm, quynhle07, quynhtran35, synchan5704, bichthuy93, nhatlong1103, huyenco, loinguyentran, mucnokieu, phuongnehe, phatle1578, duylnng.
  - mxuanquy, yeshenhi: bị cấm 10/12, được dùng lại từ 12/12/2026.
  - Mỗi tài khoản có 5 slot phiên CPU, tức tối đa ~90 phiên song song. Thực tế bị giới hạn bởi "Maximum batch CPU session count".
- `huyenco`, `loinguyentran`, `mucnokieu` thường xuyên báo "Maximum batch" do có kernel ngoài wave. Orchestrator tự thử lại sau 5 phút (`FULL_RETRY_S`).
- Token HuggingFace người dùng cấp nằm ở `$SP/secrets/hf_token`. Chưa dùng; nếu cần, xin lại.
- Mọi lệnh Kaggle đi qua `$SP/kag.sh <acc> <kaggle args…>` (cần `export SP=…`). Nội dung script: đọc token theo acc rồi `KAGGLE_API_TOKEN=… timeout 120 kaggle "$@"`. Tạo lại y như vậy trong phiên mới. Bản gốc có trong `kaggle_ops/kag.sh` nếu repo có.
- Trước mỗi commit, chạy `git grep -nE "KGAT_[A-Za-z0-9]{8,}|hf_[A-Za-z0-9]{30,}"`; kết quả phải rỗng.
  - Lưu ý: `git grep` không tìm thấy gì thì thoát mã 1, nên đừng nối nó bằng `&&` trước `git commit`.

---

## 2. Orchestrator Kaggle: cách hoạt động, state, khởi động lại

- **Code:** `kaggle_ops/` (README ở `kaggle_ops/README.md`), gồm `orchestrate.py`, `plan.py`, `costs.py`, `cpu_runner/build_cpu.py`, `publish_dataset.py`.
- **Chỉ một orchestrator duy nhất.** State nằm trong một file: `$SP/w1/orch/state_w1r.json`.
  - Bản sao lúc chuyển giao: `kaggle_ops/state/handoff_w1r/state_w1r.json`, kèm `plan_real.json` và `observed.jsonl` (thời gian/RAM thực đo, dùng cho mô hình chi phí).
- **Mỗi session** trong state có các khoá: `sources` (`ds:<owner>/<slug>`), `pin`, `lanes`, `jobs[{cmd, ipar, est_min, key, par_fraction}]`, `est_min`, `account`, `acc`, `sid`, `status` (planned / pushed / running / collected / failed), `attempts`, `note`, `slug` (`qsa-cpu-w1r-<sid>`).
  - Tuỳ chọn: `internet: True`, dùng cho job cần tải model.
- **Code được đóng gói từ working tree lúc push.** Sửa code rồi thì các phiên push sau sẽ dùng code mới.
- **Lệnh khởi động** (resume từ state; chạy từ gốc repo):
  ```bash
  export SP=<scratchpad>
  setsid nohup bash -c "KAGGLE_OPS_OBSERVED=$SP/w1/observed.jsonl python3 -m kaggle_ops.orchestrate $SP/w1/plan_real.json $SP/w1/orch --wave w1r --kag $SP/kag.sh --prefix qsa --code kaggle_ops,experiments --scratch $SP/w1/k --max-polls-per-min 12 >> $SP/w1/orch.log 2>&1; echo ORCH_EXIT \$? >> $SP/w1/orch.log" >/dev/null 2>&1 < /dev/null &
  ```
  - Sau khi khởi động, đợi 1–2 phút, `tail` log và phải thấy dòng `resume …` rồi `push`/`done`.
  - Kiểm tra tiến trình bằng `pgrep -af kaggle_ops.orchestrate`.
- **Chèn phiên mới:**
  1. Dừng orchestrator (`pkill -f kaggle_ops.orchestrate`, chỉ tiến trình mình đã khởi động).
  2. Backup state.
  3. Thêm session với `status="planned", attempts=0, acc=None, account=None`. Thiếu `acc` thì orchestrator chết với `KeyError`.
  4. Ghi atomic (tmp rồi `os.replace`).
  5. Khởi động lại.

  Mẫu: `kaggle_ops/state/handoff_w1r/scripts/ins_smoke.py`. Ưu tiên phân bổ: orchestrator đẩy phiên `est_min` lớn trước.
- **Output** tải về `$SP/w1/k/cpu/out_qsa-cpu-w1r-<sid>/jobs/<NN>/out/…`. Mỗi job direction ghi `dir_<ID>_<data>_s<seed>[_n<items>].json` (+ `.npz`). Log phiên có dòng `job N '<cmd>' rc=R W min peak G GB`.
- **Monitor** (dùng `tail -F`, không dùng `tail -f`):
  ```bash
  tail -n 0 -F $SP/w1/orch.log | grep -E --line-buffered "rc != 0|FAILED|ORCH_EXIT|Traceback|OOM|collect failed|error|/0 jobs" | grep -v --line-buffered "Maximum batch\|429 Client Error\|push "
  ```
- **Container hoặc worker khởi động lại** làm chết mọi tiến trình nền; đã xảy ra 2 lần trong phiên trước. Sau mỗi lần: kiểm tra `pgrep`, khởi động lại orchestrator, re-arm monitor.
- **Test giả lập** trước khi commit code điều phối: `kaggle_ops/README.md`, mục Test (`test_sched` phải ra "SCHED TESTS PASSED").
- **Checklist trước mỗi wave:** `quy_tac_toi_uu/07_CHECKLIST_TRUOC_MOI_WAVE.md`.
  - Smoke trên dữ liệu thật, gồm cả dataset có d lớn nhất (dbp, d=1536).
  - Ước lượng thời gian lấy từ smoke.
  - Chỉ một orchestrator, `--max-polls-per-min 12`.
  - Test đã pass, grep token đã sạch, giao thức cố định.

### Lịch sử phân bổ sid (state có 796 session, sid 0–795)

| sid | Note | Nội dung |
|---|---|---|
| 0–~161 | wave 1 + smoke | Đã collected |
| ~162–451 | `d1` | 160 job vòng 1 + smoke. Còn sid 303 (B02 dbp) đang chạy |
| 452–738 | `d2` | 287 phiên vòng 2, tất cả collected |
| 739 | `rerun_a09` | Collected |
| 740–748, 755 | `rerun_fix` | Chạy lại các hướng vòng 2 đã sửa (S04 dbp/msm, R02 dbp, L06 dbp, R06 dbp, S05 dbp, Q03 t2i, U09 t2i, R07 t2i, P07 dbp). Đã collected; khi tổng hợp, bản mới nhất được giữ |
| 750–754 | `enc_hotpotqa` | Mã hoá corpus HotpotQA, 5 shard × 200k, bge-small, `internet=True`. Collected |
| 756–795 | `d3smoke` | Smoke vòng 3, 5 job mỗi phiên. 32 collected, 8 running: V01/V11/V16 trên dbp và t2i, Y01 dbp, Z01 dbp |

---

## 3. Dataset (tất cả trên Kaggle; KHÔNG tính lại, chỉ import, xem `DATASETS.md`)

| Khoá `data.py` | Kaggle | n × d | Ghi chú |
|---|---|---|---|
| t2i | `nhatlong1103/yandex-t2i-1m-subset-gt` | 1M × 200 | Cross-modal (text→image). Lợi ích tier lớn nhất ở đây |
| dbp | `nhatlong1103/dbpedia-openai1536-split-gt` | dùng 300k × 1536 (`--nitems 300000`) | d lớn nhất; bão hoà |
| msm | `nhatlong1103/msmarco-e5small-1m` | 1M × 384 | Có sàn lỗi do clip Gauss |
| deep | `nhatlong1103/deep1m-ip-gt` | 1M × 96 | Query cùng phân phối với item. Dựng bằng `experiments/vector_search/kaggle/assemble_deep.py` |
| hpq | `nhatlong1103/hotpotqa-bge-1m` | 1M × 384 | BeIR HotpotQA, bge-small-en-v1.5 (CLS + instruction cho query); 91k learn / 6852 test; cos(mean q, mean x) = 0,896. Dựng bằng `kaggle/encode_beir.py` + `assemble_beir.py` |

- MS Turing (Azure) trả 409 nên đã bỏ.
- Bản local cho smoke: `SA_DATA=$SP/dataroot` (symlink tới `$SP/pub/<slug>`). Phiên mới nếu cần thì tải lại bằng `kaggle datasets download`.
- Giao thức cố định: Q_cal = learn[:90k], Q_val = learn[90k:91k], Q_test = test[:2000]. Chọn mọi tham số trên Q_val (`r10_val`), báo cáo trên Q_test (`r10`).

---

## 4. Code nghiên cứu: chạy thế nào

- **Thư viện:** `experiments/vector_search/qvs/` (`core.py`, `methods.py`, `sa.py`).
- **Runner các hướng:** `experiments/vector_search/sa_runs/directions.py`.
  - Mỗi hướng là `@D("ID","title")` trong `dirs_<family>.py`.
  - `load_all(families)` chỉ import họ của job, nên một họ hỏng không làm hỏng wave khác.
- **Chạy một hướng**, từ gốc repo:
  ```bash
  python -m experiments.vector_search.sa_runs.directions --data <t2i|dbp|msm|deep|hpq|synth:...> --dir <ID> --seed 0 [--nitems N] [--ntest M]
  ```
  - Biến môi trường: `JOB_OUT` (thư mục output), `SA_DATA` (dữ liệu).
  - Smoke cục bộ: `OMP_NUM_THREADS=2`, ví dụ `--data synth:d=200,n=20000,mtest=500`.
- **Sinh job:** `python experiments/vector_search/sa_runs/make_jobs.py <w1|d1smoke|d1|d2smoke|d2|d3smoke|d3>`. `ROUNDS = {1: "ABCDEFGHIJ", 2: "KLMNPQRSTU", 3: "VWXYZ"}`; `R3_DATA = (t2i, dbp, msm, deep, hpq)`.
  - `directions_wave3(est)` nhận dict `(did, data) -> (est_min, mem_gb)`.
  - Mẫu dựng ước lượng từ smoke: `kaggle_ops/state/handoff_w1r/scripts/build_d2.py` (luật: t2i full ≤ max(10+6s, 0,5+20(s−0,3)) × 1,2; dbp ≈ 6× item smoke; msm ≈ 2× t2i).
  - Thu số đo smoke: `scripts/meas.py` (regex trên log phiên). Đổi bộ lọc họ thành `VWXYZ`.
- **Tổng hợp:** `python3 experiments/vector_search/sa_runs/aggregate_dirs.py <root> out.md --json out.json --fams <letters>`. Khi một khoá trùng, file mới nhất thắng (rerun sau khi sửa lỗi ghi đè bản cũ).
- **Baseline trung thực:** `sa_runs/baselines.py`, gồm `AVQPQ` (loss bất đẳng hướng của ScaNN, cập nhật centroid bằng LS đúng loss) và `OPQ` (Procrustes xen kẽ).
- **Brief cho người viết code vòng 3:** `research_plan/R3_IMPLEMENTATION_BRIEF.md` (API Ctx, 10 luật cứng, quy trình smoke).

---

## 5. Kết quả đã lưu trong repo (phiên mới không có scratchpad cũ)

- `research_plan/results_data/r1.json`, `r1.md`: mọi hàng của vòng 1, khoá `DIR|data|seed`.
- `research_plan/results_data/r2.json`, `r2.md`: vòng 2.
- `research_plan/results_data/r3smoke.json`, `r3smoke.md`: smoke vòng 3 trên Kaggle đến lúc chuyển giao (160 job). V/W/Y/Z ở đây chạy bằng code **trước** khi review hoặc sửa.
- `research_plan/results_data/wave1_aggregate.json`: wave 1.
- Output thô (1,7 GB) chỉ nằm ở `$SP/w1/k/cpu` của phiên cũ. Có thể tải lại từ kernel Kaggle (`kaggle kernels output <acc>/qsa-cpu-w1r-<sid>`) khi cần file `.npz` theo từng query.
- Smoke cục bộ của các helper vòng 3 đã chuyển vào `research_plan/results_data/r3_local_smoke/`. Gồm cả `x_fix_deep50k/` (X sau khi sửa review), `x_cost_counts/` (đếm chi phí X) và `w_review_checks/`. Smoke cục bộ vòng 1–2 ở `results_data/local_smoke_r1r2/`.

---

## 6. Việc đang dở: làm theo đúng thứ tự

1. **Khôi phục hạ tầng** trong phiên mới:
   - xin token, tạo `$SP/secrets/accounts.tsv` và `$SP/kag.sh`;
   - copy `kaggle_ops/state/handoff_w1r/{state_w1r.json, plan_real.json, observed.jsonl}` vào `$SP/w1/orch/` và `$SP/w1/`;
   - tạo `$SP/w1/k`;
   - khởi động orchestrator. Nó sẽ poll các phiên đang running (sid 303, 756–779…) và tải output về.

   Lưu ý: output các phiên đã collected không nằm trong `$SP/w1/k` mới. Các bản tổng hợp ở §5 thay thế cho chúng.
2. **Họ W (`dirs_w.py`): sửa theo review**, chưa xong vì helper bị dừng giữa chừng.
   - (HIGH) W19/W20: joint+ có thêm 4 bit hệ số so với joint và PQ, nên không cùng bộ nhớ. Phải:
     - chọn hệ số trên Q_val so với một nhánh joint dùng 4 bit đó cho code;
     - dựng nhánh có hệ số ở (round(B·d)−4)/d bit;
     - với PQ, dùng B sao cho B·d chia hết cho 8, hoặc thêm nhánh joint ở đúng 8·nbytes bit;
     - assert bits_total bằng nhau trong mọi CI.
   - (MED) Thêm nhánh tham chiếu "joint với κ chọn trên val (cùng lưới)" và báo cáo joint+ so với nhánh đó. AVQ T chọn trên val trong {0,1; 0,2; 0,3}.
   - (LOW) W02: tách hàng oracle (κ chọn theo test) thành hàng riêng.
   - (LOW) W04/W01: `rsample` trả chỉ số đã sắp xếp, phải hoán vị trước khi lấy nửa đầu.
   - (LOW) W17: thêm nhánh giữ W và bits, chỉ đổi tâm.
   - (NIT) Sửa docstring W13 (dither seed theo chunk); thêm bits_total cho các hàng ghi chú W19.
   - Kiểm tra xem file đã có một phần sửa chưa (helper dừng lúc đang smoke lại W01/02/04/13/17/19/20). Đọc `git diff` so với commit `d4e7dca`.
3. **Review độc lập V, Y, Z** trước khi chạy full.
   - Mẫu prompt review: xem cách review X/W trong lịch sử, gồm luật Q14–Q24 và mẫu Q22 (tỉ số có mẫu số có thể ≤0).
   - Ưu tiên kiểm: bộ nhớ bằng nhau (V so baseline ở cùng byte, gồm codebook/rotation chia đều); chọn trên val; GT tính lại khi query đổi; `recall_rows` bị cắt; khoá dòng dành riêng; RAM/thời gian ở dbp và 1M.
   - Hoàn tất smoke cục bộ của V/Y/Z: synth d200, synth d768, deep 50k; mỗi hướng phải rc=0.
4. **Khi smoke Kaggle d3smoke xong (40/40):**
   - đo thời gian/RAM bằng `meas.py` (bộ lọc VWXYZ);
   - lập ước lượng full như `build_d2.py` (thêm deep ≈ t2i × d-ratio, hpq ≈ msm);
   - dùng thêm ước lượng của helper. X: nặng nhất là X01 dbp ≈ 117 phút (1 luồng). W: W20 nặng nhất, ~120–140 phút, sát trần 4 giờ trên msm/dbp.
5. **Chèn wave d3 đầy đủ:** 100 hướng × 5 dataset = 500 job.
   - Thứ tự ưu tiên: X (đã sạch) → W (sau sửa) → V/Y/Z (sau review).
   - Có thể chèn X trước để lấp slot.
   - Chạy test_sched, grep token, khởi động lại orchestrator, re-arm monitor.
6. **Khi d3 xong:**
   - tổng hợp (`--fams VWXYZ`);
   - viết `research_plan/RESULTS_R3.md` (cùng định dạng R1/R2, đủ 5 dataset, mỗi hướng một verdict);
   - findings vào `positive_findings/` và `negative_findings/`;
   - lỗi vào `experience_faults/`.
7. **Vòng 4:**
   - tự đánh giá;
   - viết `research_plan/DIRECTIONS_R4.md` (≥100 hướng chọn lọc). Ưu tiên ở `HANDOFF_RESEARCH.md` §7: joint+ so với baseline trung thực ở cùng byte trên 5 dataset; lý thuyết σ∂ được kiểm chứng ngoài mẫu; kernel SIMD + đường recall–QPS với IVF; shrinkage khi query lệch; ước lượng propensity; kênh exact có calibration; nhiều seed;
   - code, smoke, chạy, báo cáo;
   - **sau đó TẠM DỪNG** và báo cáo tổng cho người dùng (theo yêu cầu "4 vòng rồi tạm dừng").
8. ~~Còn lại từ vòng 1~~: **đã xong 11/12.** B02, B03, H05 dbp và J09 t2i đã có addendum trong `RESULTS_R1.md`. Việc mở: J09 t2i cần một run so khớp cấu hình (xem addendum).
9. **Tuỳ chọn:** publish thư mục output thô thành dataset Kaggle public, để lưu bền và không phụ thuộc scratchpad.

---

## 7. Lỗi vận hành đã mắc: không lặp lại

Chi tiết ở `experience_faults/experiences_agent_workflow.md`, `experiences_code.md` (Q1–Q24), `experiences_parallel.md`, `experiences_accounts.md`.

| Lỗi | Hậu quả | Cách tránh |
|---|---|---|
| Bộ lọc monitor không khớp chuỗi lỗi thật | Monitor im lặng khi job lỗi | Bộ lọc phải dùng đúng chuỗi `rc != 0` lấy từ code |
| `tail -f` trên file chưa tồn tại | Monitor thoát ngay | Dùng `tail -F` |
| Phiên chèn tay thiếu khoá `acc` | `KeyError`, orchestrator chết | Thêm `acc=None` |
| Container restart | Mọi tiến trình nền chết | Khởi động lại orchestrator và re-arm monitor |
| Sửa lớp dùng chung (CTiers) mà chỉ smoke vài hướng | P07 hỏng trên Kaggle | Smoke lại MỌI hướng import lớp đó (Q21) |
| Tổng hợp giữ file "đầy đủ hơn" | Che mất bản rerun đã sửa | Giữ file mới nhất (Q24) |
| Tách tập held-out theo số cố định | Tập rỗng khi n nhỏ | Tách theo tỉ lệ (Q23) |
| Tỉ số với mẫu số âm | Đảo verdict | Đặt guard `gain > eps` và cờ `keep_evaluable` (Q22) |
| Nhánh "cùng bộ nhớ" mang thêm float hoặc hệ số | So sánh không công bằng | Ghi `bits_total`, assert bằng nhau (Q20; tái phạm ở W) |
| `recall_rows` cắt danh sách về k | Đo sai recall@L | Dùng `hits_in` (Q19) |
| Biến thể đổi nhiều yếu tố cùng lúc | Không biết yếu tố nào gây hiệu ứng | Chỉ đổi đúng một yếu tố (Q18) |
| `sed` với ký tự `#` | Sinh file rác | Sửa văn bản bằng Python có assert (Q17) |
| Bảng tra theo bit không kẹp chỉ số | IndexError | Kẹp 0..8 (Q16) |
| Dùng sklearn | Hỏng ở môi trường không có | Chỉ numpy/scipy (Q15) |
| Dùng khoá dòng dành riêng `n/d/seed/data/tag` | TypeError | Đặt tên cột khác (Q14) |
| Code helper chưa review mà đẩy full | Có lỗi thật lọt qua (X: 1 lỗi; W: 1 lỗi HIGH) | Mỗi file hướng mới phải qua review độc lập trước wave full |

---

## 8. Git

- Nhánh làm việc: `claude/zealous-meitner-a3a340`. Bản chuyển giao cũng được đẩy lên nhánh đặt theo hướng nghiên cứu: `claude/selection-aware-quantization-mips`.
- Commit: `git add` từng đường dẫn cụ thể; không đưa tên mô hình AI vào repo; grep token trước khi commit.
- Không tạo PR nếu người dùng không yêu cầu.

---

## 9. Ngữ cảnh chỉ có trong hội thoại (không có trong file nào khác)

### 9.1 Dòng thời gian yêu cầu của người dùng (tiếng Việt, theo thứ tự)
1. Brief "NEURIPS BREAKTHROUGH RESEARCH": viết master plan PDF. Luật trung thực bắt buộc: không bịa, không tuyên bố tính mới chưa kiểm chứng, không cherry-pick, báo cáo âm tính, không đổi giao thức đánh giá cho đẹp.
2. "Sau khi làm xong việc của bạn. Hãy merge nó với file pdf này": gộp với PDF V1.0. Đã xong, kết quả là `research_plan/Quantization_CPU_NeurIPS_Breakthrough_Research_Master_Plan.pdf`.
3. Lên pipeline, viết code và chạy tất cả trên Kaggle CPU, song song tối đa, theo quy tắc repo. Người dùng cấp 15 cặp username/token.
4. "acc mxuanquy và yeshenhi ko được sử dụng."
5. "Không cần chờ smoke, đẩy luôn wave thật đi". Hệ quả: các wave sau được phép đẩy song song với smoke. Smoke vẫn phải chạy, và code đã review mới được chạy full.
6. "CPU là miễn phí. Nếu có acc nào gặp lỗi thì cứ sửa rồi chạy lại."
7. Thêm acc BichThuy và nhatlong1103.
8. Hỏi tiến độ; hỏi vì sao còn 108 phiên chờ slot dù mỗi acc có 5 phiên.
9. "1. Tối ưu kế hoạch đi nhé 2. Mỗi khi 1 phiên chạy xong thì đẩy ngay phiên mới vào".
10. "Xong khi chạy xong tất cả thì bạn tự đánh giá kết quả. Đóng vai AI researcher hàng đầu thế giới. Đào sâu vào bản chất và nghĩ ra ít nhất 100 hướng phát triển mới để đạt đến NEURIPS (có chọn lọc, ko spam bừa). Sau đó chạy hết 100 hướng đó. Rồi tạm dừng."
11. "Những lỗi đã mắc phải thì tuyệt đối ko lặp lại và ko phạm lỗi tương tự nữa".
12. "Cập nhật lại là chạy 100 hướng 3 lần … Sau đó lại tiếp tục vòng lặp này thêm 3 lần nữa. Rồi mới tạm dừng. Bạn hãy tự động chạy tiếp đừng hỏi tôi." Cách đã hiểu: tổng 4 vòng × 100 hướng, rồi tạm dừng.
13. "Tôi cho bạn thêm 5 acc nữa. Tổng là 25 CPU commit sessions chạy song song." Trong tin nhắn có phuongnehe, phatle1578, anderson1202, duylnng. Danh sách acc đầy đủ đang dùng ở §1.
14. "Hãy lưu mọi thứ là public, bạn được quyền chuyển thành public dataset. Tôi ko quan tâm bảo mật, chỉ cần bạn chạy ra kết quả nhanh nhất có thể." Kèm một HF token, đang ở `$SP/secrets/hf_token`, chưa dùng.
15. "báo cáo tiến độ" và "báo cáo tiến độ nghiên cứu" (11/12).
16. "đánh giá kết quả đạt được, ý tưởng và khả năng đạt NEURIPS". Câu trả lời đã nằm trong `HANDOFF_RESEARCH.md` §6.
17. Yêu cầu viết hai tài liệu chuyển giao này và đẩy lên nhánh đặt theo hướng nghiên cứu.

### 9.2 Memory của Claude Code cho repo này (đọc được bằng công cụ memory)
- `project_selection_aware_quantization.md`: nhiệm vụ thường trực ở mục 10 phía trên.
- `feedback_kaggle_wave_operations.md`: lấp đủ slot; cấm hai acc; lỗi thì sửa rồi chạy lại; đọc checklist 07 trước mỗi wave; gọi API Kaggle ≤ ~20 lần/phút.

### 9.3 Cách điều phối đã dùng, và bài học về nó
- Mỗi vòng có 5 họ × 20 hướng. Mỗi họ giao cho một helper (subagent). Mỗi helper chỉ viết đúng một file `dirs_<x>.py` theo `R3_IMPLEMENTATION_BRIEF.md`, smoke cục bộ, rồi báo cáo.
- Sau đó một **helper review độc lập** đọc code. Đã bắt được lỗi thật ở X (đảo dấu retention) và W (bộ nhớ không bằng nhau).
- Coordinator sửa, hoặc gửi lại cho helper sửa, rồi smoke lại và commit.
- Helper có thể bị dừng giữa chừng: đã xảy ra do restart container và do giới hạn 5 giờ của API. Khi đó code dở và smoke dở vẫn nằm trên đĩa. Phiên mới phải tự kiểm tra trạng thái từng file (`git diff`, chạy `--list` và smoke).
- Trạng thái helper lúc chuyển giao:
  - V: đang chạy lại smoke d200, rồi d768, deep 50k và một phép thử đường ngân sách bit (budget-path).
  - W: đang smoke lại các hướng đã sửa theo review; chưa xác nhận đã sửa đủ.
  - Y, Z: đang chờ smoke deep 50k.
  - Không helper nào gửi báo cáo cuối, trừ W (trước review) và X.
- Tổng hợp kết quả một vòng cũng giao cho helper: đọc JSON bằng python, không nạp toàn bộ markdown. Coordinator sau đó kiểm các điểm đáng ngờ và viết mục "Resolution".

### 9.4 Chi tiết kỹ thuật dễ mất
- `experiments/vector_search/kaggle/encode_beir.py`:
  - bge-small: CLS pooling, instruction cho query "Represent this sentence for searching relevant passages: ".
  - e5-small: mean pooling, tiền tố "query: " / "passage: ".
  - Văn bản corpus = title + ". " + text. maxlen 192 cho corpus, 64 cho query.
  - Mỗi shard 200k mất ~2,6 giờ trên CPU Kaggle, cần `internet=True` để tải model.
  - Query HotpotQA (97 852) được mã hoá trên container của phiên cũ. File đã được đưa vào dataset Kaggle `hotpotqa-bge-1m` (learn/test).
- `assemble_beir.py`: hoán vị query với seed 2026; 91 000 learn, phần còn lại là test; ground truth chính xác top-100 theo inner product.
- `kaggle_ops/cpu_runner/build_cpu.py` có cờ `--internet`; `orchestrate.py` truyền cờ này khi session có `internet: True`.
- Ước lượng chi phí: đếm số lần encode và số hàng query×item rồi nhân với đơn giá đo theo d (xem `experience_good/experiences_agent_workflow.md`). Cách này tốt hơn scale thời gian smoke, vì smoke chạy khi máy đang tải nặng.
- Container của phiên cũ có 4 lõi và 15 GB RAM. Smoke cục bộ phải dùng `OMP_NUM_THREADS=2` và chạy từng cái một khi nhiều helper chạy cùng lúc.

---

## 10. Bổ sung khi audit: sự thật hạ tầng và tính năng tooling chưa nêu ở trên

### 10.1 Nền tảng Kaggle (nguồn: `positive_findings/`, `negative_findings/findings_kaggle_platform.md`, `quy_tac_toi_uu/00_QUY_TAC_VANG.md`)
- API bị giới hạn **theo IP**, chung cho mọi tiến trình: cổng ≥ 1.5 s giữa hai lệnh, nghỉ 90 s sau 429, gấp đôi mỗi lần bị chặn liên tiếp (tối đa 1800 s). Đây là `api_min_gap_s`, `api_cooldown_s`, `api_cooldown_max_s` trong `kaggle_ops/config.json`. Tháng 10–11 từng bị chặn 30+ phút khi ~2 lệnh/s cộng tải output hàng loạt; bị chặn thì nâng giãn cách lên 15–60 s.
- Kernel **COMPLETE không có nghĩa job thành công**: luôn đọc `rc` trong manifest/log (`job N … rc=R`).
- `kernels output` có thể tải thiếu mà không báo lỗi, và trả 429 khi ~5 000 file: gom output thành ít file lớn, đối chiếu với danh sách job.
- Push version mới **không** dừng version đang chạy; bản cũ vẫn giữ slot. Huỷ phiên bằng SDK `CancelKernelSession` (được cả QUEUED và RUNNING).
- Script kernel ≤ ~1 MiB (1 034 247 B qua; 1 095 372 B → HTTP 400). Payload lớn phải vào dataset.
- Tài khoản B không mount được dataset/kernel **private** của A. `datasets create` mặc định private; `datasets metadata --update isPrivate=false` không có hiệu lực, nên tạo `--public` ngay từ đầu. Kernel PUBLIC thì mọi tài khoản mount output qua `kernel_sources`.
- Upload dataset: dùng hardlink (`cp -al`), không symlink (zip rỗng 22 B); Kaggle tự giải nén `.zip`, bỏ ký tự `+` khỏi tên file; slug < 5 ký tự bị từ chối.
- **Mâu thuẫn cần biết:** quy tắc vàng #10 ghi phiên CPU "không internet", nhưng các phiên `enc_hotpotqa` (sid 750–754) đã chạy với `internet: True` (§2, §9.4). Mặc định vẫn coi là không có internet; chỉ bật cờ khi job thật sự cần tải model.

### 10.2 CPU và song song (nguồn: `findings_CPU_parallel.md`, quy tắc vàng #10–17)
- Phiên CPU Kaggle: 4 vCPU, ~30 GB RAM, ≤ 12 h (lập kế hoạch ≤ 11 h), 5 phiên/tài khoản.
- Song song bằng **tiến trình**, không bằng luồng BLAS: 4 tiến trình 64.7 s so với tuần tự 203 s (giống hệt từng bit); 4 luồng BLAS 199.5 s so với 1 luồng 203 s. Công thức: `làn × ipar = vCPU`, `OMP/OPENBLAS/MKL_NUM_THREADS = vCPU // (làn × ipar)`.
- Hai job lớn chung phiên 30 GB → OOM rc −9. Worker fork bị OOM kill làm `multiprocessing.Pool` treo vĩnh viễn (13 phiên treo > 9 h); dùng `kaggle_ops/par.py::pmap` (phát hiện worker chết).
- Mô hình chi phí từng ước thấp 2× (học wall-time song song như tuần tự) và 4× (job mới). Ghi kết quả chính trước, checkpoint.
- Planner (LPT + phiên solo cho job dài + lấp slot) so với round-robin: 126.4 phút / 122 phiên / 14 tài khoản → 65.5 phút / 39 phiên / 4 tài khoản.
- Straggler > 2 × trung vị: nhân bản job đó sang tài khoản khác, bản xong trước thắng.

### 10.3 Tooling `kaggle_ops/` chưa nêu (nguồn: `kaggle_ops/README.md`, `config.json`)
- `config.json`: `cpu_priority` (thứ tự lấp đầy, 18 acc), `excluded` (rỗng từ 12/12/2026; trước đó mxuanquy, yeshenhi), `cpu_slots` 5, `plan_eps` 0.0 (= makespan nhỏ nhất, người dùng chốt 10/12), `dataset_owners` [nhatlong1103, yuan1103], `code_dirs` [kaggle_ops, experiments]. Các khoá GPU (`gpu_*`, `t4_only`, `no_rules`) là di sản, repo này không dùng.
- Theo `_cpu_priority_note`, **ngoài** huyenco/loinguyentran/mucnokieu (kernel `cq-*`), ba acc phuongnehe/phatle1578/duylnng cũng chạy kernel khác (`qlab-*`) nên được xếp cuối và có thể báo "Maximum batch".
- Định dạng job JSONL: `{"cmd", "sources", "pin", "key", "est_min", "mem_gb", "par_fraction", "after": []}`. `pin` ghim job vào một tài khoản (cần khi dữ liệu private); `after` cho phụ thuộc giữa job.
- `costs.py`: thứ tự ưu tiên ước lượng = số đo `observed.jsonl` > `est_min` của job > trung vị module > mặc định.
- `publish_dataset.py`: đăng dataset **public** dưới `nhatlong1103` (bận thì `yuan1103`), tự ghi `DATASETS.md`; luôn chạy `--dry-run` trước. Dùng chung cổng API với orchestrator.
- `collect.sh`: tải output và merge idempotent (hook `MERGE_CMD`).
- Test không gọi Kaggle: `test_par.py`, `test_sched.py` (2–3 phút), `test_publish_dataset.py`.
- `plan.py --l4` và phiên `l4` vẫn có trong code nhưng không dùng (repo chỉ CPU).

### 10.4 `DATASETS.md` không đầy đủ
- `DATASETS.md` chỉ liệt kê msm, deep, hpq. Hai dataset chính **t2i** (`nhatlong1103/yandex-t2i-1m-subset-gt`) và **dbp** (`nhatlong1103/dbpedia-openai1536-split-gt`) chỉ có ở §3 và `sa_runs/data.py`.
- msm: learn 100K / test 10K query; có bản sao ở `yuan1103/msmarco-e5small-1m`. deep: 100K learn / 10K query công khai.

### 10.5 Trạng thái smoke vòng 3 trong repo
- `r3smoke.json` có 160/200 job. 40 job thiếu ứng với 8 phiên đang chạy lúc chuyển giao: V01–V05 và V11–V20 (cả t2i và dbp), Y01–Y05 dbp, Z01–Z05 dbp. Sau khi orchestrator collect, chạy lại `aggregate_dirs.py --fams VWXYZ` để có đủ 200. Tóm tắt số theo họ: `HANDOFF_RESEARCH.md` §4.4.

---

## 11. Bổ sung audit lần 3: rút từ transcript phiên coordinator và smoke cục bộ vòng 3

Nguồn: `[TR hh:mm]` = bản ghi hội thoại phiên coordinator (giờ UTC, 10–11/12/2026; đã lọc bỏ token và email). `[R3L]` = `research_plan/results_data/r3_local_smoke/`.

### 11.1 Trạng thái code họ W khác với §6 mục 2

- Commit `d4e7dca` ghi "W memory-equality fixes pending". Nhưng `dirs_w.py` ở commit đó **đã có** các bản sửa theo review:
  - joint+ dùng code `T − 4` bit, nên `bits_total = T` (dòng ~251, `code_bits=float(T - 4)`);
  - có nhánh `"joint (kappa on Q_val)"` (dòng ~745, ~818);
  - AVQ có `avq_T` chọn trên val (dòng ~796–801);
  - có nhánh W17 `"centre only (W, bits, clip of the default joint)"` (dòng ~711);
  - `rsample` hoán vị trước khi lấy mẫu (dòng ~42).
- Số chạy bằng bản này nằm ở `[R3L] w_out_*c.json` (deep 50k: joint+ code_bits 92, bits_total 96 ở B=1).
- Helper W dừng ở bước "Lint is clean. Re-smoking …" do chạm giới hạn 5 giờ [TR 00:22], nên **chưa có review lại**.
- Vì vậy §6 mục 2 nên đọc là: **review lại bản sửa và smoke lại**, không phải viết lại từ đầu. Vẫn phải kiểm các mục LOW/NIT (hàng oracle W02, docstring W13, bits_total ở các hàng ghi chú W19).
- `[R3L] w_out_msm50k.json` và `w_out_deep50k.json` (không có hậu tố `c`) là code trước sửa: joint+ có +4 bit.

### 11.2 `[R3L]` cần commit

- Thư mục `research_plan/results_data/r3_local_smoke/` đang untracked lúc audit lần 3. HANDOFF_RESEARCH §9 trích nó.
- Commit bằng `git add research_plan/results_data/r3_local_smoke/`, sau khi đã `grep -rn KGAT_`.

### 11.3 Chi phí đã đo (dùng khi lập plan; nguồn [TR])

| Việc | Thời gian | RAM đỉnh | Nguồn |
|---|---|---|---|
| Smoke thật: core t2i / core dbp 200k / BTQ t2i 200k / R_hom | 8.9 / 5.4 / 15.3 / 6.7 phút | 5.65 / 8.4 / 2.4 / 2.9 GB | [TR 15:42] |
| w1r core dbp (1 job, 4 luồng) | ~36 phút (ước lượng trước đó 153 phút) | 15.4 GB | [TR 16:26] |
| Smoke vòng 1 (t2i 50k, mỗi hướng) | 0.3–17 phút (B03 17, H02 11) | 0.5–1.8 GB | [TR 18:31] |
| Smoke vòng 2 (50k, chậm nhất) | M07 dbp 23.4; L07 dbp 20.0; K07 dbp 18.7; P07 dbp 15.8; M01 msm 9.8 phút | ≤ 6.86 GB | [TR 19:59] |
| Mã hoá HotpotQA (bge-small) | ~2.6 giờ mỗi shard 200k | n/a | §9.4 |

**Công thức ước lượng đã dùng:**
- Vòng 1: t2i_full = 0.5 + 20 × (smoke_wall − 0.3) phút; dbp = 1.5 × t2i; RAM t2i 6 GB, dbp 10 GB [TR 18:31].
- Vòng 2: `kaggle_ops.plan` cho 287 phiên, makespan ước 297 phút, tổng ước 29 888 phút-phiên [TR 21:23]. Thực tế, vòng 2 đang chạy lúc 20:25 và đã đủ 300/300 job khi helper tổng hợp báo cáo lúc 23:58, tức khoảng 3,5 giờ hoặc ít hơn [TR 20:25, 23:58].

**Ước lượng RAM của review W** (số học, chưa đo):
- joint_plus giữ 5–6 bản n×d float32: ~11 GB ở dbp 300k×1536, ~9 GB ở msm;
- W20 là hướng nặng nhất, ~2–3 giờ ở msm/t2i;
- OPQ bị bỏ khi nb > 384, AVQ khi nb > 64, nên dbp B ≥ 3 không có so sánh với PQ [TR 23:56].

**Ước lượng của review X:** RAM đỉnh ở dbp ~6 GB cho mã, cộng ~2.5 GB cho bước top-k tạm thời; X01 dbp ~1.7 giờ một luồng [TR 23:02].

### 11.4 Lỗi vận hành bổ sung (chưa có ở §7 và §10)

- **Monitor bỏ sót lỗi.** Bộ lọc `rc=[1-9]` không khớp dòng báo lỗi thật. Bộ lọc dùng sau đó:

  ```
  tail -n 0 -F $SP/w1/orch.log | grep -E --line-buffered "rc != 0|FAILED|ORCH_EXIT|Traceback|OOM|collect failed|error" | grep -v --line-buffered "Maximum batch\|429 Client Error"
  ```

  Mỗi Monitor hết hạn sau 30 phút; phải re-arm [TR 21:23].
- **`git grep KGAT_` thoát mã 1 khi không tìm thấy gì.** Nếu nối bằng `&&` với `git commit`, commit sẽ bị bỏ qua. Coordinator từng tưởng commit bị mất, nhưng thực ra commit vẫn có trên nhánh [TR 01:20]. Dùng `! git grep -q KGAT_ && git commit …`.
- **Tải output thiếu file do rate limit.** `cpu_manifest.json` bị thiếu khi tải `w1r-021` giữa lúc bị giới hạn tốc độ. Orchestrator tự tải lại. Lỗi này khớp với mục "tải output có thể thiếu file mà không báo" ở §10 [TR 16:27].
- **Container khởi động lại 2 lần, và orchestrator chết theo** (không phải lỗi code). Chạy lại bằng lệnh `setsid nohup …` ở §2; orchestrator tiếp tục từ state, không đẩy trùng [TR 01:16].
- **Kernel cũ không truy cập được.** Hai kernel `qvs-msm-enc-corpus-0` và `qvs-e2-dbp-b1` của nhatlong1103 trả "Permission kernels.get denied" khi chưa có token của nhatlong1103. Shard 0 msm đã được mã hoá lại thành `huyenco/qvs-msm-enc-corpus-0b` [TR 15:13].
- **Test hỏng sẵn.** `experiments/vector_search/tests/test_core.py` không import được `qvs`. Lỗi này có từ trước và không liên quan. Test cần chạy là `sa_runs/tests/test_sa.py` (8 test) và `kaggle_ops/tests/test_sched.py` [TR 21:23].
- **Kiểm GT MSMARCO.** Đã đối chiếu brute force, đúng 100/100 trên các query 0, 17 và 9999 [TR 18:31].

### 11.5 Bảo mật

Người dùng đã dán token Kaggle và HF trực tiếp vào chat (nhiều lần, kể cả các acc thêm sau). Coordinator đã khuyên **đổi các token này khi xong việc** [TR 16:01, 17:10]. Phiên mới nên nhắc lại khuyến nghị này khi xin token.

---

## 12. Cập nhật cuối (11/12/2026 ~03:05 UTC)
- **Vòng 1 xong 160/160.** B02 dbp đã về; addendum trong `RESULTS_R1.md`.
- **Orchestrator đã chết lần 3** (khoảng 01:36 UTC, phát hiện lúc 02:59). Đã khởi động lại và thêm **`kaggle_ops/watchdog.sh`** (đang chạy, kiểm mỗi 120 s).
  - Phiên mới phải: chạy watchdog sau khi khởi động orchestrator; `pkill -f kaggle_ops/watchdog.sh` trước khi sửa state; kiểm `pgrep -af kaggle_ops` ở đầu mỗi lượt (bài học TONG_HOP G1–G3).
- **Đã chèn wave full của họ X:** 100 job (20 hướng × t2i, dbp 300k, msm, deep, hpq), note `d3x`, sid 796–895, một job mỗi phiên, est = 1,3 × ước lượng đếm của helper + 5 phút. Script: `kaggle_ops/state/handoff_w1r/scripts/ins_x.py`.
  - Họ W, V, Y, Z vẫn chờ review và sửa trước khi chèn full (§6).
- Smoke vòng 3: 175 job đã về (`results_data/r3smoke.*`). Kết quả mới đáng chú ý là V01 t2i, ở `positive_findings/findings_research.md`.
- Bản chụp state trong `kaggle_ops/state/handoff_w1r/` đã làm mới, có cả các phiên `d3x`.
- **Khi khung chat mới tiếp quản:** dừng watchdog VÀ orchestrator ở phiên cũ trước (nếu phiên cũ còn sống), rồi mới chạy ở phiên mới. Chỉ được một orchestrator trên cùng một state.

## 13. Kiểm tra đối chiếu máy móc (11/12/2026 ~03:30 UTC)
- Công cụ mới: `python3 kaggle_ops/audit_knowledge.py --sp $SP --transcript <jsonl>`. Nó đối chiếu tài liệu đã tải, các mục MISSING, kết quả trong scratchpad và các dòng lỗi trong transcript với repo. **Chạy trước khi trả lời "không còn sót"**.
- Lần chạy này tìm ra và đã xử lý:
  - 21 bài arXiv chưa ghi: nay ở `research_plan/LITERATURE_SCAN.md`. **2110.08919 là prior art trực tiếp, phải đọc toàn văn.**
  - B03, H05 dbp, J09 t2i: addendum `RESULTS_R1.md` và findings.
  - Kết quả local chưa lưu: `r3_local_smoke/x_fix_deep50k`, `x_cost_counts`, `w_review_checks`, `local_smoke_r1r2/`.
  - Bảng trạng thái §0 bị cũ: đã sửa.
  - Lỗi chưa ghi: Q25–Q28, TONG_HOP G4–G5.
  - CLI dùng `sys.argv` (vi phạm quy tắc argparse): `aggregate_dirs.py`, `aggregate.py`, `make_jobs.py` đã sửa. Còn `experiments/direction_c/launch.py` và các script chạy trong kernel (`kaggle/assemble_*.py`, `build.py`; được gọi tự động, không phải CLI cho người).
- Sau khi xử lý, lần chạy lại script không còn MISSING nào ở các mục (1)–(3).

## 14. Lấp slot (11/12/2026 ~04:30 UTC)
- Lúc này hàng đợi đã cạn (0 planned/pushed, 13 running) trong khi V/W/Y/Z chưa review xong. Đã chèn **họ X seed 1** (100 job, note `d3x1`, sid 896–995, script `scripts/ins_x1.py`), dùng code X đã review. Mục đích là có seed thứ hai cho mọi số liệu vòng 3 (trước đây mọi kết quả chỉ có seed 0, một điểm yếu đã ghi).
- Thứ tự đã làm: dừng watchdog, dừng orchestrator, chèn, rồi khởi động lại cả hai (G3).
- Việc tiếp theo không đổi: review V/Y/Z, review lại W, rồi chèn wave full từng họ ngay khi sạch.
- 11/12 ~05:00 UTC: seed 1 đã đẩy hết lên Kaggle, các review vẫn chưa xong, nên chèn tiếp **X seed 2** (100 job, note `d3x2`, sid 996–1095, `scripts/ins_x2.py`). Họ X giờ có đủ 3 seed trên 5 dataset.

## 15. DỪNG THEO YÊU CẦU NGƯỜI DÙNG (11/12/2026 ~05:50 UTC, "dừng chạy hết")
- Đã dừng: orchestrator, watchdog, monitor và 4 agent review (V, W, Y, Z).
- State lúc dừng: 883 collected, 77 running, 6 pushed, 33 planned (X seed 2 chưa đẩy).
- **Các phiên đang chạy trên Kaggle** (77 + 6) vẫn chạy tiếp đến khi xong, vì không có lệnh huỷ. Output nằm trên kernel. Khi chạy lại, orchestrator resume sẽ tự collect.
- **Sửa dở của các agent review** trong `dirs_{v,w,y,z}.py` (khoảng +107/−41 dòng) đã commit dưới nhãn WIP. **Chưa review xong và chưa smoke xong.** Phải review lại trước khi chèn wave full.
- Để chạy tiếp: khởi động orchestrator bằng lệnh ở §2, rồi chạy `kaggle_ops/watchdog.sh`.

## 16. Chạy lại theo yêu cầu (11/12/2026 ~06:30 UTC)
- Thêm 3 tài khoản lelynhan, linhmai24 và thanhnhan2007 (tên thật trên Kaggle của "Thanhnhan") vào `accounts.tsv` và vào `state["accounts"]`. Orchestrator chỉ dùng danh sách tài khoản lưu trong state, nên tài khoản mới phải được thêm vào đó.
- **Họ Y review xong: READY.** Các sửa dở trong `dirs_y.py` (commit aa8b0c6) đã được kiểm tra đúng cả 9 mục. Smoke: d=96 đủ 20/20 rc=0; d=200 có 12/20 xác nhận, phần còn lại dừng vì hết giờ chứ không phải lỗi.
  - Rủi ro: các hướng có OPQ/AVQ (Y01–Y04, Y20) chạy rất lâu. Một luồng ở d=200 tốn OPQ ~230 s và AVQ ~120 s mỗi code.
  - Ghi nhận khoa học: luật σ_b không tham số dự đoán recall họ PQ cao hơn thực tế khoảng 0,2 ở d=200.
- Đã chèn **wave full Y**: 100 job, note `d3y`, sid 1096–1195, script `scripts/ins_y.py`. Ước lượng thời gian = 1,3 × giây smoke Kaggle × (n_full/50k) + 5, chặn trong [15, 600] phút.
- V, W, Z đang review lại.
- **Họ Z review xong: READY.** Không có sửa mới; các sửa dở trong aa8b0c6 đúng.
  - Điểm LUT khớp tích vô hướng tham chiếu (sai số tương đối ≤4e-6).
  - Đo thời gian công bằng giữa các arm.
  - RAM tối đa khoảng 9 GB trên dbp.
  - Rủi ro thời gian: Z08 (GEMM one-hot) và Z01/Z02 (quét theo nprobe) có thể chạy hàng giờ.
  - Smoke Kaggle của dbp Z01–Z05 chưa về.
- Đã chèn **wave full Z**: 100 job, note `d3z`, sid 1196–1295, script `scripts/ins_z.py`. Ước lượng thời gian rơi về mức sàn 15 phút vì các dòng smoke của Z không có trường `secs`; ước lượng chỉ ảnh hưởng thứ tự xếp lịch.
- **Họ V review xong: READY.** Smoke ở d=96 và d=200 đều chạy được 20/20.
  - Sửa quan trọng (aa8b0c6, đã kiểm): iso trước đây không tính 32 bit chuẩn (norm) cho mỗi item, và chỉ được dùng κ=1. **Mọi số V iso/joint cũ không so sánh được với wave mới.** Kết quả smoke V01 t2i trong positive findings là code trước khi sửa; chờ số mới.
  - Hàng iso trùng rabitq ở V06 là đúng theo thiết kế: ở B=1, mã dấu với hệ số unbiased chính là RaBitQ.
- Đã chèn **wave full V**: 100 job, note `d3v`, script `scripts/ins_v.py`.
- **Họ W review lại xong: READY.**
  - Kiểm chứng sửa HIGH: joint+ giờ cùng `bits_total` với các arm khác (W19 B=1: 196+4 = 200 bit).
  - Kiểm chứng các sửa nhỏ: W02 đã gắn nhãn oracle, lấy mẫu ngẫu nhiên, W09/W10 có assert, W17 giữ scale bằng nhau.
  - Sửa mới: thêm cột `verdict` và `r10_ratio_a_over_b`, assert không NaN trong `contrast_rows`.
  - Smoke: d=200 và d=96 chạy được 20/20.
  - Lưu ý: dbp ở B cao vượt trần số sub-space của OPQ/AVQ, nên B đó không có hàng so sánh baseline. W20 chạy chậm.
- Đã chèn **wave full W**: 100 job, note `d3w`, script `scripts/ins_w.py`. **Vòng 3 đã vào hàng đợi đủ cả 5 họ.**
- 11/12: hàng đợi cạn (Y, X xong; Z/V/W đang chạy), nên chèn **W seed 1 và V seed 1** (200 job, note `d3w1`, `d3v1`, scripts `ins_w1.py`, `ins_v1.py`). Mục đích: có seed thứ hai cho các so sánh then chốt với baseline.
- 11/12: thêm 4 tài khoản CPU (vhonghoavin, vohoanghoavien, elisevo, seeksnap) vào `accounts.tsv` và `state["accounts"]`, nâng tổng lên 25. Người dùng gửi 5 token; hai token cùng thuộc vohoanghoavien. Tên tài khoản được xác định bằng `kernels list --mine` của từng token.
- 11/12 ~12:50 UTC: nhả vhonghoavin, elisevo và seeksnap cho người dùng (bỏ khỏi `state["accounts"]`, còn 22 tài khoản). Các phiên đang chạy trên 3 tài khoản này được chạy xong. Container khởi động lại lần nữa làm orchestrator và watchdog dừng; đã chạy lại, scratchpad vẫn còn nguyên.

## 17. Vòng 4 (12/12/2026)
- Code: `dirs_aa.py` … `dirs_ae.py` (100 hướng, `DIRECTIONS_R4.md`), review độc lập xong cả 5 họ (sửa: AD13 equal-time, AA đệm 0 cuối PQ/AVQ → chia không đệm, AB thang ngân sách AVQ).
- Smoke Kaggle 50k (deep, dbp): `ins_smoke4.py`, ghi chú `d4smoke`, mọi job rc=0.
- Wave đầy đủ: `ins_wave4.py` (ước lượng từ `observed.jsonl`), ghi chú `d4<họ><seed>`. Đã xếp: AC/AD/AE/AB seed 0, AA seed 0–4; AB14–16 chỉ chạy trên deep (dữ liệu tổng hợp, giống nhau mọi dataset). Tổng ~3600 phiên-giờ trên 21 tài khoản.
- Rủi ro ngân sách 9–12 h: AD07/AD20 (1M), AA14/AA17/AA01 (dbp), AB02/AB05/AB19 (dbp). Nếu fail vì hết giờ: tách theo B.
- Lỗi chung chưa sửa: `dirs_w.pq_baselines` đệm 0 (W20 ở B=1.5/3 không trích); `dirs_w.joint_plus` rsample seed cố định 1.
- Tài khoản: đã nhả vhonghoavin, elisevo, seeksnap, vohoanghoavien (user lấy lại CPU+GPU). Còn 21.
- Tác vụ lên lịch "Resume round 4 after limit" (3 giờ/lần) tự chạy lại orchestrator khi container khởi động lại.

### 12/12/2026: tài khoản thêm cho vòng 4
- Thêm vào `st["accounts"]`: mxuanquy, yeshenhi, domanh704, longayay, nhungnguyen0204, nguyennhatlongus, nguyenvo102, luongsosad. Tổng 29 tài khoản.
- Có token nhưng **chưa dùng**: nguyenptnz, congducdinh. Theo người dùng, CPU trên hai tài khoản này kẹt hàng đợi, chưa chạy được lần nào.
- 20 job dbp (AA02, AA06, AA09, AA14 × 5 seed) đổi sang `--nitems 100000` theo yêu cầu người dùng: smoke 50k của chúng đã chạy hơn 6 giờ.
- Sau đó: nguyenptnz chạy được và được giữ lại. congducdinh kẹt QUEUED nên bị bỏ ra (còn 30 tài khoản).
- Người dùng đồng ý bỏ 133 job, đặt trạng thái `dropped` (đã thêm vào `TERMINAL` của orchestrator):
  - W seed 2 (70 job);
  - seed 1–4 của AA06, AA09, AA14, AA18, AA19 (48 job);
  - seed 2–4 của AA12, AA13 (15 job).
- Lý do: chạy thêm seed không thêm thông tin, hoặc vòng 3 đã có kết luận. Muốn đưa lại thì đổi `dropped` thành `planned` (theo G3).
- 12/12 khoảng 11:15 UTC: người dùng cho dùng **CPU** của 4 tài khoản "Hoa Viên" (vhonghoavin, elisevo, seeksnap, vohoanghoavien) vì giới hạn "chỉ thứ 6" chỉ áp dụng cho GPU. Token vohoanghoavien đã thay bằng token mới. Tổng 59 tài khoản. Có 11 tài khoản bị giới hạn 1 phiên CPU qua `cpu_slot_caps.json`, xem `experience_faults/experiences_accounts.md`.
- 12/12 13:35 UTC: người dùng yêu cầu xong trước 7:00 sáng 13/12 giờ VN (00:00 UTC). Giữ đúng **21 tài khoản gốc** (`st["accounts"][:21]`) và trả 39 tài khoản (38 thêm hôm nay + congducdinh). Tài khoản đã trả không nhận job mới; job đang chạy trên đó vẫn được thu kết quả. Đã xoá 8 phiên kẹt QUEUED và kernel `qsa-probe-a`.
- 12/12 15:50 UTC: trả thêm 9 tài khoản (dinhthinh, huuhien95, nguyenhoa99, quynhle07, nhatlong1103, huyenco, loinguyentran, mucnokieu, phuongnehe); giữ 12. Dataset nguồn nằm trên nhatlong1103 nên không được xoá.

## 18. Vận hành vòng 4, 12–13/12/2026 (bổ sung đầy đủ)

### 18.1 Diễn biến
| Giờ UTC | Việc |
|---|---|
| 12/12 ~03:10 | Container khởi động lại, bộ điều phối dừng; chạy lại. |
| ~03:50 | 13 smoke AA trên dbp 50k vẫn RUNNING sau 2,9–3 giờ (không treo). Thêm `after` để 25 job dbp đầy đủ của AA01/02/06/09/14 chờ smoke tương ứng. AA01 smoke xong ngay nên seed 2 lọt qua. |
| ~06:50 | 4 smoke dbp (AA02/06/09/14) chạy 6 giờ chưa xong. Người dùng: đổi 20 job dbp đó sang `--nitems 100000`, không chờ smoke. |
| ~07:05 | Người dùng cho dùng lại mxuanquy, yeshenhi (`config.json` → `excluded` rỗng). |
| ~07:30 | Thêm 6 tài khoản (domanh704, longayay, nhungnguyen0204, nguyennhatlongus, nguyenvo102, luongsosad), rồi nguyenptnz và congducdinh. |
| ~09:30 | congducdinh kẹt QUEUED; rút về. Người dùng đồng ý bỏ 133 job (trạng thái `dropped`). |
| ~10:00 | Thí nghiệm `qsa-probe-a/b` trên congducdinh: cả kernel "hello" cũng QUEUED, nên lỗi nằm ở tài khoản. Thêm 7 tài khoản (trnthm12, duykhangh, thnhnhtmonster, longnguyen999, mandeotv, nguynkhctriu, hung200504), rồi 10 tài khoản (quandeptraivodich, nhatnammai, vuxxuv, thnliu, caotienminh1, nguyenmanh0404, hai1108, namhunhh, duckzuykobip, caohuyen74). |
| ~10:40 | Thêm 7 tài khoản chỉ CPU (nhannguyen24, nhtgiangc, dangnguyenngoc, internswe, nhtnguyn1234, anhho99, bundau123) và tn7012 (khoá kiểu cũ). 11 tài khoản chạy được 0–1 phiên, nên thêm `cpu_slot_caps.json` và rút 40 phiên thừa về hàng đợi. |
| ~11:15 | 4 tài khoản Hoa Viên dùng CPU (GPU chỉ thứ Sáu). Đỉnh: 59 tài khoản. |
| ~13:35 | Người dùng cần xong trước 7:00 sáng 13/12 giờ VN. Giữ 21, trả 39 (danh sách và token đã gửi trong chat). |
| ~15:50 | Trả thêm 9, giữ 12: yuan1103, anderson1202, hieuho669, nguynduylm, quynhtran35, synchan5704, bichthuy93, phatle1578, duylnng, lelynhan, linhmai24, thanhnhan2007. |
| 15:53–20:47 | **Bộ điều phối chết gần 5 giờ** (container khởi động lại, tác vụ lên lịch 18:09 không tới vì tiến trình phiên cũng khởi động lại). Hạn 7:00 bị lỡ: phiên vòng 4 cuối thu về 13/12 05:12 UTC (12:12 giờ VN), trễ ≈5 giờ 12 phút, gần đúng bằng thời gian bộ điều phối chết. |
| 21:09, 00:09, 01:30, 02:09, 03:09 | Container khởi động lại liên tục, mỗi lần đều phải chạy lại. Tác vụ "Resume round 4 after limit" đổi từ 3 giờ/lần sang **mỗi giờ** (cron `9 * * * *`). |
| 13/12 03:10 | Còn 101 planned, 58 đang chạy/vừa đẩy, 2693 collected. |

### 18.2 Việc còn treo (**đã xử lý hết ngày 13/12**, xem §19)
- ~~Tác vụ tổng hợp lúc **05:00 UTC 13/12** (`trig_013EwiggjbW4KG8pShZAkyUa`)~~ → dời 07:15 (`trig_01EGBLuibckYz7AhwRsL35oh`), rồi làm sớm lúc 06:10 khi wave xong; tác vụ 07:15 đã xoá. Các bước (đều XONG):
  - tổng hợp kết quả vòng 4 vào `results_data/r4.*` (kiểm `--fams` với họ hai chữ cái: `aggregate_dirs.py` dùng `m.group(1).rstrip("0123456789") not in fams`, nên phải truyền danh sách hoặc sửa để nhận "AA,AB,…");
  - viết `RESULTS_R4.md` và cập nhật findings;
  - đọc 2601.09985 (FaTRQ);
  - DỪNG vòng lặp 4 vòng, báo cáo người dùng.
  - Các mốc 20:45 và 01:30 đã bị dời vì còn quá nhiều job.
- Sau khi xong: tắt hoặc xoá tác vụ `trig_01XYoEFQCsgTAwDAQZUGHApA` (khi người dùng đồng ý). **XONG: người dùng đồng ý, đã tắt (enabled=false) 13/12.**
- 8 job dbp 100k (AA02/06/09/14 seed 0 và 1…) có thể chạm giới hạn 12 giờ. Nếu fail thì chạy lại ở 50k và ghi rõ. **Kết quả (13/12):** không job nào fail; xem §19.

### 18.3 Trạng thái tài khoản (13/12; từ 06:10 UTC cả 12 tài khoản giữ lại cũng không còn job)
- Đang dùng: 12 tài khoản ở trên.
- Đã trả, không nhận job mới (job đang chạy vẫn được thu): 47 tài khoản còn lại. Token nằm trong `$SP/secrets/accounts.tsv`; danh sách trả lại nằm ở `$SP/released_2026-12-12.tsv`.
- `$SP/w1/orch/cpu_slot_caps.json` = 1 cho 11 tài khoản kẹt hoặc giới hạn (quandeptraivodich, nhatnammai, vuxxuv, nhannguyen24, nhtgiangc, dangnguyenngoc, internswe, nhtnguyn1234, anhho99, bundau123, tn7012). Các tài khoản này hiện đã nằm ngoài danh sách.
- `kaggle_ops/kag.sh`: token không bắt đầu bằng `KGAT_` thì được dùng như khoá kiểu cũ (KAGGLE_USERNAME/KAGGLE_KEY).
- Dataset nguồn nằm trên `nhatlong1103` (và các tài khoản trong DATASETS.md): không được xoá hay đặt về riêng tư.

### 18.4 Số đo dùng để lập lịch
- Thời gian thật / ước lượng (`ins_wave4.py`: `1.3*wall*f+5`, chặn [15, 540]) trên các job vòng 4 đã xong:
  - trung vị 0.36, có trọng số 0.35;
  - theo nhóm ước lượng: <100 phút → 0.28, 100–500 phút → 0.21–0.28, ≥500 phút → 0.37.
  - Kết luận: hệ số `f` (dbp×6, msm/hpq×40…) quá bảo thủ khoảng 3×.
- Job có ước lượng bị chặn ở 540 phút chạy thật 384–453 phút.
- **Không** dùng hệ số hiệu chỉnh của job đã xong để đoán giờ xong của job *đang chạy*: cách đó cho kết quả "đã xong" sai. Dùng cận trên `t_push + min(est, 720)`.
- Smoke dbp 50k của AA: AA11 6, AA03 8, AA04 14, AA05 27, AA10 31, AA16 83, AA07 81, AA15 132, AA13 135, AA12 140, AA01 153, AA17 153, AA18 155, AA08 160, AA20 176 phút; AA02/06/09/14 > 6 giờ.
- Tỉ lệ thời gian dbp 300k / 50k (vòng 1–3, 97 hướng): thường 1–3×, tối đa 6,3× (V10). Job nặng (>50 phút smoke): 0,8–2,8×.
- Tổng hợp tạm thời 13/12 04:04 UTC (1058 job) đã được thay bằng tổng hợp cuối `research_plan/results_data/r4.{json,md}.gz` (13/12 06:10 UTC, 1174 job). Kết quả test và review cục bộ vòng 4: `research_plan/results_data/r4_local_smoke/`.

## 19. Kết thúc vòng 4 (13/12/2026 06:10 UTC)
- Wave w1r xong: 2852 collected, 2 failed (`qsa-cpu-w1r-756-r1` và `-759-r1`: smoke vòng 3, note `d3smoke`, V01–V05 và V16–V20 trên dbp 50k, hỏng sau 2 lần thử; kết quả full của V đã có nên không cần chạy lại; không thuộc vòng 4), 133 dropped có chủ đích. Đủ 825/825 khoá full của vòng 4.
- Tổng hợp: `aggregate_dirs.py $SP/w1/k research_plan/results_data/r4.md --json r4.json --fams AAABACADAE` rồi gzip. r4.json còn chứa khoá vòng 1 sót (A01–E10) và 200 khoá smoke; RESULTS_R4 loại chúng ra.
- Báo cáo: `research_plan/RESULTS_R4.md`. Kết luận chính đưa vào `positive_findings/` và `negative_findings/findings_research.md`.
- FaTRQ (2601.09985) đã đọc: rủi ro novelty thấp (`LITERATURE_SCAN.md`).
- Vòng lặp 4 vòng TẠM DỪNG theo kế hoạch, chờ người dùng.
- Toàn bộ 254 file npz theo query của wave w1r (AA20 27 file, V20 11, core_* 144, btq_* 72; 19 MB) + `MANIFEST.csv` (file → phiên) đã lưu PUBLIC tại `nhatlong1103/qsa-perquery-npz` (13/12, 255 file, đã đếm đủ qua 13 trang × 20 file). Ghi trong `DATASETS.md`.
- Lịch tổng kết 07:15 UTC (`trig_01EGBLuibckYz7AhwRsL35oh`) đã xoá sau khi tổng kết xong. Lịch tự khởi động lại mỗi giờ "Resume round 4 after limit" (`trig_01XYoEFQCsgTAwDAQZUGHApA`) đã **tắt** (enabled=false) theo lệnh người dùng 13/12; bật lại khi có wave mới.
- Orchestrator bị container khởi động lại giết thêm 2 lần (≈05:00 và ≈06:00 UTC 13/12); lần 06:09 khởi động lại thì wave đã xong, nên không mất việc. 12 tài khoản giữ lại không còn job; có thể trả nếu người dùng cần.
- RESULTS_R4 do một agent phụ viết theo brief khớp định dạng R3 (≈16 phút, 122 lệnh); script phân tích của nó ở `$SP/r4an/` (load.py, con.py, pool.py, sanity.py, sm.py), không commit.
- **Số đo thời gian vòng 4** (từ `state_w1r.json`, thời gian = đẩy → thu về, gồm cả chờ hàng đợi và độ trễ poll):
  - 1025 phiên vòng 4 trên 51 tài khoản; đẩy đầu 12/12 00:10 UTC, thu cuối 13/12 05:12 UTC (≈29 giờ, mất ≈5 giờ do container khởi động lại 15:53–20:47 ngày 12/12); tổng ≈3761 phiên-giờ.
  - Trung vị/max (phút) theo họ: AA 226/832, AB 214/853, AC 51/516, AD 138/644, AE 106/645. Max > 720 là do thời gian chờ QUEUED, không phải chạy quá 12 giờ.
  - **8 phiên dbp 100k** (AA02 seed 0–4, AA06/AA09/AA14 seed 0): ước lượng 164 phút, thật 558–593 phút (**3.4–3.6× ước lượng**, còn cách giới hạn 12 giờ ≈2 giờ). Tỉ số 0.35 chung của vòng 4 **không** áp dụng cho job đổi `--nitems` mà giữ est cũ.
- **GPU dự phòng**: người dùng hỏi 12/12 cần bao nhiêu GPU cho 8 giờ cuối; trả lời **0**, vì mọi job vòng 4 là CPU (numpy/numba), GPU không giúp gì.

