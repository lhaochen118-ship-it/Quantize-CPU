# Chuyển giao vận hành: mọi việc đang chạy, tiến độ, cách tiếp tục (11/12/2026 ~01:30 UTC)

Tài liệu này dành cho một phiên chat mới chưa từng thấy dự án. Đọc kèm:
- `research_plan/HANDOFF_RESEARCH.md`: giả thuyết, suy luận, findings, hướng phát triển.
- `CLAUDE.md`: quy tắc repo, bắt buộc.

Mọi đường dẫn trong file này là tương đối với gốc repo, trừ khi ghi rõ là scratchpad (`$SP`).

---

## 0. Tóm tắt một màn hình

| Hạng mục | Trạng thái |
|---|---|
| Wave 1 (core_sweep / btq / rhom: kiểm định giả thuyết lõi) | Xong. Tổng hợp ở `research_plan/results_data/wave1_aggregate.json` |
| Vòng 1: 100 hướng A–J × {t2i, dbp 300k} | 159/160 job xong. Còn **B02 dbp** đang chạy (sid 303, acc quynhle07). Báo cáo: `research_plan/RESULTS_R1.md` |
| Vòng 2: 100 hướng K–U × {t2i, dbp 300k, msm} | **Xong 300/300.** Báo cáo: `research_plan/RESULTS_R2.md` (có mục giải quyết điểm đáng ngờ) |
| Vòng 3: 100 hướng V–Z (code) | Đủ 5 file `experiments/vector_search/sa_runs/dirs_{v,w,x,y,z}.py`. X đã review và sửa. W đã review, **chưa sửa xong**. V, Y, Z **chưa review**, smoke cục bộ chưa hoàn tất |
| Vòng 3: smoke Kaggle (t2i, dbp, 50k item; 200 job / 40 phiên, note `d3smoke`, sid 756–795) | 32/40 phiên xong, tất cả rc=0. 8 phiên đang chạy. Tổng hợp tạm: `research_plan/results_data/r3smoke.{json,md}` |
| Vòng 3: wave đầy đủ (t2i, dbp, msm, deep, hpq) | **Chưa chèn.** Builder đã có: `make_jobs.py d3` |
| Vòng 4 | Chưa thiết kế. Ưu tiên ở `HANDOFF_RESEARCH.md` §7 |
| Dataset mới | `nhatlong1103/deep1m-ip-gt` và `nhatlong1103/hotpotqa-bge-1m`: cả hai PUBLIC, đã đăng ký trong `data.py` (`deep`, `hpq`) |

Yêu cầu thường trực của người dùng (giữ nguyên):
- Chạy **4 vòng × 100 hướng**. Mỗi vòng gồm: tự đánh giá → nghĩ ≥100 hướng chọn lọc ở mức NeurIPS → chạy hết. Sau vòng 4 thì **tạm dừng và báo cáo**.
- Tự chạy, không hỏi.
- CPU Kaggle miễn phí. Acc nào lỗi thì sửa rồi chạy lại. Phiên nào xong thì đẩy phiên mới ngay để không để slot trống.
- **Cấm dùng acc `mxuanquy` và `yeshenhi`.**
- Mọi thứ được phép public, kể cả dataset. Người dùng ưu tiên tốc độ ra kết quả.
- Những lỗi đã mắc tuyệt đối không lặp lại (xem `experience_faults/`).
- Quy tắc trung thực: không bịa, không tuyên bố tính mới chưa kiểm chứng, không cherry-pick, báo cáo cả âm tính, không đổi giao thức đánh giá.

---

## 1. Bí mật và tài khoản: KHÔNG có trong repo, phiên mới phải xin lại

- Token Kaggle (`KGAT_…`) của 20 tài khoản nằm ở `$SP/secrets/accounts.tsv`, định dạng `username<TAB>token`, chmod 600. File này chỉ có trong scratchpad của phiên cũ, **không commit**.
  - Phiên mới phải xin người dùng dán lại token, ghi vào `$SP/secrets/accounts.tsv` của phiên mới.
  - Không bao giờ in, log hay commit token.
- Tài khoản đang dùng (18): yuan1103, anderson1202, dinhthinh, hieuho669, huuhien95, nguyenhoa99, nguynduylm, quynhle07, quynhtran35, synchan5704, bichthuy93, nhatlong1103, huyenco, loinguyentran, mucnokieu, phuongnehe, phatle1578, duylnng.
  - Có trong file token nhưng **cấm dùng**: mxuanquy, yeshenhi.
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
- Smoke cục bộ của các helper vòng 3 (`$SP/r3smoke_{v,w,x,y,z}/`) không được chuyển; chạy lại nếu cần.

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
8. **Còn lại từ vòng 1:** khi B02 dbp xong, bổ sung vào `RESULTS_R1.md`. B03, H05 dbp và J09 t2i đã collected (theo state lúc chuyển giao); kết quả có trong `results_data/r1.json` nhưng chưa được viết vào `RESULTS_R1.md`.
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
