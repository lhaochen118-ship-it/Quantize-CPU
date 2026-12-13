# Cách làm hay: quy trình làm việc của agent

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Đầu phiên

1. Đọc theo thứ tự: `AGENTS.md` (nếu có) → hand-off mới nhất → `STATE.md` (giai đoạn, 3 việc tiếp theo, blocker) → `CLAUDE.md` (thứ tự đọc `quy_tac_toi_uu/` → `experience_*` → findings).
2. Kiểm `date -u`; kiểm token đã được cấp lại vào `$SP/secrets/accounts.tsv` chưa (token không theo container); `export SP=...`.
3. Kiểm dung lượng đĩa trống.
4. Kiểm trạng thái các đợt còn dở (file state trên đĩa / Kaggle) trước khi đẩy gì mới — resume, không push lại tay.

## Cổng trước mỗi đợt (gate)

1. Test cục bộ PASS (test lõi + test bộ lập lịch + test runner).
2. `git status` của code lõi sạch; ghi commit của đợt (một đợt = một commit).
3. Mọi nguồn dữ liệu của job là dataset **public** đã `ready` và đã liệt kê được từ tài khoản sẽ dùng (hoặc job được ghim đúng chủ).
4. Ước lượng: `plan.py` in makespan; job dài có `ipar > 1`; GPU: ước lượng wall + GPU-giờ so với hạn mức còn lại.
5. GPU: kernel đầu tiên của builder mới → `kernels pull -m` kiểm `machine_shape` + `competition_sources`; guard bật kiểm tên GPU.
6. **Canary 2–3 ô** trên Kaggle (đúng phần cứng đích) + known-answer check trên scorer, rồi mới chạy đợt đầy đủ.
   (Dự án trước còn có bước review độc lập bởi 2 agent cho đợt quan trọng.)
7. Orchestrator chạy nền, state trên đĩa, log riêng; đặt danh sách tài khoản **trước** lần chạy đầu.
8. Trong **5 phút** sau khi phát động: xác nhận MỘT kernel tồn tại và log cho thấy job đang chạy (không chỉ orchestrator ghi "push").

## Sau mỗi đợt

1. `collected` = tổng phiên, `failed` = 0 (hoặc đã xử lý: lỗi hạ tầng → chạy lại y hệt; lỗi code → sửa + đợt mới).
2. Mọi kết quả có `build_commit` + `code_sha` của đợt; `rc = 0` trong manifest.
3. Đối chiếu số kết quả đã merge với danh sách job (bắt tải thiếu âm thầm).
4. So vài ô với run cũ cùng cấu hình (phải trùng).
5. Bảng / hình sinh lại bằng script từ registry, **không gõ tay số liệu**. Mỗi số có run_id hoặc nguồn.
6. Ghi GPU-giờ vào sổ; cập nhật hand-off / STATE / FINDINGS / DECISIONS / ISSUES; commit + push.

## Bằng chứng

- Mức bằng chứng: [V] đo thật, [S] cài đặt + test/mô phỏng, [P] pilot, [R] ghi chép từ nguồn khác, [H] ước lượng, [L] tài liệu.
- Không tune trên tập test; quy tắc quyết định khoá thành code trước khi chạy; không chấm kết quả dở dang.
- Job fail vì hạ tầng → chạy lại **y hệt**.

## Hand-off

- Hand-off mới **thay thế** bản cũ (bản cũ chuyển vào `handoff/archive_YYYY-MM-DD/`); không nối thêm "Part A / Part B"
  (giảm ~50 % lượng phải đọc cho phiên mới).
- Nội dung: 1 trang điểm mới; thí nghiệm; kết quả tích cực và tiêu cực; quyết định; ô chưa chạy và vì sao; bài học vận hành;
  trạng thái + lệnh resume; 3 việc tiếp theo.
- Sổ tài nguyên (GPU-giờ, phiên CPU theo tài khoản) và manifest SHA-256 của file chuẩn.

## Nhiều agent

- Brief agent phụ cùng bộ quy tắc ngay từ đầu: chạy Kaggle mặc định, CLI theo từng ô, kiểm ≤ 2 ô cục bộ.
- Mỗi agent tài khoản CPU riêng; slot GPU qua sổ chung có khoá; một cổng API chung. Dự án trước kết luận **tối đa 2 agent** song song.
- Khi agent khác đang sửa code chung: `git add` theo đường dẫn, không `git add -A`.

## Vòng tự động (khi người dùng giao chạy tự động)

- code → chạy → đọc kết quả → ý tưởng mới → lặp, không hỏi lại từng bước; protocol vẫn áp dụng.
- Khi chạm giới hạn 5 giờ: tạm dừng, hẹn check-in sau khi reset (scheduled task / send_later), không dựa vào tiến trình nền
  (bị giết khi restart). Chờ nền tối đa ~2 h.

## Quy tắc tốc độ của người dùng

- D28: các phương án cho kết quả giống hệt → chọn phương án nhanh hơn.
- D37: không âm thầm chọn đường chậm để khỏi hỏi; thao tác một lệnh làm nhanh hơn → làm ngay (trong quyền) hoặc hỏi ngay.
- D38: (a) mixed plan VM 48 vCPU / phiên 4 vCPU mặc định; (b) straggler > 2 × trung vị → nhân bản; (c) tự nối stage;
  (d) kiểm một kernel chạy trong 5 phút; (e) tái dùng hạ tầng đã kiểm chứng thay vì viết lại.
- Tên thư mục dùng ASCII (không dấu, không khoảng trắng) để tránh lỗi shell và Kaggle.

## Vòng tự động dài (AUTOLOOP, nhánh cũ)

_Nguồn: HMM-Develop nhánh `hmm-2nd-idea` + `hmm-navigation-5` (28/10–11/11/2026)._


Người dùng giao "tự chạy tiếp 12 tiếng". Mẫu đã dùng:
- File trạng thái `handoff/AUTOLOOP.md`. **Mọi lần thức dậy** (tin hẹn giờ hoặc container khởi động lại) đọc file này trước và cập nhật sau mỗi bước.
- Tự đánh thức bằng tin nhắn hẹn giờ khoảng mỗi 2 giờ.
- Đăng ký thí nghiệm, commit và push **trước** khi chạy tập kiểm tra.
- Ngừng đẩy đợt mới khi không đợt nào kịp xong trước hạn.
- Trong lúc GPU chạy, CPU chuẩn bị dữ liệu cho bước kế tiếp.
- Container khởi động lại lúc 00:05; monitor chạy lại từ state, không mất kernel nào.


## Quy tắc người dùng bổ sung (nhánh cũ)

- 03/11: code xong phải tự rà lại code + công thức và **chạy thử đầu-cuối** trước khi chạy thật.
- Thăm dò bằng chính job thật của đợt trước khi chạy đợt lớn: đo thời gian mỗi đơn vị dưới tải đầy, RAM đỉnh, so GPU với CPU.
- Tách job theo seed để cắt đuôi dài (61 → ~20 phút).
- **Ước lượng chi phí hướng mới (10/12/2026, vòng 3 họ X):** đếm số lần encode và số hàng query×item của mỗi hướng bằng một wrapper đếm trên bài toán synth nhỏ, rồi nhân với đơn giá đo riêng theo d (build, encode mỗi hàng, top-k mỗi hàng query). Cách này tin cậy hơn nhiều so với lấy thời gian smoke nhân tỉ lệ, vì thời gian smoke bị méo khi máy đang tải nặng (5 helper cùng smoke trên 4 lõi, load ~10).

## Phiên Quantize 10–11/12/2026: cách làm đã kiểm chứng (audit cuối)

- **Planner + orchestrator lấp slot ngay (fill-first)** (10/12/2026): `kaggle_ops.plan` (LPT, `plan_eps` 0.0 = makespan nhỏ nhất) rồi một orchestrator duy nhất đẩy phiên mới ngay khi một slot trống. Vòng 2: 287 phiên, makespan ước 297 phút; thực tế đủ 300/300 job trong khoảng ≤ 3,5 giờ (HANDOFF_OPERATIONS §11.3, [TR 21:23, 20:25, 23:58]). code: `kaggle_ops/plan.py`, `kaggle_ops/orchestrate.py`.
- **Gói nhiều job ngắn vào một phiên thay vì mỗi job một phiên** (10/12/2026, w1r): 72 job core T2I chạy 4 job/phiên (4 lane × 1 luồng, ~6 GB/job) → 18 phiên ~20 phút thay vì 72 phiên; BTQ tách theo ngân sách bit để mỗi job ngắn [TR 16:16]. Smoke vòng 3 (100 hướng × t2i, dbp, 50k) gói **5 job/phiên** để lấp slot trống ngay [TR 23:42].
- **Song song bằng tiến trình, không bằng luồng BLAS**: 4 tiến trình 64.7 s so với tuần tự 203 s (giống hệt từng bit); 4 luồng BLAS 199.5 s (HANDOFF_OPERATIONS §10.2; `positive_findings/findings_CPU_parallel.md`). Job chỉ dùng BLAS thì nhân số luồng với `JOB_PAR` trước khi import numpy (`experiences_parallel.md`).
- **Orchestrator tách khỏi phiên agent bằng `setsid nohup`** (10/12/2026): không bị giới hạn ~2 giờ của tác vụ nền; sau 2 lần container restart chỉ cần chạy lại cùng lệnh, resume từ state, không mất hay trùng phiên [TR 15:40, 01:16].
- **Ước lượng chi phí bằng đếm** (xem mục trên, họ X): dùng cho cả vòng 3; tốt hơn nhân tỉ lệ thời gian smoke khi máy đang tải.
- **Review độc lập code helper trước wave full** (10–11/12/2026): helper review đọc code + kiểm số học đã bắt 2 lỗi mà smoke rc=0 không bắt: X đảo dấu retention (Q22), W bộ nhớ không bằng nhau (joint+ +4 bit, Q20 tái phạm). Sau sửa, kết luận Deep đổi từ "joint+ thắng AVQ-PQ +0.019" thành +0.005 không ý nghĩa (`research_plan/results_data/r3_local_smoke/w_out_deep50kc.json`, W20). Quy trình: helper viết → helper khác review → sửa → smoke lại → full.
- **Chạy lại thay thế output cũ, file mới nhất thắng** (Q24): `aggregate_dirs.load` giữ file theo mtime khi khoá trùng, nên bản rerun đã sửa luôn che bản lỗi; kiểm khoá rerun có cột mới trước khi báo cáo.
- **Smoke trên d lớn nhất** (Q12, Q16): smoke Kaggle trên dữ liệu thật (t2i d=200, dbp d=1536, 50k item) bắt được lỗi mà `synth:d=32` không bắt (PQ d không chia hết, bảng clip theo bit không kẹp ở d=1536).
- **Giao tổng hợp kết quả cho helper đọc JSON** (10–11/12/2026): helper đọc `*.json` bằng python (không nạp markdown lớn, `r3smoke.md` 1.3 MB), trả bảng ngắn; coordinator chỉ kiểm điểm đáng ngờ và viết "Resolution" (HANDOFF_OPERATIONS §9.3).
- **Mỗi helper chỉ viết đúng một file `dirs_<x>.py` theo brief chung** (`research_plan/R3_IMPLEMENTATION_BRIEF.md`): 5 họ × 20 hướng chạy song song không đụng nhau; registry `@D` gom tự động.
- **Chuẩn bị vòng sau trong khi vòng trước chạy** (người dùng chốt 11/12/2026, `quy_tac_toi_uu/08_KHONG_DE_SLOT_TRONG.md`): code + review + smoke vòng N+1 xong trước khi vòng N kết thúc.

## Vòng 4, 12/12/2026: cách làm hiệu quả
- **Chẩn đoán tài khoản kẹt bằng kernel thử tối giản**: một kernel "hello" không dataset (probe-a) và một kernel gắn đúng dataset của job (probe-b). Cả hai cùng QUEUED thì lỗi nằm ở tài khoản, không ở job. Rà mọi kernel của tài khoản để loại trừ chuyện bị chiếm chỗ.
- **Lấy username từ token**: chạy `kaggle kernels list --mine` với KAGGLE_API_TOKEN rồi đọc tên chủ. Không cần hỏi người dùng. Token đi thẳng từ transcript vào `secrets/accounts.tsv` bằng script, không in ra.
- **`after`** để chặn job đầy đủ cho tới khi smoke xong. **Trạng thái `dropped`** (trong `TERMINAL`) để bỏ job dư mà không tính là lỗi. **`cpu_slot_caps.json`** (đọc lại mỗi vòng) để giới hạn phiên theo tài khoản mà không cần khởi động lại bộ điều phối.
- **Cắt job dư**: bỏ các seed không thêm thông tin (chỉ số chi phí, đếm bộ nhớ, bootstrap tự thân, chẩn đoán phụ) và job lấp chỗ của vòng đã đóng. Vòng 4 bỏ 133 job, tiết kiệm ~200 phiên-giờ ước lượng.
- **Trả bớt tài khoản theo hạn**: tính phiên-giờ còn lại theo thời gian thật, giữ đủ slot cộng dự phòng, trả tài khoản không có job nặng đang chạy, và ghi kèm giờ rảnh muộn nhất.
- **Viết báo cáo verdict vòng bằng MỘT agent phụ có brief chặt** (13/12, RESULTS_R4): đưa đường dẫn RESULTS_R3 làm mẫu định dạng, tiêu chí keep trong DIRECTIONS, danh sách job bỏ có chủ đích, yêu cầu CI gộp seed cho claim chính, cấm commit/gọi Kaggle/sửa file khác, script nháp ở scratchpad, và giới hạn độ dài trả lời. Kết quả: 825/825 khoá kiểm đủ, 24 điểm đáng ngờ, không lẫn tên mô hình. Song song, đọc bài novelty bằng agent web riêng. Agent chính chỉ kiểm tra chéo và commit → tiết kiệm token ngữ cảnh chính.
- **Tổng kết ngay khi wave xong, không chờ lịch** (13/12): lịch kiểm tra mỗi giờ phát hiện hàng đợi rỗng lúc 06:09 thì làm tổng kết luôn, xoá lịch tổng kết 07:15 thừa. Sau khi tạm dừng vòng lặp, tắt lịch mỗi giờ (mỗi lần chạy vẫn tốn token dù không có việc).
- **Gzip tổng hợp lớn trước khi commit**: r4.json 30 MB → 2.2 MB, r4.md 19 MB → 1.7 MB; xoá bản tạm `r4_partial.*.gz` khi đã có bản cuối và sửa chỗ tham chiếu.
