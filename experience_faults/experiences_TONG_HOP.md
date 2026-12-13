# Tổng hợp lỗi đã mắc (phiên 10–11/12/2026), đã tổng quát hoá thành nguyên tắc

Người dùng chốt (11/12/2026): "Những lỗi đã mắc phải thì tuyệt đối ko lặp lại và ko phạm lỗi tương tự nữa".

Mỗi nguyên tắc dưới đây gom nhiều lỗi cụ thể đã xảy ra. Chi tiết từng lỗi:
- `experiences_code.md` (Q1–Q24), `experiences_agent_workflow.md`, `experiences_parallel.md`, `experiences_accounts.md`, `experiences_dataset_api.md`, `experiences_CPU.md`;
- mục §7, §10, §11 của `research_plan/HANDOFF_OPERATIONS.md`.

Trước mỗi wave, mỗi lần viết hoặc review code hướng mới, và mỗi lần báo cáo: đọc lại file này cùng `quy_tac_toi_uu/07` và `08`.

---

## A. Đo lường sai: lỗi nguy hiểm nhất, vì cho ra con số "đẹp" mà sai

**A1. So sánh phải công bằng tuyệt đối: cùng bộ nhớ và cùng quyền chọn tham số.**
- Lỗi đã mắc:
  - Q20 (Q03/R02/S04/S05): nhánh "cùng bộ nhớ" mang thêm hệ số float.
  - **Tái phạm ở W19/W20 vòng 3:** joint+ có thêm 4 bit hệ số, nên "thắng AVQ-PQ +0,019" thành +0,005 (không ý nghĩa) khi cùng bộ nhớ.
  - X16: định tuyến lưu 2 mã nhưng lại so với joint 2B, thiếu 32 bit.
  - W19: joint+ được chọn κ trên val, còn joint tham chiếu cố định κ=1.
- Nguyên tắc:
  - Mỗi nhánh ghi `bits_total`, gồm mọi side info: 32 bit cho mỗi float lưu kèm, codebook/rotation chia đều theo item.
  - Mỗi phép so sánh có CI phải `assert` hai bên `bits_total` bằng nhau.
  - Mọi nhánh được so phải có **cùng tập ứng viên** tham số chọn trên val.
  - Baseline cũng được tune trên val như phương pháp của ta.
  - Nếu không thể cùng bộ nhớ thì ghi rõ "unequal memory" và **không** đưa vào kết luận.

**A2. Tỉ số, căn, log, chia: luôn kiểm miền xác định.**
- Lỗi đã mắc:
  - Q22: retention = gain_arm/gain_joint với mẫu số âm làm đảo verdict.
  - P01: `sqrt(gain)` với gain < 0 cho NaN, làm việc gán tier tuỳ ý.
  - Y/X: `log(max(mu,1e-300))` làm AM/GM bùng nổ.
- Nguyên tắc:
  - Tỉ số chỉ định nghĩa khi mẫu số > eps (đúng dấu). Còn lại dùng luật khác (ví dụ luật mất mát).
  - `sqrt`/`log` phải kẹp miền, kèm assert không có NaN.
  - Floor dùng tương đối (`1e-12·max`), không dùng tuyệt đối.
  - Mọi verdict "pass" phải đi kèm cờ `evaluable`: không đo được thì không được "pass".

**A3. Hàm thư viện có giả định ngầm: đọc trước khi dùng.**
- Lỗi đã mắc:
  - Q19: `recall_rows(found, gt, k)` cắt `found` về k cột, nên đo recall@L sai. Đã sửa ở L, rồi **tái phạm** ở N05/N08.
  - `rsample` trả chỉ số đã sắp xếp, nên "nửa đầu" thực ra là item có chỉ số thấp.
  - X04 `_find` tìm đệ quy và có thể lấy nhầm file của dataset khác trong cùng phiên.
- Nguyên tắc:
  - Ghi giả định của mỗi helper dùng chung vào docstring.
  - Trước smoke, grep toàn bộ chỗ gọi với tham số khác mặc định.
  - Mẫu con ngẫu nhiên phải hoán vị.
  - Đọc file chỉ trong thư mục của chính dataset đó.

**A4. Biến thể chỉ đổi đúng MỘT yếu tố.**
- Lỗi đã mắc:
  - Q18/E08: áp ngưỡng 1 bit lên mã có phân bổ bit hỗn hợp.
  - W17: đổi tâm đồng thời làm đổi cả basis, bits và clip.
  - R01/R02: kênh exact chạy với cal=none, nên lẫn hai hiệu ứng "kênh" và "thiếu calibration" (kết luận âm bị nhiễu, phải chạy lại).
- Nguyên tắc: liệt kê các yếu tố thay đổi của mỗi nhánh. Hơn một yếu tố thì thêm nhánh cô lập từng yếu tố.

**A5. Tách dữ liệu theo tỉ lệ, không theo số cố định; mọi tập con phải được assert là không rỗng.**
- Lỗi đã mắc: Q23, tách `R[:50k]` làm tập giữ lại rỗng khi n < 60k, cho r² = 1 và MSE NaN.

**A6. Ground truth phải tính lại mỗi khi query bị đổi (nhiễu, steer, trộn, item-as-query). Hàng nào chạm test phải gắn `oracle=1`, và để thành hàng riêng.**
- Lỗi đã mắc: W02 trộn κ chọn trên val và κ oracle trong cùng một hàng gắn `oracle=True`.

**A7. Kết quả đáng ngờ phải được kiểm trước khi diễn giải.**
- Dấu hiệu:
  - một hỗn hợp thấp hơn cả hai đầu mút;
  - kết quả không đơn điệu;
  - hai nhánh có số trùng khít (V06 rabitq trùng iso_fixedclip);
  - AUROC trên đặc trưng là hằng số;
  - nhánh tốt hơn oracle;
  - recall nằm ngoài [0,1].
- Nguyên tắc: gắn nhãn SUSPICIOUS, tìm nguyên nhân (bug, hay hiệu ứng có giải thích), ghi mục "Resolution". **Không** đưa vào kết luận cho đến khi giải quyết xong.

## B. Code và thay đổi code

**B1. Sửa lớp hoặc helper dùng chung thì phải smoke lại MỌI chỗ dùng nó.**
- Lỗi đã mắc: Q21, thêm `self.base` vào CTiers, nên P07 (dựng bằng `__new__`) hỏng trên Kaggle sau 22 phút.
- Nguyên tắc:
  - `grep -l <Class> dirs_*.py` rồi smoke toàn bộ.
  - Thuộc tính mới đọc bằng `getattr(…, default)`.
  - Cache khoá theo toàn bộ cấu hình.

**B2. Môi trường khác nhau giữa container và Kaggle.**
- Lỗi đã mắc: Q15 dùng sklearn; Q16 bảng tra theo bit không kẹp (chỉ lộ ở d=1536); Q14 khoá dòng dành riêng `n/d/seed/data/tag`.
- Nguyên tắc:
  - Chỉ dùng numpy/scipy.
  - Kẹp mọi chỉ số bảng.
  - Smoke bắt buộc có dataset d lớn nhất (dbp 1536) và một synth d lớn.
  - Grep khoá dành riêng trước smoke.

**B3. Sửa văn bản hoặc code bằng script có assert, không dùng sed với ký tự đặc biệt.**
- Lỗi đã mắc:
  - Q17: `sed` với `#` sinh file rác.
  - Heredoc `'E'` + `"\\n"` ghi ký tự `\n` thô vào findings.
  - Chèn khoá vào dict nhiều dòng sai chỗ, gây SyntaxError ở `data.py`.
- Nguyên tắc:
  - Python `str.replace` + `assert count == 1`.
  - Sau khi sửa: `ast.parse` hoặc import, và grep lại vùng vừa sửa.
  - Chạy `git status --short` trước commit để bắt file lạ.

**B4. Code do helper viết phải qua REVIEW ĐỘC LẬP trước khi chạy full.**
- Lỗi đã mắc: smoke rc=0 nhưng vẫn có bug logic. X có lỗi đảo dấu; W có lỗi bộ nhớ HIGH. Cả hai đều lộ ra ở review, không lộ ở smoke.
- Nguyên tắc:
  - rc=0 không có nghĩa là đúng.
  - Mỗi file hướng mới: helper viết → helper khác review (đọc code + kiểm số học) → sửa → smoke lại → mới chạy full.

**B5. Tổng hợp kết quả khi khoá trùng: file MỚI NHẤT thắng.**
- Lỗi đã mắc: Q24, giữ file "đầy đủ hơn" nên bản rerun đã sửa bị bản lỗi che.
- Nguyên tắc: kiểm một khoá đã rerun có cột mới trước khi viết báo cáo.

## C. Vận hành Kaggle và tiến trình nền

**C1. KHÔNG ĐỂ SLOT TRỐNG** (người dùng nhắc nhiều lần; quy tắc riêng ở `quy_tac_toi_uu/08_KHONG_DE_SLOT_TRONG.md`).
- Lỗi đã mắc:
  - Có lúc 108 phiên chờ slot trong khi slot vẫn trống: plan kém, đẩy dồn.
  - Vòng 2 chạy xong hết (287 phiên) trong khi code vòng 3 chưa sẵn, nên slot bỏ trống.
  - Orchestrator chết 2 lần vì container/worker restart và không ai phát hiện ngay, nên slot trống.
  - Đã chờ smoke xong mới chuẩn bị wave kế.
- Nguyên tắc: một phiên xong thì phiên mới vào **ngay**. Việc của vòng sau phải được chuẩn bị (code, review, smoke) **trong khi** vòng trước còn chạy. Hàng đợi `planned` phải luôn ≥ số slot.

**C2. Bộ lọc monitor phải khớp đúng chuỗi lỗi thật trong code, và dùng `tail -F`.**
- Lỗi đã mắc: regex `rc=[1-9]` không khớp `rc != 0`; `tail -f` file chưa tồn tại làm monitor thoát.
- Nguyên tắc:
  - Lấy chuỗi lỗi bằng `grep` trong `orchestrate.py`.
  - Bộ lọc phủ mọi trạng thái kết thúc.
  - Re-arm monitor mỗi 30 phút.

**C3. Tiến trình nền có thể chết bất cứ lúc nào** (container restart, worker restart, giới hạn 5 giờ của API helper).
- Nguyên tắc:
  - Sau MỌI thông báo restart: `pgrep -af kaggle_ops.orchestrate`, khởi động lại, `tail` log 1–2 phút, re-arm monitor.
  - Helper bị dừng: code dở vẫn trên đĩa. Kiểm `git diff`, gửi tin để helper tiếp tục, không tạo mới.
  - Commit code dở (ghi rõ WIP) để không mất.
  - Không giả định helper đã làm xong: đối chiếu với file và commit. Commit `d4e7dca` ghi "fixes pending" trong khi code đã có bản sửa; ngược lại cũng có thể xảy ra.

**C4. Sửa state orchestrator bằng tay phải đúng schema.**
- Lỗi đã mắc: thiếu khoá `acc` gây `KeyError` và orchestrator chết.
- Nguyên tắc: phiên chèn tay phải khớp đúng dict mà `orchestrate.py` tạo, ghi atomic, có backup, và xác nhận có dòng `push` sau khi khởi động.

**C5. Chuỗi lệnh shell: hiểu mã thoát.**
- Lỗi đã mắc: `git grep KGAT_ && git commit` không commit vì grep không tìm thấy gì thì thoát mã 1.
- Nguyên tắc: kiểm tra bảo mật và commit là hai lệnh tách rời. Sau commit kiểm `git log -1` và `git ls-remote`.

**C6. Rate limit và tải output.**
- API Kaggle giới hạn theo IP: `--max-polls-per-min 12`, chỉ một orchestrator.
- Tải output có thể thiếu file khi bị 429.
- Kernel báo COMPLETE không có nghĩa là job đã thành công.
- Nguyên tắc: kiểm rc từng job trong log, đếm file output.

## D. Báo cáo và chuyển giao

**D1. Mọi con số trong báo cáo phải truy được về một file trong repo.**
- Lỗi đã mắc: số "Deep −0,026" và "msm 0,783 → 0,933" ban đầu chỉ có trong báo cáo của helper. Số "+0,019" là số của code cũ.
- Nguyên tắc: lưu kết quả (kể cả smoke cục bộ) vào `research_plan/results_data/` trước khi trích. Ghi rõ smoke (50k) hay full, code trước hay sau review.

**D2. Dữ liệu chỉ nằm trong scratchpad là dữ liệu sẽ mất.**
- Nguyên tắc: kết quả tổng hợp, state orchestrator, script điều phối và kết quả smoke đều phải commit định kỳ. Token thì không bao giờ commit.

**D3. Chuyển giao phải gồm cả ngữ cảnh chỉ có trong hội thoại** (yêu cầu người dùng, quyết định, trạng thái helper), không chỉ nội dung file. Sau khi viết xong, cho một helper độc lập rà lại so với mọi nguồn (repo, smoke cục bộ, bản ghi hội thoại).

**D4. Tuyên bố trong commit message hoặc báo cáo phải khớp với trạng thái thật.**
- Lỗi đã mắc: commit ghi "fixes pending" trong khi đã sửa; báo cáo tiến độ trích số trước khi sửa lỗi bộ nhớ.
- Nguyên tắc: kiểm tra trước khi viết.

## E. Lập kế hoạch, tài khoản và nền tảng (lỗi đầu phiên: wave 1, vòng 1; bổ sung audit cuối 11/12/2026)

**E1. Lập plan từ số đo, không từ ước đoán; mọi thay đổi tải API phải tính trước.**
- Lỗi đã mắc:
  - W1r: đẩy wave thật khi chưa có số smoke (người dùng bảo "không cần chờ smoke", nhưng ước lượng vẫn phải dựa trên số đo) → job T2I ước 30 phút (thật ~13) ≥ `LONG_MIN` → 170 phiên cho 75 slot, 108 phiên chờ slot trong khi có thể gói 4 job/phiên (`experiences_parallel.md`).
  - w1r core dbp ước 153 phút, thật ~36 phút (HANDOFF_OPERATIONS §11.3).
  - Hạ chu kỳ poll xuống 2–5 phút cho ~70 phiên → rate limit 2 lần trong 20 phút.
- Nguyên tắc:
  - Không có số đo thì chạy smoke **trong cùng wave** (gói nhiều job/phiên), rồi sửa `est_min`/`mem_gb` của các phiên `planned` và resume.
  - Job có thể > 2 h thì tách theo trục độc lập (ví dụ BTQ theo ngân sách bit).
  - Ngân sách API = poll + push + collect ≤ ~20 lệnh/phút; đổi chu kỳ poll là đổi tải API.

**E2. Lỗi tạm thời không được xử lý như lỗi vĩnh viễn (và ngược lại).**
- Lỗi đã mắc: "Maximum batch CPU session count" (tài khoản bị kernel ngoài wave chiếm slot, ví dụ smoke trên yuan1103) bị đưa vào `avoid` vĩnh viễn → hàng trăm push hỏng liên tiếp → rate limit, slot giải phóng sau đó bị bỏ phí.
- Nguyên tắc: phân loại mọi thông điệp lỗi của API thành tạm thời (hết slot, 429 → nghỉ có hạn, `full_until`) hoặc vĩnh viễn (quyền, thiếu dữ liệu → tránh). Có test giả lập cho từng loại.

**E3. Dữ liệu cấu hình nạp vào phải được kiểm lại ngay sau khi nạp.**
- Lỗi đã mắc:
  - A91: regex trên dòng JSON chưa giải mã → tên tài khoản dính chữ `n` của `\n`.
  - A93: tên người dùng đưa (`BichThuy`) khác username Kaggle thật (`bichthuy93`) → poll bị từ chối mãi.
  - A92: tài khoản thêm giữa wave không được dùng vì danh sách lưu trong state lúc khởi tạo.
- Nguyên tắc: giải mã trước khi regex; sau khi nạp, in **tên + độ dài** (không in token) để soát; kiểm một lệnh thật cho mỗi tài khoản mới; thêm tài khoản giữa wave thì sửa cả `state["accounts"]`.

**E4. "Thành công" phải xác nhận bằng trạng thái thật, không suy từ output của CLI.**
- Lỗi đã mắc:
  - D11: `datasets create` 1.4 GB thành công nhưng CLI không in "success" → upload lại sang owner thứ hai → 2 bản trùng.
  - A74 (nhánh cũ): mọi output không chứa "error" bị coi là push thành công → 68 phiên ma.
  - D10: hai gate API ở hai đường dẫn khác nhau → "gate dùng chung" không còn dùng chung.
  - C6: kernel COMPLETE nhưng job rc ≠ 0; tải output thiếu `cpu_manifest.json` khi bị 429.
- Nguyên tắc: sau mỗi thao tác có tác dụng phụ (push, create, upload), hỏi lại trạng thái (`datasets status`, `kernels status`, đếm file) trước khi thử lại. Tài nguyên dùng chung (gate, lock) phải có **một** đường dẫn duy nhất lấy từ config.

**E5. Tác vụ nền của agent có trần thời gian; tiến trình dài phải tách khỏi phiên agent.**
- Lỗi/ràng buộc đã gặp: tác vụ nền của agent bị giới hạn ~2 giờ; helper bị dừng ở giới hạn 5 giờ của API (W dừng ở bước re-smoke); container/worker restart 2 lần giết orchestrator.
- Nguyên tắc: orchestrator chạy bằng `setsid nohup …` (resume từ state); monitor re-arm mỗi 30 phút; xem thêm C3.

**E6. Smoke phải đại diện cho dữ liệu thật về kích thước và cách chạy.**
- Lỗi đã mắc:
  - Q12: smoke cục bộ `synth:d=32` (chia hết mọi thứ) rc=0 cả 100 hướng, nhưng Kaggle (T2I d=200) lỗi 2 hướng (PQ cần d chia hết cho 16; top-100 trên tier < 100 item).
  - Q11: chạy `python -m …directions` nạp module hai lần → registry rỗng.
  - Q6: test chỉ gọi hàm, không gọi CLI → `--help` hỏng.
- Nguyên tắc: smoke bằng **đúng lệnh** sẽ chạy trên Kaggle (`python -m …`, CLI thật), với d thật lớn nhất (xem B2) và một d không chia hết.

## F. Điều phối helper (subagent) và người dùng

**F1. Helper dùng chung 4 lõi của container: số đo thời gian của helper bị méo.**
- Lỗi đã mắc: 5 helper smoke cùng lúc trên 4 lõi (load ~10) → thời gian smoke không dùng được để ước lượng chi phí.
- Nguyên tắc: helper smoke với `OMP_NUM_THREADS=2`, lần lượt; ước lượng chi phí bằng đếm phép tính × đơn giá (xem `experience_good/experiences_agent_workflow.md`).

**F2. Báo cáo của helper là tuyên bố, không phải sự thật.**
- Lỗi đã mắc: số "Deep −0,026", "+0,019" chỉ có trong báo cáo helper; báo cáo W trích số trước khi sửa lỗi bộ nhớ; helper gửi lại cùng một báo cáo (X) hai lần.
- Nguyên tắc: đối chiếu mỗi số với file JSON và commit (D1, D4); báo cáo trùng thì chỉ xác nhận, không xử lý lại; trạng thái mỗi helper ghi vào file chuyển giao (D3).

**F3. Hook "uncommitted changes" lặp lại nhiều lần trong phiên.**
- Lỗi đã mắc: stop hook báo thay đổi chưa commit/untracked hơn 10 lần (15:27–01:19), trong đó có `r3_local_smoke/` untracked lúc audit.
- Nguyên tắc: commit theo từng mốc nhỏ (code + bài học + kết quả), `git status --short` trước khi trả lời người dùng (D2).

## Bảng ánh xạ lỗi cụ thể → nguyên tắc (audit cuối 11/12/2026)

| Lỗi cụ thể (file chi tiết) | Nguyên tắc |
|---|---|
| Q1, Q3, Q10, Q17 (`experiences_code.md`): sửa file bằng cắt chuỗi / heredoc / sed | B3 |
| Q2, Q7, Q8: guard chỉ kiểm số lượng, sổ ghi không dùng, đếm slot thiếu | E4 |
| Q4: assert in cả dict job | B3 (thông điệp ngắn) |
| Q5: `break` chặn cả pool khác | B1 |
| Q6, Q11, Q12: CLI chưa chạy thật, `-m` nạp hai lần, smoke d=32 | E6, B2 |
| Q9: test ghi cứng danh sách tài khoản | E3 |
| Q13: núm vặn chết (C01) | A7 |
| Q14, Q15, Q16 | B2 |
| Q18 | A4 |
| Q19 | A3 |
| Q20 | A1 |
| Q21 | B1 |
| Q22 | A2 |
| Q23 | A5 |
| Q24 | B5 |
| W1r "Maximum batch" → `avoid` vĩnh viễn (`experiences_parallel.md`) | E2 |
| W1r plan bằng ước đoán, `LONG_MIN`, 108 phiên chờ | E1, C1 |
| W1r poll 2–5 phút → rate limit | E1, C6 |
| A91, A92, A93 (`experiences_accounts.md`) | E3 |
| D10, D11 (`experiences_dataset_api.md`) | E4 |
| Monitor regex, `tail -f`, state thiếu `acc` (`experiences_agent_workflow.md`) | C2, C4 |
| Container restart giết orchestrator; giới hạn 2 h / 5 h | C3, E5 |
| `git grep KGAT_ && git commit` | C5 |
| 5 helper smoke trên 4 lõi | F1 |
| Số chỉ có trong báo cáo helper; commit "fixes pending" sai | D1, D4, F2 |
| Vòng 2 xong khi code vòng 3 chưa sẵn | C1 |

## G. Tái phạm sau khi đã ghi bài học (11/12/2026)

**G1. Orchestrator chết lần thứ 3 (khoảng 01:36 UTC) mà không ai phát hiện trong khoảng 80 phút**, ngay sau khi C3 đã được ghi. Lỗi gốc: ghi bài học nhưng không có cơ chế tự động; monitor cũng chết theo và không được re-arm.
- Nguyên tắc:
  - Mỗi lượt làm việc (mỗi khi nhận tin nhắn hoặc thông báo) phải chạy `pgrep -af kaggle_ops` TRƯỚC mọi việc khác.
  - Chạy `kaggle_ops/watchdog.sh` (kiểm mỗi 120 s, tự khởi động lại orchestrator).
  - Sau restart container, khởi động lại cả watchdog lẫn monitor.

**G2. Slot sắp trống lần nữa, vì smoke vòng 3 gần xong mà chưa chèn job full.**
- Đã sửa bằng cách chèn ngay wave full của họ X (họ đã sạch). Đúng quy tắc 08: chèn từng họ đã sạch, không chờ cả vòng.

**G3. Watchdog và sửa state bằng tay có thể đụng nhau.** Nếu watchdog đang chạy, nó sẽ khởi động lại orchestrator giữa lúc đang sửa state.
- Nguyên tắc: `pkill -f kaggle_ops/watchdog.sh` trước, rồi dừng orchestrator, sửa state, rồi khởi động lại cả hai.

**G4. Kiểm tra đầy đủ bằng trí nhớ luôn sót; phải đối chiếu máy móc theo nguồn.** Người dùng hỏi "còn sót không" 4 lần, và lần nào cũng lòi ra mục mới. Nguyên nhân: tôi rà những gì mình nhớ, không rà những gì thực sự tồn tại.
- Nguyên tắc: liệt kê nguồn rồi đối chiếu từng mục với repo. Các nguồn gồm:
  - (1) mọi thư mục và file trong scratchpad;
  - (2) mọi tài liệu ngoài đã tải (arXiv id);
  - (3) mọi kết quả đã collect so với mọi chỗ ghi MISSING/chưa về/đang chạy trong tài liệu;
  - (4) mọi dòng lỗi trong transcript so với experience_faults;
  - (5) mọi tin nhắn người dùng so với các quy tắc;
  - (6) mọi câu "chưa/đang/sẽ" trong handoff so với trạng thái thật (câu cũ thành sai).

  Công cụ: `python3 kaggle_ops/audit_knowledge.py --sp $SP --transcript <jsonl>` làm (1)–(4). Phải chạy đến khi không còn MISSING rồi mới trả lời. Nếu còn mục chưa xử lý được, liệt kê rõ.

**G5. Ghi quy tắc nhưng không áp dụng ngược cho code có sẵn thì sẽ tái phạm.** Ví dụ Q26 (argparse) và Q27 (đoán schema, tái phạm ngay trong lần kiểm tra).
- Nguyên tắc: khi ghi một quy tắc, grep ngay mọi chỗ đang vi phạm và sửa luôn.

**G6. Đổi tham số của job mà không đổi siêu dữ liệu đi kèm (13/12).** dbp 50k → 100k giữ `est_min` 164 phút, thật ≈580 phút (CPU #22); bộ lọc `--fams AAABACADAE` bắt nhầm cả họ một chữ A–E, kéo 149 khoá vòng 1 vào r4.json (code, 13/12); ghi "2 phiên lỗi của vòng 1" mà không đọc `note` (thật ra là `d3smoke` vòng 3).
- Nguyên tắc: khi đổi kích thước, bộ lọc hay cách gọi, kiểm lại mọi trường phụ thuộc (ước lượng thời gian, khoá, nhãn), và đọc trường gốc (`note`, `cmd`) trước khi ghi kết luận.

**G7. Một lần liệt kê/đọc chưa chắc là toàn bộ (13/12).** `kaggle datasets files` trả 20 file mỗi trang; `make_jobs | head` gây BrokenPipe; lần audit đầu (13/12) bỏ sót script phân tích nằm ở scratchpad và 5 loại lỗi chưa ghi.
- Nguyên tắc: lặp hết phân trang; ghi ra file rồi mới cắt; sau audit máy móc (G4), soát thêm theo nghĩa: số đo thời gian, kết cục của các rủi ro đã nêu, câu hỏi người dùng đã trả lời (ví dụ ước lượng GPU), file chỉ có ở scratchpad.
