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
