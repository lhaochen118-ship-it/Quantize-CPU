# Lỗi đã mắc: code (bug, kiểm chứng, so sánh số)

Mỗi dòng là thời gian đã mất thật. Thêm lỗi mới theo mẫu trong `experience_faults/README.md`.

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Sự cố → quy tắc

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| A29/R3 | OpenCV ném lỗi trên cặp suy biến → chết cả chunk | `try/except` quanh mọi lời gọi RANSAC/PnP |
| A91c/A53 | Merge đồng thời mất dòng / nhân bản dòng | Khoá file; khoá dòng theo id; `.merged` |
| A36/R21 | 195 run mang `git_commit = "nogit"` | Ghi `build_commit` + `code_sha` lúc build |
| R17 | Chờ bằng `pgrep -f <mẫu>` khớp chính nó → chờ mãi | Chờ theo PID hoặc file cờ |
| A88 | Canary 3 phiên bắt 2 bug trước đợt đầy đủ; scorer in "GO 0/0" trên tập rỗng | Luôn canary + known-answer check cho scorer |
| A95 | Bộ lọc đường dẫn khớp nhầm thư mục mask → dữ liệu rác, không lỗi | Bộ lọc chính xác; known-answer check (so chỉ số với số đã biết) |
| A99 | Typo tên dataset, `np.diff(None)`, tràn số `exp` giết job | Canary phủ mọi loại dataset / cấu hình; tính trong log-domain |
| A90 | Giả định 2 fold mỗi ô, thực tế có ô 3 fold → thêm một đợt | Đọc cấu trúc từ dữ liệu, không giả định |
| A68 | VM AMD trên Kaggle: `np.logspace` khác 1 ulp so với local | Không so float bằng `==` giữa các máy |

## Lỗi mới (phiên 10/12/2026, khi port `kaggle_ops`)

| Mã/ngày | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| Q1 10/12 | Script sửa file cắt đoạn bằng `s[s.index(A):s.index(B)]`. B xuất hiện sớm hơn A (trong đoạn vừa chèn) → đoạn rỗng → `s.replace("", x)` sẽ chèn x vào **giữa mọi ký tự** và phá cả file. Chỉ được cứu nhờ một assert khác dừng script trước khi ghi | Tìm điểm cuối **sau** điểm đầu: `s.index(B, i)`. Hàm `rep(a, b)` phải `assert a and a in s`. Ghi file **một lần ở cuối**, sau khi mọi thay thế đã qua |
| Q2 10/12 | Guard GPU chỉ kiểm **số lượng** GPU → 2 × T4 trên tier RTX vẫn `GPU_OK` (A96 không bị bắt) | Guard kiểm cả **tên** GPU (`expect_name`); dispatcher kiểm lại tên trong log (`wrong_gpu`) |
| Q3 10/12 | Một heredoc dài sửa nhiều file lỗi ở giữa (một chuỗi không khớp) → không file nào được ghi, phải gửi lại cả heredoc (tốn token gấp đôi) | Script sửa nhiều chỗ lưu thành **file** trong scratchpad, lỗi thì sửa dòng hỏng và chạy lại file |
| Q4 10/12 | Một assert in cả dict job (≈ 10 000 token log) khi test lỗi | Thông điệp assert chỉ in vài trường (`status`, `error`, danh sách ngắn) |
| Q5 10/12 | Vòng đẩy job dừng (`break`) khi hết slot — đúng khi chỉ có một pool, nhưng khi thêm pool T4 riêng thì job T4 hết slot sẽ chặn cả job RTX/L4 phía sau | Mỗi pool slot một vòng riêng (job lớn trước, job T4 sau); `break` chỉ trong pool của nó |
| Q6 10/12 | CLI `publish_dataset.py` tự cắt `sys.argv` → `--help` hay thiếu tham số thì `IndexError`. Test chỉ gọi hàm, không gọi CLI nên không bắt được | CLI luôn dùng `argparse`. Trước commit, chạy `--help` và một lệnh `--dry-run` cho mọi CLI mới |
| Q7 10/12 | Rà soát: phiên CPU-trên-VM-L4 của `orchestrate.py` chỉ đếm phiên của chính nó, không thấy slot GPU mà `gpu_dispatch.py` đang giữ → có thể đẩy phiên thứ 3 → lỗi "Maximum batch GPU session count", tài khoản bị đưa vào `avoid` | Mọi công cụ dùng chung một tài nguyên phải đọc sổ của nhau theo **cả hai chiều** (orchestrate đọc `$SP/gpu_slots.json`, dispatcher đọc state orchestrate). Test: `test_gpu_book_respected` |
| Q8 10/12 | Rà soát: hạn mức 30 GPU-giờ/tuần chỉ được **ghi** vào ledger, không được **dùng** → dispatcher có thể đẩy job vào tài khoản đã cạn hạn mức (job chạy dở bị dừng giữa chừng, mất giờ) | Một sổ ghi chép mà không có code đọc là sổ chết: khi thêm ledger, thêm luôn chỗ dùng + test (`test_weekly_quota`) |
| Q9 10/12 | `kaggle_ops/tests/test_sched.py` ghi cứng 6 tài khoản đầu của `cpu_priority` cũ → đổi danh sách tài khoản (người dùng cấp 15 tài khoản mới) làm test hỏng dù code đúng | Test so với `CFG["cpu_priority"]` (lọc theo tài khoản có token), không ghi cứng tên tài khoản |
| Q10 10/12 | Chèn hằng mới bằng `s.replace("FULL_RETRY_S = 300.0", "FULL_RETRY_S = 300.0\nPOLL_...")`: chuỗi tìm là **đầu** dòng có comment → comment của dòng cũ bị đẩy xuống cuối dòng mới (code vẫn chạy, test vẫn pass, nhưng comment sai chỗ) | Neo phép chèn vào **cả dòng** (tìm đến `\n`) hoặc chèn sau dòng trọn vẹn; sau mỗi lần sửa bằng script, đọc lại đúng vùng vừa sửa (`sed -n a,bp`) trước khi commit |
| Q11 10/12 | Registry `@D(...)` trong `directions.py`, các `dirs_*` làm `from .directions import D`. Chạy `python -m …directions` → file chạy dưới tên `__main__`, còn `dirs_*` đăng ký vào **bản import thứ hai** → `--list` rỗng, mọi job sẽ `KeyError` (không có traceback khi `--list`) | Module vừa là CLI vừa giữ registry: `if __name__ == "__main__": importlib.import_module(__spec__.name).main()`; smoke phải gọi đúng lệnh `python -m` mà Kaggle dùng và kiểm số mục đăng ký (`--list | wc -l` = 100) |
| Q12 10/12 | Smoke cục bộ 100 hướng trên `synth:d=32,n=20000` đều rc=0, nhưng smoke Kaggle (T2I d=200, 50k item) lỗi 2/100: PQ cần d chia hết cho 16 (200 % 16 ≠ 0), và top-100 trên một tier < 100 item | Smoke cục bộ phải dùng **d của dữ liệu thật** (200, 1536 — không chia hết cho mọi lũy thừa 2) và có tier nhỏ; mọi top-K theo tập con dùng `min(K, len(tập))` |
| Q13 10/12 | Hướng C01 quét số mũ γ của trọng số phân bổ a^γ·s **trong cơ sở joint**, nhưng cơ sở này làm trắng query nên a_i ≡ 1: 15 cấu hình cho đúng 3 kết quả (núm vặn chết). Chỉ phát hiện khi đọc báo cáo smoke | Sau mỗi smoke: với mỗi hướng, đếm số giá trị metric khác nhau so với số hàng (`aggregate_dirs` + kiểm tra trùng); trước khi quét một tham số, kiểm bất biến của biến đổi (ở đây `joint_basis`: a_i s_i = μ_i, a_i = 1) |
| Q14 10/12 | Hướng N06 gọi `C.row(held_out=..., n=len(te))`: `n` là khoá dành riêng của `Ctx.row` (cùng `tag, data, seed, d`) → `TypeError: multiple values for keyword 'n'`, chỉ lộ khi smoke | Không dùng `n`, `d`, `seed`, `data`, `tag` làm tên cột; trước smoke chạy `grep -nE "row\([^)]*\b(n\|d\|seed\|data\|tag)=" dirs_*.py` |
| Q15 10/12 | `dirs_n.py` dùng `sklearn` (isotonic, AUROC): Kaggle có sẵn, container agent không → smoke cục bộ hỏng. Ngược lại, nếu chỉ thử trên Kaggle thì mất một vòng phiên | Chỉ dùng `numpy`/`scipy` trong `dirs_*` (PAV và AUROC Mann-Whitney tự viết vài dòng); thư viện mới phải có ở cả hai nơi |
| Q16 10/12 | C02 (số mức lẻ theo chiều, tham lam) chạy đúng trên T2I nhưng hỏng ở DBpedia (`IndexError`, bảng clip Gauss chỉ có 0..8 bit): trọng số w rất lệch ở d=1536 nên tham lam dồn > 256 mức vào vài chiều. Smoke 50k item T2I không chạm tới cực trị này | Mọi tra bảng theo số bit phải kẹp chỉ số (`min(·, 8)`) và vòng tham lam phải có trần (L ≤ 256); smoke Kaggle phải có ít nhất 1 job trên dữ liệu d lớn nhất (DBpedia) |
| Q17 10/12 | Dùng `sed "3s#.*#...#"` mà chuỗi thay thế chứa `#` (“#16”) → sed báo lỗi, phần sau `#` bị hiểu thành tên file ghi → sinh file rác rỗng ở gốc repo (suýt bị commit) | Sửa văn bản có ký tự đặc biệt bằng Python (`str.replace`, có `assert` đếm số lần khớp), không dùng sed; chạy `git status --short` trước khi commit để bắt file lạ |
| Q18 10/12 | E08 (ngưỡng median / mức conditional-mean ở 1 bit) áp ngưỡng 1 bit lên **mọi** chiều cho cả pca_qaware, trong khi pca_qaware có phân bổ bit hỗn hợp (0–3 bit/chiều) → so sánh hai mã khác nhau; dbp ra 0.625 so với 0.865 và t2i ra +0.02 giả | Biến thể của một bộ mã phải giữ nguyên phân bổ bit (`e.bits`); chỉ đổi đúng một yếu tố. Kiểm tra `len(set(e.bits)) == 1` trước khi áp biến thể dành cho mã 1 bit đồng đều |
| Q19 10/12 | Lặp lại lỗi đo recall sau rerank: N05/N08 gọi `recall_rows(I[:, :L], gt, 10)`, mà `recall_rows` cắt danh sách về k cột đầu → mọi L cho cùng recall@10 (đã từng sửa ở L bằng `in_list` nhưng không ghi quy tắc nên tái phạm ở N) | Quy tắc: `recall_rows(found, gt, k)` chỉ dùng khi `found` đã là top-k cuối cùng (sau rerank). Muốn "true top-k nằm trong danh sách L" thì dùng `hits_in`/`in_list`. Trước smoke: `grep -n "recall_rows(I\[:, :L"` và mọi slice dài hơn k |
| Q20 10/12 | Nhánh "cùng bộ nhớ" không cùng bộ nhớ: Q03/R02 gắn thêm hệ số thực từng item vào nhánh "thêm bit"; S04/S05 so stack (có hệ số) với uniform không có hệ số → "lợi ích" thực ra là của hệ số, không được tính bit. Kết quả smoke đã bị diễn giải sai | Mỗi nhánh phải ghi `bits_total` gồm cả side info; nhánh so sánh phải có cùng quyền chọn calibration (cùng tập ứng viên). Dùng `val0` (không số thực theo item) khi so cùng bộ nhớ |
