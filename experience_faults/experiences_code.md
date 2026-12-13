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
| Q21 10/12 | Thêm một dòng ghi chẩn đoán (`self.base`) vào `CTiers.choose_cal` SAU khi smoke đã chạy, chỉ smoke lại 5 hướng; P07 dựng `CTiers.__new__` (không có `base`) → hỏng trên Kaggle (dbp) sau 22 phút. P07 còn dùng lại một đối tượng cho nhiều bộ mã → cache lựa chọn calibration có thể cũ | Sửa lớp dùng chung (CTiers, Ctx, helper) → smoke lại MỌI hướng import nó (`grep -l CTiers dirs_*.py`), không chỉ vài hướng; thuộc tính mới đọc bằng `getattr(..., default)`; cache phải khoá theo cả bộ mã, không chỉ theo bits |
| Q22 10/12 | Tiêu chí giữ của họ X tính "retention" = gain_arm / gain_joint khi `abs(gain_joint) > 1e-4`; khi joint THUA iso (gain âm, như trên deep) tỉ số đảo dấu → nhánh thua nhiều hơn joint lại "đạt", nhánh tiến về iso lại "trượt". Smoke deep đã có số sai mà helper không thấy; review độc lập bắt được | Tỉ số so với một mức tăng chỉ định nghĩa khi mẫu số > 0 (`gain > eps`); khi mẫu ≤ 0 chuyển sang luật mất mát (`iso − arm ≤ ngưỡng`). Mọi `keep_pass` phải kèm cờ `keep_evaluable` (không có phần nào đo được thì không được "đạt"). Mỗi file hướng mới phải qua một review độc lập trước khi đẩy lên Kaggle |
| Q23 10/12 | W09/W10 tách tập giữ lại cố định `R[:50k]` / `R[50k:]`: khi smoke n < 60k thì tập giữ lại rỗng → r² = 1, MSE NaN, không báo lỗi | Tách theo tỉ lệ (5/6 khớp, 1/6 giữ lại), không theo số cố định; assert tập giữ lại không rỗng |
| Q24 10/12 | `aggregate_dirs.load` giữ file "đầy đủ hơn" (nhiều dòng hơn) khi một khoá xuất hiện hai lần → bản chạy lại sau khi sửa lỗi (có thể ít dòng hơn) bị bản lỗi cũ che mất | Khoá trùng giữ file MỚI NHẤT (mtime); kiểm tra một khoá đã chạy lại có cột mới (vd `uniform_cal` của S04) trước khi viết kết quả |
| Q25 10/12 | K06 và U07 lấy mẫu cố định `rng.choice(C.n, 30000, replace=False)`. Khi smoke có n nhỏ hơn 30000 thì báo `ValueError: Cannot take a larger sample than population`. Đây là cùng loại lỗi với Q12 (top-K) và Q23 (tách tập cố định) | Mọi kích thước con cố định (mẫu, top-K, tập giữ lại) viết thành `min(size, n)` hoặc theo tỉ lệ. Khi review, grep `choice(`, `[:50`, `[:30`, `topk(` |
| Q26 11/12 | `aggregate_dirs.py` tự cắt `sys.argv`, nên `--help` hoặc thiếu tham số thì báo `IndexError`. Đây là **tái phạm** lỗi CLI của `publish_dataset.py` (D-row "CLI luôn dùng argparse"): quy tắc đã ghi nhưng file viết sau không được rà lại | Đã đổi sang argparse. Khi ghi một quy tắc code, grep ngay **mọi file hiện có** vi phạm (`grep -n "sys.argv\[" -r experiments kaggle_ops`), không chỉ sửa file gây lỗi |
| Q27 10–11/12 | Phân tích nhanh bằng Python một lần đoán tên trường của JSON/NPZ/state: `KeyError: 'lo'` (aggregate có `ci_lo`), `KeyError: '…_rt is not a file in the archive'` (npz), và **tái phạm 11/12** `KeyError: 'slug'` khi đếm state orchestrator | Trước khi phân tích một file, in schema của một bản ghi (`print(list(r.keys()))` hoặc `z.files`), rồi mới viết truy vấn |
| Q28 10/12 | Container agent thiếu thư viện mà Kaggle có (scipy/matplotlib/torch/faiss/sklearn/pyarrow/kaggle). Chạy `pytest` test_core thì `No module named 'qvs'`, vì test được viết để chạy như script, không qua pytest | Trước khi dùng thư viện cục bộ, chạy `python3 -c "import X"`. Đọc dataset parquet trên Kaggle, hoặc chuyển đổi bằng numpy. Chạy test đúng cách README ghi (`python3 tests/…py`) |

## Q29. Đệm 0 ở cuối khi d không chia hết số không gian con (12/12/2026)
- Lỗi: PQ/AVQ (`dirs_w.pq_baselines`, bản đầu của `dirs_aa`) đệm 0 vào cuối vector cho đủ bội số của số không gian con, nên có không gian con toàn 0: byte được tính nhưng không mang thông tin (B=1.5: msm/hpq phí 8/72 byte; B=3 ~11%). Baseline bị thiệt khi so "cùng byte". Lặp lại R3 S3.
- Cách tránh: chia d thành nsub nhóm floor/ceil(d/nsub) chiều thật (không đệm); assert không có không gian con rỗng. Mọi so sánh cùng byte ở B lẻ phải kiểm tra điều này. W20 vòng 3 ở B=1.5/3 bị ảnh hưởng: không trích các điểm đó làm kết luận.

## Lỗi script vặt khi đọc state/kết quả (12/12/2026)
- `st["sessions"]` có phiên **không có** `slug`/`t_push`: phiên `planned` chưa đẩy, hoặc đã đưa về `planned`. Luôn dùng `s.get("slug")`, `s.get("t_push")` (KeyError 'slug' / 't_push' xảy ra 2 lần).
- File `dir_<ID>_<data>_s<seed>.json` là **list** các dòng (dict), không phải dict: lọc theo khoá `contrast`/`verdict`, đừng gọi `.get` trên cả file.
- `observed.jsonl`: khoá đầy đủ có dạng `directions --data dbp --dir V01 --seed 0 --nitems 300000`, tức `--nitems` đứng **sau** `--seed` ở vòng 3 và **trước** ở smoke. Regex phải chịu được cả hai thứ tự.
- `aggregate_dirs.py --fams` so khớp bằng `in` trên chuỗi, nên `--fams AAABACADAE` lọc được họ hai chữ cái.
- **`aggregate_dirs.py --fams` so khớp `in` cũng bắt họ MỘT chữ cái** (13/12): `--fams AAABACADAE` chứa các chữ A–E, nên r4.json kéo theo 149 khoá sót của vòng 1 (A01–E10) cùng 200 khoá smoke. Khi tổng hợp phải lọc lại theo tiền tố hai chữ cái (ví dụ regex `^(AA|AB|AC|AD|AE)\d`) hoặc sửa `--fams` thành danh sách tách dấu phẩy.
- **Lỗi rút từ audit transcript 13/12 (chưa ghi trước đó):**
  - `qvs/sa.py topk`: `ValueError: could not broadcast (512,22) into (512,100)` khi số ứng viên của một khối < k (10/12, D08). Luôn cấp phát `min(k, số ứng viên)` hoặc pad bằng -inf; thuộc cùng loại lỗi "K/mẫu cố định lớn hơn n" (Q12, Q25).
  - Chèn dòng vào dict bằng script `s.index(a)`/`s.index("\n", i)` khi phần tử dict trải nhiều dòng → `SyntaxError: positional argument follows keyword argument` (11/12, `sa_runs/data.py`). Sau mọi lần sửa file bằng script phải `python3 -m py_compile <file>` trước khi chạy tiếp.
  - `make_jobs.py ... | head` → `BrokenPipeError` và lệnh treo hết 120 s timeout (11/12). Ghi ra file rồi mới `head`, hoặc dùng `wc -l`.
  - Container không có `numba` (11/12): `dirs_ad.py` phải tự chuyển sang nhánh numpy khi import lỗi (đã làm như vậy); test cục bộ chỉ kiểm nhánh numpy, nhánh numba chỉ được kiểm trên Kaggle.
  - `ModuleNotFoundError: No module named 'experiments'` khi chạy script sinh job từ thư mục khác gốc repo (12/12). Chạy bằng `python3 -m experiments...` từ gốc repo hoặc đặt `PYTHONPATH=<repo>`.
  - Gate tự động nhận cả hàng của phiên lỗi giữa chừng (13/12, review CK vòng 5): các kiểm tra `assert` làm job dừng mà không ghi hàng `parity_ok=False`, nên file dở dang chỉ còn các hàng đạt và gate có thể PASS (2/9 arm parity vẫn PASS). Nguyên tắc: hàm gate phải kiểm **đủ bộ** hàng dự kiến (mọi arm × B × batch) và trả `evaluable=False` nếu thiếu; ghi hàng kết quả kiểm tra TRƯỚC khi `assert`. Áp dụng cho mọi `gate_*` (MA, MS, DR, BF, TH).
  - Đo thời gian đa luồng khi phiên/lõi bị chia (13/12): điểm 2–4 luồng chậm 10–100× do helper khác chiếm lõi. Job đo tốc độ (CK02/CK03) chạy `lanes=1`, ghi cột `load1`.

## 2026-12-13 — Gói code Kaggle bỏ sót file `.cpp`
- Lỗi: `build_cpu._files` chỉ đóng gói `.py/.json/.yaml/.txt/.sh`; kernel C++ (`qvs/kernels/qdot.cpp`) không lên Kaggle → 5 phiên CK (15 job) rc=1 `FileNotFoundError` sau ~10 phút.
- Sửa: thêm `.cpp/.c/.h/.hpp` vào danh sách đuôi; đặt lại phiên về `planned` để orchestrator đẩy lại.
- Quy tắc: khi thêm loại file nguồn mới (C/C++, dữ liệu nhỏ), kiểm tra `list(_files([...]))` có chứa nó trước khi đẩy.

## 2026-12-13 — Gate TH lặp lại lỗi "1 ô là đủ đánh giá"
- Lỗi: `gate_th` coi claim là evaluable khi có 1 ô → job chết giữa chừng vẫn PASS (lặp lại bài học gate CK/BF).
- Sửa: gate đòi đủ bộ hàng kỳ vọng mỗi (data, n, seed, B), thiếu → evaluable=False + danh sách `missing`.
- Quy tắc: mọi gate mới phải có hàm `expected_keys` + kiểm tra đầy đủ trước khi chấm ngưỡng.
- Smoke cục bộ: `out_dir()` ghi vào `./sa_out` nếu không đặt `JOB_OUT` → luôn đặt `JOB_OUT=$SP/...` để không làm bẩn repo.
