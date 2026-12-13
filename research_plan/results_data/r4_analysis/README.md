# Phân tích vòng 4 (13/12/2026)

Script nháp mà agent phụ dùng để viết `research_plan/RESULTS_R4.md`. Chúng đọc `r4.json` (giải nén `../r4.json.gz`) và file npz theo query (dataset Kaggle `nhatlong1103/qsa-perquery-npz`; lúc chạy thì nằm ở `$SP/w1/k/**`). Đường dẫn trong script trỏ vào scratchpad cũ; khi chạy lại phải sửa đường dẫn.

| File | Nội dung |
|---|---|
| `load.py` | nạp r4.json, hàm `rows(did, data, seed)`, chỉ lấy khoá full của 5 họ AA–AE (`isfull`: dbp_n300000, dbp_n100000 chỉ cho AA02/06/09/14) |
| `inv.py` → `inv.txt` | kiểm kê cột và giá trị của từng hướng (seed 0) |
| `keys.txt` | danh sách khoá (data, seed) mỗi hướng trong r4.json, gồm cả khoá vòng 1 sót A01–E10 và smoke |
| `con.py` → `c_AA01.txt` | các dòng contrast của một hướng: a, b, Δ, Δ từng seed, dấu theo seed, `bits_total` hai bên |
| `aa20.py` | in dòng `summary=final` của AA20 theo data × B × seed |
| `pool.py` → `pool.txt` | **claim chính**: AA20 gộp 5 seed từ npz theo query; Δ r10 so với best/AVQ/OPQ/joint κ_val; CI bootstrap theo query (q) và query+seed (qs), Δ từng seed, số seed đảo dấu |
| `trend.py` | in các dòng tóm tắt (point/trend/lopo/lodo/selector…) của một hướng |
| `sanity.py` | quét NaN, recall ngoài [0,1], lệch `bits_total`, arm bị bỏ qua |
| `sm.py` | in các cột chọn lọc của một hướng ở seed 0, có bộ lọc |
