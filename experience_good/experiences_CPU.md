# Cách làm hay: điều phối CPU và chia task cho nhiều tài khoản Kaggle

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._


Mục tiêu: giảm **makespan** (thời gian từ lúc bắt đầu tới khi có kết quả cuối) mà **không đổi bất kỳ con số kết quả nào**.
Mọi tối ưu chỉ đổi *nơi* và *cách* chạy, không đổi *phép tính*.

## Tài nguyên

| Tài nguyên | Số lượng | Mỗi đơn vị |
|---|---|---|
| Phiên CPU Kaggle | 5 / tài khoản (19 tài khoản → 95 phiên cùng lúc) | 4 vCPU, ~30 GB RAM (dùng 26 GB), không internet (không pip), ≤ 12 h (lập kế hoạch ≤ 11 h) |
| VM của phiên L4 x4 / RTX | 2 / tài khoản (chung slot GPU) | 48 vCPU, 189 GB RAM (dành 12 GB), tốn GPU-giờ |
| Container điều phối (phiên Claude) | 1 | 4 vCPU, có thể restart bất cứ lúc nào, đĩa có hạn |
| API Kaggle | giới hạn theo IP | một cổng chung cho mọi tiến trình |

Khởi động một phiên CPU ~3 phút; mỗi lần push ~8 s (push tuần tự). VM L4: overhead hàng đợi + boot + mount ~2–6 phút.

## Mười ba nguyên tắc bất biến

| # | Nguyên tắc | Bằng chứng |
|---|---|---|
| 1 | Makespan bị chặn dưới bởi job dài nhất → rút ngắn job dài (song song trong job) quan trọng hơn mọi cách sắp xếp | job dài nhất 112–167 phút trong khi đa số < 10 phút |
| 2 | Song song bằng **tiến trình**, không bằng luồng BLAS | 4 luồng BLAS 199.5 s vs 1 luồng 203.4 s; 4 tiến trình 64.7 s (3.1×), giống hệt từng bit |
| 3 | Không để vCPU rảnh: `làn × ipar = vCPU` | cách cũ 2 job / 4 vCPU = bỏ phí 50 % lõi |
| 4 | LPT (dài trước) ở cả 3 cấp: job trong phiên, phiên trong hàng đợi, phiên trên tài khoản | mô phỏng 126 → 66–68 phút |
| 5 | Dữ liệu quyết định ai chạy được: tài khoản khác chỉ mount được **dataset public** | |
| 6 | Gói job theo nguồn dữ liệu để mỗi phiên mount ít nhất | mount 200 GB = +17 phút |
| 7 | Không vượt 5 phiên CPU / tài khoản; đẩy phiên mới đúng lúc có slot | |
| 8 | RAM là ràng buộc cứng: job nặng chạy một mình | 2 job lớn / 30 GB → OOM kill rc −9 (R15) |
| 9 | Job rất ngắn có sẵn dữ liệu chạy tại chỗ; job ngắn trên Kaggle được gom lại | khởi động 3 phút > việc vài giây |
| 10 | Đường ống chồng lấp: CPU bắt đầu ngay khi dữ liệu của nó sẵn sàng | |
| 11 | Một đợt = một commit; ghi commit + mã băm code vào từng kết quả | 195 run từng mang `git_commit = "nogit"` (A36) |
| 12 | Mọi thứ chạy lại được sau restart: trạng thái trên đĩa, ghi nguyên tử, merge idempotent | |
| 13 | Tiết kiệm tài khoản khi người dùng yêu cầu (D16): ít tài khoản/phiên nhất đạt ≤ 1.05 × tốt nhất. Khi người dùng cho phép dùng hết (D29) thì lấp mọi tài khoản nếu nhanh hơn | |

## C0 — Phân loại việc ngay từ đầu

| Loại | Đặt ở đâu | Không được |
|---|---|---|
| GPU chia được ≥ 4 phần | L4 x4 / RTX | dồn vào 1 GPU, 3 GPU ngồi không |
| GPU nhỏ, vừa 2 × T4 | T4 x2 trên yeshenhi/mxuanquy (`t4_ok`) | chiếm RTX/L4 khi việc lớn đang chờ |
| GPU một tiến trình, lớn | RTX 1 GPU (L4 x4 nếu RTX hết lượt) | chiếm L4 x4 (3 GPU rảnh) |
| CPU dài (≥ 20 phút) | phiên CPU **solo**, song song trong job; rất nặng → VM 48 vCPU của L4/RTX | chạy cục bộ |
| CPU ngắn (2–20 phút) | phiên CPU **nhiều làn** (4 job cùng lúc) | mỗi job một phiên |
| Rất ngắn (≤ 2 phút), dữ liệu có sẵn tại chỗ | container điều phối, 4 tiến trình × 1 luồng | đẩy lên Kaggle |
| Thống kê, bảng, merge | container | — |

**D36 (người dùng chốt sau sự cố A73):** mọi thí nghiệm / pilot > 2 ô chạy trên Kaggle CPU song song, **không bao giờ** trên
container cục bộ. Cục bộ chỉ: code, test, kiểm ≤ 2 ô. Script phải có CLI theo từng ô ngay từ đầu
(`python -m <module> <sub> <ds> <cfg>`) để dispatch được. Brief agent phụ theo đúng quy tắc này.
(A73: pilot 20–60 ô bị giao cho 2 agent chạy cục bộ ước 1–3 h trong khi 95 phiên Kaggle đang rảnh.)

## C1 — Mô hình chi phí (học từ số đo, không đoán)

Nguồn ưu tiên: `observed.jsonl` (số đo của chính runner: wall, RAM đỉnh, thời gian mount) → thời gian trong registry → prior bảo thủ.

```
t(ipar) = t1 × ((1 − f) + f / ipar)        # f = phần việc song song hoá được (ví dụ dò lưới 0.9)
m(ipar) = m1 × (1 + 0.5 × (ipar − 1))       # RAM mỗi tiến trình con (ước lượng tới khi đo được)
```

- A57: trộn wall-time của run song song với ước lượng tuần tự → đánh giá thấp ~2× (dự 97, thật 132–146 phút).
  Phải quy đổi wall song song về tuần tự trước khi học: `t1 = wall / ((1−f) + f/ipar)`. Sau sửa: dự 157, thật 153.
- A98: cấu hình nặng mới sai ~4× (150 phút ước → 560–720 phút) → job bị giết ở 12 h. Với cấu hình mới: canary đo thật,
  hệ số an toàn, checkpoint.
- A81: job ước lượng vượt giới hạn phiên CPU làm planner crash (`min()` rỗng) → ném `Infeasible`, chuyển job sang VM L4.

## C4 — Gói job vào phiên CPU

- Job dài (t1 ≥ 20 phút) → **phiên solo**, 1 làn, `ipar` lớn nhất RAM còn vừa (thử 4, 2, 1).
- Job còn lại → nhóm theo (nguồn dữ liệu, số làn theo RAM, tài khoản bị ghim) → xếp LPT vào phiên 4 làn sao cho thời gian
  phiên ≤ mục tiêu T. Thử T ∈ {5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 360} phút, giữ T có makespan mô phỏng nhỏ nhất
  (hoà → ít phiên hơn). Thử cả phương án có / không có phiên solo.
- Ràng buộc: `làn × ipar ≤ vCPU`; Σ RAM job đồng thời ≤ 30 − 4 GB; thời gian phiên ≤ 11 h.
- Trong phiên: runner chạy job LPT trên các làn (`ThreadPoolExecutor(lanes)`), mỗi job là subprocess trong **bản sao code
  riêng** (tránh đua run-id), đo wall + RAM đỉnh cây tiến trình từ `/proc`, ghi `cpu_manifest.json` (rc, wall_min, peak_rss_gb,
  build_commit, code_sha), `oom_suspect = rc in (-9, 137)`.
- Mixed plan (D38): job nặng → VM 48 vCPU của L4/RTX (ipar ~15, ≤ 3 làn, `mem_calib` 0.65), job nhẹ → phiên CPU 4 vCPU.
  Không ép mọi job vào phiên 4 vCPU.

## C5 — Chia phiên cho tài khoản

- Mô phỏng sự kiện của orchestrator: phiên được push **tuần tự** (~8 s/lần), dài trước; mỗi phiên vào tài khoản có slot
  trống sớm nhất; hoà → giữ tài khoản chủ của việc bị ghim, rồi theo thứ tự ưu tiên; phiên có dữ liệu bị ghim chỉ vào tài khoản chủ.
- Chọn số tài khoản: với k = 1…N tài khoản đầu của danh sách ưu tiên, tính makespan; lấy mức tốt nhất làm sàn; chọn
  **k nhỏ nhất rồi ít phiên nhất** có makespan ≤ (1 + eps) × sàn. `eps = 0` khi người dùng muốn nhanh nhất (D38).
- Kết quả thật (227 job):

| Cách chia | Tài khoản | Phiên | Makespan |
|---|---|---|---|
| Cũ: 2 job/phiên, không song song trong job, thứ tự registry, round-robin, đẩy tất cả một lúc | 14 (19 cũng chỉ 118.8 phút) | 122 | **126.4 phút** |
| Mới: song song trong job + gói LPT + mô phỏng + gỡ ghim dữ liệu | **4** | **39** | **65.5 phút** |

- Trước khi gỡ ghim (22 job chỉ chạy được ở tài khoản chủ dữ liệu private): 1 → 227, 2 → 117, 3 → 94, 4 → 91, 5+ → 82 phút.
  Ghim dữ liệu làm makespan 65 → 82 phút. Thêm tài khoản **không** nhanh hơn khi sàn là job dài nhất.

## C7 — Đường ống GPU → CPU (chồng lấp)

```
GPU phiên 1 (PUBLIC, dữ liệu X) ── COMPLETE ──> phiên CPU của X (nguồn = owner/slug, "after": [owner/slug]) chạy ngay
GPU phiên 2 (PUBLIC, dữ liệu Y) ────── COMPLETE ──────> phiên CPU của Y chạy ngay
Job CPU không phụ thuộc GPU mới: chạy NGAY từ t = 0
```

- Kernel GPU có output mà job CPU tài khoản khác cần → **public**. Hoặc tải output → version mới của **cùng** dataset public
  (không tạo dataset mới, để nguồn của job không đổi).
- Xếp phiên GPU sao cho dữ liệu có nhiều việc CPU phía sau nhất xong trước.
- Tự động nối stage (D38c): stage 2 do script đẩy khi output cuối của stage 1 về, không chờ người poll.

## C8 — Orchestrator trực tuyến (một bộ điều phối duy nhất cho mỗi đợt)

1. **Lấp slot**: mỗi tick đẩy phiên dài nhất đã sẵn sàng vào tài khoản ưu tiên cao nhất còn slot; không bao giờ push nhiều hơn số slot trống.
2. **Poll thích nghi**: `next_poll = now + max(60 s, min(600 s, 0.25 × thời gian còn lại ước tính))`; ≤ 30 lệnh status/phút tổng.
3. **Xong thì thu ngay** + merge idempotent.
4. **Lỗi → thử lại một lần ở tài khoản khác** (OOM → tách job thành phiên solo); lỗi lần 2 → `failed` + báo cáo.
5. **Resume**: trạng thái ghi nguyên tử (`tmp` + `os.replace`) sau mỗi thay đổi; chạy lại đúng lệnh cũ → gắn lại phiên đang chạy,
   không push trùng (đã test 42/42 phiên).
6. A76: orchestrator **đóng băng danh sách tài khoản** vào file state ở lần chạy đầu → sửa plan sau đó không có tác dụng.
   Đặt `accounts_used` trước lần chạy đầu; muốn đổi thì sửa **file state**.
7. Đẩy push bị từ chối (hết slot, 400, quota) → đánh dấu tránh tài khoản đó trong đợt, thử tài khoản khác.
8. Dữ liệu chưa sẵn sàng → dùng trường `"after"`: phiên chỉ được push khi mọi kernel phụ thuộc COMPLETE (poll ≤ 1 lần/phút).

## Nhiều agent chạy song song

- Mỗi agent / mỗi track được **giao tài khoản CPU riêng** để orchestrator không giành slot của nhau (D30). Slot GPU dùng sổ
  chung có khoá (xem 02). A91b: VM L4 của track này giữ slot GPU của track kia ~1 h.
- Một cổng API dùng chung (≥ 1.5 s giữa 2 lệnh mọi tiến trình). Với 7 agent: poll trễ ~30 phút so với kernel đã xong (A90).
  Về sau người dùng giới hạn **tối đa 2 agent**.
- File dùng chung (registry `runs.jsonl`) cần khoá `fcntl` khi merge (A91c: merge đồng thời làm mất dòng).
- Không chạy 2 orchestrator cho cùng một đợt (A97: đua nhau → phải kill một, nhận lại phiên của nó).

## Runbook một đợt CPU

```bash
export SP=<scratchpad>                                   # bắt buộc (A74)
python3 tests/<core tests>.py && python3 <sched>/test_sched.py
git status --short <code lõi>/                           # phải sạch: một đợt = một commit
python3 <sched>/plan.py jobs_w1.txt $SP/plan_w1.json --eps 0 --l4      # in makespan mới so với cách cũ
python3 <sched>/orchestrate.py $SP/plan_w1.json $SP/orch --wave w1 --kag $SP/kag.sh --scratch $SP   # chạy nền
# trong 5 phút: kiểm MỘT kernel tồn tại và log job đang chạy (A74)
grep -E "push|done|error|FAILED|finished" $SP/orch_w1.log
```
