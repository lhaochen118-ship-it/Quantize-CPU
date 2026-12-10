# 02. Lấy GPU RTX PRO 6000 / L4 x4 trên Kaggle

> **Quy tắc của dự án này (người dùng chốt 10/12/2026): chỉ chạy GPU bằng RTX PRO 6000 hoặc L4 x4. KHÔNG fallback xuống
> T4.** Hết số lần thử của RTX rồi L4 → job **failed**, báo người dùng quyết định (đổi giờ, đổi tài khoản, chờ hạn mức).
> Không tự chuyển T4, không tự chuyển CPU. P100 không dùng.
>
> T4 x2 chỉ còn xuất hiện trong tài liệu này để **nhận diện khi Kaggle âm thầm cho T4** (bẫy §3) – đó là lỗi, phải
> cancel + push lại, không phải một lựa chọn.

## 1. Bảng tier (đo thật 03/12/2026)

| Tier | `machine_shape` | `competition_sources` | Phần cứng thật | Hàng đợi |
|---|---|---|---|---|
| RTX PRO 6000 Blackwell | `"NvidiaRtxPro6000"` | `["generalist-gaming-agent"]` (hạn 01/03/2027) | 1 GPU 96 GB, bf16 ~420 TFLOPS, 48 vCPU, ~190 GB RAM, torch 2.11 + cu130 | trung vị push→GPU_OK ~76–83 s, max ~550–690 s (107 lần OK); 0–6 phút với 14 kernel, ≤ 13 phút với 38 kernel cùng lúc |
| L4 x4 | `"NvidiaL4"` (**không** phải `NvidiaL4x4`) | `["gemma-4-developer-agent"]` (đã quá hạn 02/12 nhưng vẫn chạy) | 4 × L4 ~22 GB mỗi cái (4 vùng riêng, không gộp), PCIe không NVLink, 48 vCPU, 189 GB RAM | ≤ 10 phút, trung vị ~73 s |
| ~~T4 x2~~ (không dùng) | – | – | 2 × Tesla T4, 4 vCPU: dấu hiệu bị hạ cấp âm thầm | – |

- Biến thể cũ (`automation/make_meta.py` của nhánh hmm-2nd-idea, 10/2026): RTX = `NvidiaRtxPro6000` +
  `arc-prize-2026-arc-agi-3` + **bắt buộc** `docker_image` BYOD ghim (`gcr.io/kaggle-private-byod/python@sha256:…`).
  Bản 12/2026 dùng `generalist-gaming-agent`, không cần `docker_image`. Đây là phương án dự phòng nếu grant hiện tại hết
  hiệu lực; mọi grant đều có hạn chót → **kiểm lại tên grant còn hiệu lực cho dự án mới** (canary `gpu_probe`).
- Hạn của grant L4 ghi khác nhau giữa các nguồn: 25/11/2026 (nhánh cũ) và "quá hạn 02/12 nhưng vẫn chạy" (nhánh core).
  Không có bằng chứng sau 08/12 → **canary trước mỗi đợt**.
- Tài liệu cũ có chỗ ghi `"NvidiaL4x4"` (và `make_meta.py` cũ dùng nó): **sai**. Mọi script đã chạy thật đều dùng
  `"NvidiaL4"` + `enable_internet: false` (kernel có grant L4 không có internet).
- Tài khoản chưa xác minh số điện thoại không được cấp GPU. Tài khoản mới: chạy `gpu_probe` một lần trước khi giao việc.
- Cách chép cấu hình thật của một notebook chạy được GPU trên web:
  `kag.sh <acc> kernels pull <owner>/<slug> -p D -m` → đọc `machine_shape`, `competition_sources`, `docker_image`.
  Metadata `accelerator` trong file `.ipynb` tải về **bị bỏ qua** khi push bằng CLI; chỉ `kernel-metadata.json` quyết định phần cứng.

## 2. Metadata mẫu

```json
{"id": "acc/slug", "title": "slug", "code_file": "run.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_tpu": false, "enable_internet": false,
 "dataset_sources": [], "kernel_sources": [], "model_sources": [],
 "competition_sources": ["generalist-gaming-agent"], "machine_shape": "NvidiaRtxPro6000"}
```

## 3. Bẫy chết người

1. **Thiếu grant → âm thầm hạ xuống T4** (kernel k07 xin `NvidiaL4` không grant, chạy trên T4). Không có lỗi nào.
   (Kernel không có `machine_shape` + `enable_gpu: true` cũng ra 2 × T4 mặc định – cách nhánh cũ xin T4.)
2. **Hai grant trong một kernel → T4 x2** (A96, 04/12): builder ghi sẵn grant L4 vào metadata gốc, hàm `stage()` lại
   **nối thêm** grant RTX thay vì thay thế → 29/29 kernel "RTX" chạy trên 2 × T4. Ban đầu đổ lỗi cho Kaggle; thực ra lỗi code mình.
   Sửa:
   ```python
   tier_comps = {t["competition"] for t in TIERS if t.get("competition")}
   comps = [c for c in (meta.get("competition_sources") or []) if c not in tier_comps]
   if tier.get("competition"): comps.append(tier["competition"])
   ```
   Quy tắc: trước mỗi đợt GPU và với kernel đầu tiên của mỗi builder mới, `kernels pull -m` kernel đã push và so
   `machine_shape` + `competition_sources` khớp **chính xác** tier đích; so tier yêu cầu với tên GPU thật trong ledger.
3. **~10 % phiên RTX/L4 lên máy không có GPU** (4 vCPU, `torch.cuda` = False) mà Kaggle vẫn báo COMPLETE.
   Sổ GPU: 22 lần `NO_GPU no CUDA device (torch_cuda=False, nvidia-smi=0, cpus=4)` trên ~130 lần chạy.
4. **Guard chỉ đếm số GPU là chưa đủ**: trong A96 tier RTX mong 1 GPU, nhận 2 × T4 → guard vẫn `GPU_OK`. Guard trong
   `tools/gpu_guard.py` / `kaggle_ops/gpu_guard.py` của repo này đã thêm tham số `expect_name` (`"RTX PRO 6000"`, `"L4"`)
   và dispatcher tự gọi `_gpu_guard(n, expect_name=...)` theo tier; thêm nữa dispatcher kiểm lại tên trong log
   (`wrong_gpu`) → 2 × T4 trên tier RTX là lỗi hạ tầng (cancel + push lại), không phải thành công.
5. Cùng model, khác loại GPU → số hơi khác (L4 vs RTX: cosine 0.990–0.9997, A84). Một phép so sánh phải lấy mọi dữ liệu
   từ **cùng một phần cứng / phần mềm**.
6. "FP32" trên L4/RTX (Ampere/Ada/Blackwell) **không phải FP32 thật**: PyTorch mặc định bật TF32 cho conv
   (`cudnn.allow_tf32=True`). Đặt FP32 thật làm mặc định; chỉ bật BF16/TF32 khi qua cổng kiểm (cos ≥ 0.999 so với FP32 thật
   và kết quả NN không đổi). Không dùng FP16 cho ViT (tràn số LayerNorm/attention). Rất quan trọng với dự án **quantize**:
   phải biết chính xác precision thực sự chạy.
7. Tài khoản "xấu" lặp lại NO_GPU (yeshenhi 4/4, mxuanquy 6/6) → rút khỏi vòng RTX/L4. Từ 30/10 nhánh cũ đã ghi hai tài
   khoản này xin L4 thì "rơi về CPU không báo lỗi" hoặc chạy rất chậm. Vì dự án này không dùng T4, chúng **không nhận việc
   GPU nào** (`kaggle_ops/config.json: gpu_excluded`), chỉ chạy CPU.
8. **Không bao giờ huỷ kernel RUNNING chỉ vì chưa thấy output** (28/10: quy tắc "RUNNING im 60 phút → restart" đã giết hai
   kernel khoẻ). Chỉ huỷ khi QUEUED quá hạn, hoặc khi đọc được log stream (`GetKernelSessionLogsStream`) có `NO_GPU`/sai GPU.

## 4. GPU guard (bắt buộc, chạy đầu tiên trong mọi kernel GPU)

`tools/gpu_guard.py` được **prepend** vào file code (với `.py`: sau các dòng `from __future__`; với notebook: thêm làm cell đầu):
- đọc `torch.cuda` (tên + số lượng), dự phòng `nvidia-smi --query-gpu=name --format=csv,noheader` (timeout 60 s);
- in `GPU_OK <tên1 | tên2> <số>` (flush) hoặc `NO_GPU <lý do>` rồi `sys.exit(97)`;
- ghi `/kaggle/working/gpu_guard.json` (ok, names, count, expect, cpus, utc).

Header do dispatcher chèn còn đặt `GPU_JOB_ID`, `GPU_TIER`, `GPU_JOB_PARAMS` (JSON) vào `os.environ` → một thư mục kernel
chạy được nhiều job tham số hoá; kernel đọc `GPU_TIER` để chọn batch / số worker mỗi GPU (ví dụ rtx bs 64 / 6 worker,
l4 bs 48 / 2).

Canary rẻ nhất: kernel `gpu_probe` (matmul fp64 2048² → `probe.json`).

## 5. Chính sách dispatcher GPU (đã kiểm chứng live)

- Thứ tự tier **RTX → L4**, 3 lần thử mỗi tier; hết 6 lần → job `failed` + báo cáo. **Không có tier T4** (code:
  `kaggle_ops/gpu_dispatch.py: TIERS`, test `test_stuck_fallback_chain` khẳng định RTX×3 → L4×3 → failed).
- Không thấy `GPU_OK` trong **10 phút** kể từ push → cancel bằng SDK `CancelKernelSession` + push lại. Poll lúc 60 s,
  rồi mỗi 90 s, cộng một lần đúng hạn chót.
- `NO_GPU` hoặc **GPU sai tên** (ví dụ Tesla T4 khi xin RTX/L4) → cancel + push lại ngay (tính là một lần thử).
- **Lỗi hạ tầng → push lại**: kẹt hàng đợi, NO_GPU, OOM máy, lỗi trước khi guard chạy, bị hủy từ ngoài.
- **Lỗi code → dừng, ghi `out/<job>/ERROR.log`, KHÔNG push lại**: traceback / exit ≠ 0 sau `GPU_OK`, `SyntaxError`,
  nguồn không hợp lệ, hết giờ chạy.
- `judge()` coi log có `NO_GPU` hoặc `gpu_guard.json` `ok:false` là lỗi hạ tầng **kể cả khi status COMPLETE**.
- `Maximum batch GPU session count` → tài khoản đó nghỉ 5 phút, job sang tài khoản khác (không tính là một lần thử).
- `must accept this competition's rules` → loại (tài khoản, tier) vĩnh viễn.
- Mỗi lần thử có **slug mới** `<tag>-<job>-<tier><k>` (ví dụ `w9c4-00-rtx1`) để không va chạm.
- Straggler (> 2 × trung vị thời gian chạy, hoặc > 2 × `expect_min`) → nhân bản một lần sang tài khoản khác; bản xong
  trước thắng, các bản khác bị hủy và không import.
- Lấy session id (SDK không có getter): gọi `DownloadKernelOutput(owner, slug, version)` với `allow_redirects=False`;
  header `Location` chứa `download_zip/<kernel_session_id>`, chạy được cả khi đang QUEUED. Id này dùng cho
  `GetKernelSessionLogsStream` (SSE khi đang chạy, JSON sau khi xong) và `CancelKernelSession`.
- Mỗi lần thử ghi một dòng vào `gpu_ledger.jsonl`: account, kernel, machine, tier, attempt, queue_s, run_s, outcome,
  reason, gpus, gpu_names, start_utc, wall_min.

## 6. Hạn mức và slot

- **2 phiên GPU / tài khoản**, RTX + L4 (và phiên "CPU trên VM L4") cộng chung. Nhiều agent chạy song song phải dùng
  **một sổ slot chung** `$SP/gpu_slots.json` khoá bằng `fcntl`; mục cũ > 12.5 h coi là stale; chỉ giải phóng khi Kaggle
  báo phiên đã kết thúc. Thiếu sổ chung → ~60 lần push fail vì tranh slot (A90).
- **30 GPU-giờ / tuần / tài khoản**, reset 00:00 UTC. L4 x4: 1 giờ wall = 4 GPU-giờ → ~7.5 giờ wall/tuần/tài khoản.
  Hạn mức **không đọc được qua API** → tự ghi sổ (`Σ wall × gpus / 60` trong 7 ngày). Hết hạn mức giữa đợt từng để lại
  151 job không được push (A97) → khi gặp `Maximum weekly GPU quota`, bỏ tài khoản đó khỏi pool 7 ngày (nhánh cũ làm vậy),
  chuyển job sang tài khoản còn hạn mức; hết hạn mức toàn pool → báo người dùng (job vốn cần GPU thì không tự đẩy xuống
  T4/CPU; chỉ job vốn chạy được trên CPU mới chuyển sang phiên CPU).
- Gặp `Maximum batch GPU session count` dù mình không chạy gì ở đó = tài khoản đang bị phiên khác (người khác/agent khác)
  dùng → bỏ qua tài khoản 5–15 phút. Kernel không phải của dự án mình (slug lạ trên tài khoản dùng chung): **không đụng**.
- **12 giờ / phiên** (cứng). Job ước 150 phút thực tế 560–720 phút → bị giết ở 12 h không ghi gì (A98).

## 7. Khi nào dùng loại máy nào

```
Việc có cần GPU không?  KHÔNG -> phiên CPU Kaggle
  có: chia được >= 4 phần độc lập (4 GPU)?  KHÔNG (một tiến trình) -> RTX PRO 6000 (1 GPU 96 GB)
    có: L4 x4 (kaggle_ops/multigpu) hoặc RTX (gộp càng nhiều task vào một phiên càng tốt)
RTX hết lượt thử -> L4 x4 (dispatcher tự làm). L4 hết lượt -> FAILED, báo người dùng. Không T4.
```

- L4 x4 ≈ 10–14 × một T4 (đo ở dự án trước: 10.3×, 14.4×; chỉ dùng để quy đổi ước lượng cũ). `wall ≈ T_mount + 2 phút +
  (Σ phút-công-việc trên L4 x4) × 1.3`; `GPU-giờ = 4 × wall` (`kaggle_ops/plan.py: plan_gpu`, trường `l4_min`).
- Lợi ích của L4 x4 là **wall-clock**, không phải tiết kiệm GPU-giờ. Việc một tiến trình trên L4 x4 = 3 GPU ngồi không mà
  vẫn tính hạn mức cả 4.
- Smoke test chạy thẳng trên **phần cứng đích** (RTX hoặc L4) với tập nhỏ (smoke trên T4 từng kẹt hàng đợi > 25 phút,
  L4 cấp sau ~4 phút). Thăm dò bằng **chính job thật của đợt** để đo thời gian/khung, RAM đỉnh dưới tải đầy.
- Hàng đợi không phải lúc nào cũng nhanh: 31/10 L4 QUEUED > 20 phút sau 4 lần huỷ/đẩy lại (caotienminh1, phuongnehe,
  phatle1578); RTX có lần xếp 21 phút (28/10). Phiên GPU thứ hai trên cùng tài khoản hay QUEUED lâu hơn → khi cần nhiều
  GPU cùng lúc, rải 1 phiên/tài khoản trước rồi mới lấp phiên thứ hai (người dùng 30/10 từng chọn lấp đủ 2 phiên/tài khoản;
  hỏi lại nếu cần ưu tiên số tài khoản ít).
- D26/D28: VM 48 vCPU của phiên L4/RTX là chỗ rẻ nhất cho job CPU rất nặng (runner CPU với ~44 tiến trình). Khi hết việc
  GPU, dùng slot GPU như VM 48 vCPU để giữ hàng đợi đầy.

## 8. Tối ưu bên trong một phiên đa GPU (L4 x4)

Thứ tự tối ưu: nền tảng → lập lịch → I/O → giải mã → tính toán; **batch tối ưu sau cùng** (k09 mất 17 phút mount dataset
trong khi tính toán chỉ 8.45 phút).

- **4 GPU = 4 máy độc lập**: mỗi GPU một tiến trình (`subprocess.Popen`, `CUDA_VISIBLE_DEVICES=i`), không `DataParallel`,
  không DDP cho suy luận, không `multiprocessing` fork với CUDA.
- **Hàng đợi file chung**: `todo/` → nhận việc bằng `os.rename` nguyên tử → `parts/<uid>.json` (ghi tạm rồi `os.replace`)
  → `done/`. Không chia cứng 4 phần. Số unit ≥ 10 × số worker; unit không < 30 s.
- Launcher giám sát mỗi 5 s: worker chết → thu hồi + respawn (≤ 2); im lặng > 900 s → kill; `nvidia-smi` mỗi 30 s.
- **Làm một lần ở tiến trình cha**: đọc trước trọng số (16 luồng) và ảnh (32 luồng; 5.6 GB trong 20 s) vào page cache;
  chép checkpoint vào `~/.cache/torch/hub/checkpoints` (không thì mỗi worker mất ~490 s, `torch.hub` chép 1 MB/s).
- Chỉ mount dataset cần thiết (mount 200 GB = +17 phút khởi động).
- Batch: **đo**, chọn batch nhỏ nhất đạt ≥ 97 % throughput đỉnh trong phần VRAM của worker. Đổi độ phân giải → dò lại
  batch (batch ∝ 1/(h·w)); giữ batch 64 khi tăng độ phân giải → CUDA OOM 5/8 kernel (R16).
- OOM: xoá cache, chia đôi batch, thử lại (≤ 6 lần) — **không** đánh dấu unit hỏng (A61: 291 unit bị đẩy vào `failed/`
  trong 30 s). Đặt `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Đo VRAM trên dataset có nhiều ảnh khác nhau nhất.
- Mọi lời gọi OpenCV RANSAC/PnP bọc `try/except` (A29: một cặp suy biến giết cả chunk).
- Việc lẫn CPU (RANSAC) → 2–3 worker mỗi GPU để GPU không chờ CPU (util 72–84 %).
- Không `.cpu()` sau mỗi model mỗi batch; một lần H2D; đệm batch cuối cho đủ kích thước.
- Kết quả không được phụ thuộc cách chia việc: test "3 worker = 1 worker", "unit 16 = unit 5".
- Output: vài file `.npy`/tar lớn trong `/kaggle/working` (≤ 20 GB), không hàng nghìn file nhỏ; manifest SHA-256.
- Bộ lọc đường dẫn phải chính xác: `/stereo_centre` từng khớp nhầm `segmentation_masks_small/stereo_centre` → dữ liệu rác
  mà không lỗi (A95). Luôn có known-answer check (ví dụ so lại một chỉ số với số đã biết) trước khi dùng output.
