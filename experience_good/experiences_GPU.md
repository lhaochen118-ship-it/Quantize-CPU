# Cách làm hay: GPU RTX PRO 6000 / L4 x4 / T4 x2 trên Kaggle

> Quy tắc bắt buộc hiện hành: `quy_tac_toi_uu/03_QUY_TAC_GPU.md`. File này là kiến thức nền + cách làm đã kiểm chứng.

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Bảng tier (đo thật 03/12/2026)

| Tier | `machine_shape` | `competition_sources` | Phần cứng thật | Hàng đợi |
|---|---|---|---|---|
| RTX PRO 6000 Blackwell | `"NvidiaRtxPro6000"` | `["generalist-gaming-agent"]` (hạn 01/03/2027) | 1 GPU 96 GB, bf16 ~420 TFLOPS, 48 vCPU, ~190 GB RAM, torch 2.11 + cu130 | trung vị push→GPU_OK ~76–83 s, max ~550–690 s (107 lần OK); 0–6 phút với 14 kernel, ≤ 13 phút với 38 kernel cùng lúc |
| L4 x4 | `"NvidiaL4"` (**không** phải `NvidiaL4x4`) | `["gemma-4-developer-agent"]` (đã quá hạn 02/12 nhưng vẫn chạy) | 4 × L4 ~22 GB mỗi cái (4 vùng riêng, không gộp), PCIe không NVLink, 48 vCPU, 189 GB RAM | ≤ 10 phút, trung vị ~73 s |
| T4 x2 | `"NvidiaTeslaT4"` (chưa kiểm live; nhánh cũ: bỏ `machine_shape` + `enable_gpu: true` = T4 mặc định) | không có | 2 × Tesla T4 16 GB, 4 vCPU; **chỉ trên yeshenhi, mxuanquy** cho job `t4_ok`. Trên tài khoản khác, thấy T4 = bị hạ cấp âm thầm (lỗi) | – |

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

## Metadata mẫu

```json
{"id": "acc/slug", "title": "slug", "code_file": "run.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_tpu": false, "enable_internet": false,
 "dataset_sources": [], "kernel_sources": [], "model_sources": [],
 "competition_sources": ["generalist-gaming-agent"], "machine_shape": "NvidiaRtxPro6000"}
```

## GPU guard (bắt buộc, chạy đầu tiên trong mọi kernel GPU)

`kaggle_ops/gpu_guard.py` được **prepend** vào file code (với `.py`: sau các dòng `from __future__`; với notebook: thêm làm cell đầu):
- đọc `torch.cuda` (tên + số lượng), dự phòng `nvidia-smi --query-gpu=name --format=csv,noheader` (timeout 60 s);
- in `GPU_OK <tên1 | tên2> <số>` (flush) hoặc `NO_GPU <lý do>` rồi `sys.exit(97)`;
- ghi `/kaggle/working/gpu_guard.json` (ok, names, count, expect, cpus, utc).

Header do dispatcher chèn còn đặt `GPU_JOB_ID`, `GPU_TIER`, `GPU_JOB_PARAMS` (JSON) vào `os.environ` → một thư mục kernel
chạy được nhiều job tham số hoá; kernel đọc `GPU_TIER` để chọn batch / số worker mỗi GPU (ví dụ rtx bs 64 / 6 worker,
l4 bs 48 / 2).

Canary rẻ nhất: kernel `gpu_probe` (matmul fp64 2048² → `probe.json`).

## Chính sách dispatcher GPU (đã kiểm chứng live)

- Quy tắc hiện hành (người dùng 10/12/2026, chi tiết `quy_tac_toi_uu/03_QUY_TAC_GPU.md`): RTX 15 phút × 5 lần → preflight
  kiểm code → L4 15 phút × 5 lần → quay lại RTX. Job `t4_ok` → T4 x2 trên yeshenhi/mxuanquy trước.
  (Dự án trước: RTX → L4 → T4, 3 lần mỗi tier, 10 phút.)
- Không thấy `GPU_OK` trong **15 phút** kể từ push → cancel bằng SDK `CancelKernelSession` + push lại. Poll lúc 60 s,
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

## Hạn mức và slot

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

## Khi nào dùng loại máy nào

```
Việc có cần GPU không?  KHÔNG -> phiên CPU Kaggle
  có: chia được >= 4 phần độc lập (4 GPU)?  KHÔNG (một tiến trình) -> RTX PRO 6000 (1 GPU 96 GB)
    có: L4 x4 (kaggle_ops/multigpu) hoặc RTX (gộp càng nhiều task vào một phiên càng tốt)
  việc GPU nhỏ (vừa 2 x T4 16 GB, không cần bf16) -> đánh dấu t4_ok -> T4 x2 của yeshenhi / mxuanquy trước
RTX 15' x 5 -> preflight -> L4 15' x 5 -> lại RTX (dispatcher tự làm). Việc lớn không bao giờ xuống T4.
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

## Tối ưu bên trong một phiên đa GPU (L4 x4)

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

## Bổ sung từ nhánh cũ

_Nguồn: HMM-Develop nhánh `hmm-2nd-idea` + `hmm-navigation-5` (28/10–11/11/2026)._


- L4 thật (đo 30/10–07/11):
  - 4 × L4 23 GB, 48 vCPU, RAM 188–197 GB, `/kaggle/working` 20 GB, torch 2.11 + CUDA 13.
  - Kiểm GPU thật bằng `torch.cuda.get_device_properties(i).name` cho mọi `i` (guard đã làm việc này).
- Grant và tên `machine_shape`: xem phần "Bảng tier" ở đầu file này. Tóm tắt:
  - `NvidiaL4x4` là tên sai; đúng là `NvidiaL4`.
  - Kernel có grant L4 không có internet.
  - Bộ RTX cũ (`arc-prize-2026-arc-agi-3` + `docker_image` BYOD) là phương án dự phòng.
- Hàng đợi có lúc chậm:
  - 31/10: L4 QUEUED > 20 phút sau 4 lần đẩy lại.
  - RTX từng xếp hàng 21 phút.
  - Phiên GPU thứ hai trên cùng tài khoản hay QUEUED lâu hơn phiên thứ nhất.
- Tài khoản chưa xác minh số điện thoại không được cấp GPU → chạy `gpu_probe` cho mỗi tài khoản mới.
- Tài khoản `mucnokieu`: GPU hay bị người khác dùng → nhánh cũ chỉ dùng tài khoản này cho CPU.
- Sức chứa đo được:
  - Một phiên L4 (189 GB) chạy tối đa 12 job Boreas 8448 chiều; 23 job → OOM rc −9.
  - Một phiên CPU 30 GB chạy tối đa 2 job (1 job khi bản đồ lớn).
  - Nên đo RAM đỉnh bằng **chính job thật** trước đợt lớn.
- Chạy lại cùng job trên GPU khác bản cũ ≤ 0.004 mỗi run. Cache float32 so với float64 lệch ở biên ngưỡng. Với dự án quantize: ghi rõ precision và so sánh trên cùng phần cứng.
- Lịch sử tài khoản có L4 / hết quota (30/10 → 11/11) chỉ để tham khảo; trạng thái hiện tại phải đo lại bằng `gpu_probe`.
  - Ngày 05/11, 16 tài khoản cùng hết quota tuần.
  - Quota tuần là nút cổ chai thật khi chạy nhiều đợt L4 liên tiếp.

## Cách làm mới (10/12/2026)

- **T4 cho việc nhỏ, tràn sang GPU lớn chỉ khi GPU lớn đang rảnh**: job `t4_ok` vào T4 của yeshenhi/mxuanquy trước. Khi T4 đầy, job chỉ lấy slot RTX/L4 nếu không job lớn nào chờ. Kết quả: không lãng phí slot nào, việc lớn không bị chặn. Test: `test_t4_accounts`.
- **Vòng RTX ↔ L4 có preflight ở giữa**: sau 5 lần RTX thất bại thì kiểm code trước khi đổi phần cứng. Lỗi của mình (như A96) bị bắt ở đây, không bị đổ cho Kaggle.
- **Hạn mức tuần tính từ ledger** (10/12/2026): dispatcher cộng giờ chạy sau `GPU_OK` × số GPU của tier (L4 x4 = 4) trong cửa sổ tuần, cộng phiên đang chạy, cộng nhu cầu job (`expect_min`); tài khoản vượt 30 h bị bỏ qua. Hết tài khoản thì job chờ, không đốt lượt thử RTX/L4. Code: `gpu_dispatch.quota_used`, `week_start`.
