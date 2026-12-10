# Cách làm hay: chia luồng / song song (trong job, trong phiên, đa GPU)

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## C3 — Song song bên trong một job (chính xác từng bit)

- Dò lưới / các phép tính độc lập → `pmap` bằng pool **fork** (tiến trình con thừa hưởng dữ liệu đã nạp qua copy-on-write).
- Chọn kết quả **theo đúng thứ tự cũ, cùng phép so sánh chặt** (`argmin_first`) → lựa chọn y hệt vòng lặp tuần tự.
- Bật bằng biến môi trường (dự án trước: `HMMLOC_PAR=k`); runner đặt `OMP_NUM_THREADS = vCPU // (làn × k)`.
- A92: một worker fork bị OOM kill làm `multiprocessing.Pool` **chờ mãi** (13 phiên treo > 9 h, không output). Sửa: phát
  hiện worker chết → chạy lại phần còn lại với một nửa số worker (vẫn bit-exact), `oom_score_adj=1000` cho worker,
  giới hạn ipar ≤ vCPU, heartbeat mỗi 10 phút ra log.
- Mọi tối ưu tốc độ phải có test hồi quy bit-exact (song song = tuần tự).
- Không chia tập test của một ô ra nhiều phiên khi chỉ số cần toàn bộ tập (bootstrap, CI): chỉ song song phần tính độc lập.

```python
def pmap(fn, items):
    items = list(items); n = min(workers(), len(items))
    if n <= 1: return [fn(x) for x in items]
    import multiprocessing as mp
    global _FN, _ITEMS; _FN, _ITEMS = fn, items
    try:
        with mp.get_context("fork").Pool(n) as pool:
            return pool.map(_call, range(len(items)), chunksize=1)
    finally:
        _FN = _ITEMS = None

def argmin_first(grid, values):          # FIRST strict minimum in grid order = rule of the serial loop
    best = None
    for g, v in zip(grid, values):
        if best is None or v < best[0]: best = (v,) + tuple(g)
    return best
```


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

## Code sẵn

- `kaggle_ops/par.py`: `pmap` (fork pool, kết quả giống hệt tuần tự, phục hồi worker chết) + `argmin_first`.
- `kaggle_ops/multigpu/`: NG × WPG worker, hàng đợi file, hồi sinh worker, merge có kiểm tra thiếu/trùng.

## Job dùng BLAS (không dùng `par.pmap`) trong `cpu_runner` (10/12/2026, hướng SA)

- `cpu_runner` đặt `OMP/OPENBLAS/MKL_NUM_THREADS = vCPU // (lanes × ipar)`. Planner cho job dài chạy một mình với `ipar = 4`, nên job chỉ dùng BLAS (GEMM top-K, encode) sẽ chỉ còn **1 luồng** trên phiên 4 vCPU: phí 3/4 phiên.
- Cách đã dùng: `experiments/vector_search/sa_runs/__init__.py` nhân số luồng với `JOB_PAR` **trước khi numpy được import** (gói `__init__` chạy trước module khi gọi `python -m`).
- Hằng số tốn thời gian tính lặp ở mọi job (bảng clip Gauss 8 bit: 35 s) thì cache thành `.json` trong code pack (được ship vì `build_cpu` gói cả `.json`) và có unit test so với bản tính lại.
