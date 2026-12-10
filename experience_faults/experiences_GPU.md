# Lỗi đã mắc: GPU (RTX / L4 / T4, guard, hạn mức, precision)

Mỗi dòng là thời gian đã mất thật. Thêm lỗi mới theo mẫu trong `experience_faults/README.md`.

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Sự cố → quy tắc

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| A96 | 29/29 kernel "RTX" chạy trên 2 × T4: metadata mang **hai** competition grant (L4 + RTX) do code `stage()` nối thay vì thay thế | Mỗi kernel đúng một grant của tier đích; `kernels pull -m` kiểm kernel đầu của mỗi builder; guard kiểm tên GPU; loại trừ code mình trước khi đổ cho Kaggle |
| k07 | Xin `NvidiaL4` không grant → âm thầm chạy T4 | Grant bắt buộc; cell đầu in "requested vs actual" |
| A82 | ~10 % phiên RTX/L4 không có GPU mà vẫn COMPLETE; fallback T4 (4 vCPU) làm job nặng CPU chạy rất chậm | `gpu_guard` exit 97 → push lại. Việc lớn không bao giờ xuống T4; T4 chỉ cho job `t4_ok` trên 2 tài khoản T4 |
| A91a/A94a | Tài khoản yeshenhi 4/4, mxuanquy 6/6 phiên RTX/L4 không có GPU; bản T4 chạy > 5 h không xong | Theo dõi sức khoẻ GPU từng tài khoản; hai tài khoản này chỉ nhận job `t4_ok` (`t4_only`) |
| A93/A97/A99f | Hết hạn mức 30 GPU-giờ/tuần giữa đợt → 151 job không push được | Ghi sổ GPU-giờ; kiểm hạn mức trước khi mở phiên; hết hạn mức → chuyển sang CPU |
| A98 | Job ước 150 phút thật 560–720 phút → bị giết ở 12 h, không ghi gì | Ghi kết quả chính trước phần phụ; checkpoint; canary đo thời gian cấu hình mới |
| A84 | Cùng model, L4 vs RTX cho descriptor khác (cos ≥ 0.990) | Một phép so sánh dùng một phần cứng |
| R18 | "FP32" trên L4 thật ra là TF32 | Đặt FP32 thật; BF16/TF32 chỉ qua cổng kiểm |
| R16/A61 | Tăng độ phân giải giữ batch → CUDA OOM; OOM bị coi là unit hỏng → 291 unit vào `failed/` trong 30 s | Batch ∝ 1/(h·w), dò lại; OOM → chia đôi batch và thử lại |
| R9 | Smoke trên T4 kẹt hàng đợi > 25 phút | Smoke trên phần cứng đích, tập nhỏ |
| A65 | L4 phụ thuộc một cuộc thi có hạn chót | Kế hoạch GPU trước hạn; canary `gpu_probe` trước mỗi đợt; phương án dự phòng là grant RTX khác (`arc-prize-2026-arc-agi-3` + `docker_image`), KHÔNG phải T4; hết cách → báo người dùng |

## Bẫy chết người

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
   `kaggle_ops/gpu_guard.py` của repo này đã thêm tham số `expect_name` (`"RTX PRO 6000"`, `"L4"`, `"T4"`)
   và dispatcher tự gọi `_gpu_guard(n, expect_name=...)` theo tier; thêm nữa dispatcher kiểm lại tên trong log
   (`wrong_gpu`) → 2 × T4 trên tier RTX là lỗi hạ tầng (cancel + push lại), không phải thành công.
5. Cùng model, khác loại GPU → số hơi khác (L4 vs RTX: cosine 0.990–0.9997, A84). Một phép so sánh phải lấy mọi dữ liệu
   từ **cùng một phần cứng / phần mềm**.
6. "FP32" trên L4/RTX (Ampere/Ada/Blackwell) **không phải FP32 thật**: PyTorch mặc định bật TF32 cho conv
   (`cudnn.allow_tf32=True`). Đặt FP32 thật làm mặc định; chỉ bật BF16/TF32 khi qua cổng kiểm (cos ≥ 0.999 so với FP32 thật
   và kết quả NN không đổi). Không dùng FP16 cho ViT (tràn số LayerNorm/attention). Rất quan trọng với dự án **quantize**:
   phải biết chính xác precision thực sự chạy.
7. Tài khoản "xấu" lặp lại NO_GPU (yeshenhi 4/4, mxuanquy 6/6) → rút khỏi vòng RTX/L4. Từ 30/10 nhánh cũ đã ghi hai tài
   khoản này xin L4 thì "rơi về CPU không báo lỗi" hoặc chạy rất chậm. Người dùng 10/12/2026: hai tài khoản này **chỉ có T4 x2** → chỉ nhận job `t4_ok` (GPU nhỏ), được ưu tiên giao trước; không bao giờ nhận RTX/L4 (`kaggle_ops/config.json: t4_only`).
8. **Không bao giờ huỷ kernel RUNNING chỉ vì chưa thấy output** (28/10: quy tắc "RUNNING im 60 phút → restart" đã giết hai
   kernel khoẻ). Chỉ huỷ khi QUEUED quá hạn, hoặc khi đọc được log stream (`GetKernelSessionLogsStream`) có `NO_GPU`/sai GPU.
