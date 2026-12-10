# 03. Quy tắc GPU: RTX ↔ L4, T4 cho tài khoản T4

**Người dùng chốt 10/12/2026.** Code thực thi: `kaggle_ops/gpu_dispatch.py`; tham số ở `kaggle_ops/config.json`; test ở `kaggle_ops/tests/test_gpu_dispatch.py`.

## Vòng lặp cho việc GPU lớn

```
RTX PRO 6000: push -> chờ tối đa 15 phút thấy GPU_OK
   không thấy -> cancel + push lại; tối đa 5 lần
   5 lần đều không được -> PREFLIGHT: kiểm code + metadata xem có lỗi gì không
        có lỗi -> dừng job (code_error, ERROR.log), sửa code rồi chạy lại
        không lỗi -> sang L4
L4 x4: push -> chờ tối đa 15 phút; không thấy -> cancel + push lại; tối đa 5 lần
   5 lần đều không được -> quay lại vòng RTX (cycle + 1)
```

- Một lần thử thất bại = không có `GPU_OK` sau 15 phút, **hoặc** `NO_GPU`, **hoặc** GPU sai tên (ví dụ T4 khi xin RTX). Không có GPU hoặc sai GPU thì cancel và push lại ngay, không đợi đủ 15 phút.
- Lỗi **code** (traceback sau `GPU_OK`, SyntaxError) → dừng ngay, không push lại.
- Preflight cũng chạy **một lần trước lần push đầu** của mỗi job, để code hỏng không tốn giờ GPU nào.
- Preflight kiểm: `kernel-metadata.json` đọc được; `machine_shape` đúng tier; **đúng một** grant competition (A96); `enable_gpu`; guard có đúng số lượng và tên GPU; code biên dịch được; script ≤ ~1 MiB; nguồn dạng `owner/slug`.
  - Preflight **không** chạy code. Lỗi logic chỉ lộ ra ở canary (xem `02_CODE_TOI_UU_CHINH_XAC.md`).
- `gpu_max_cycles = 0` nghĩa là lặp đến khi xong. Đặt số dương (CLI `--max-cycles N`) để dừng sau N vòng và báo lại.

| Tier | `machine_shape` | Grant | GPU (guard kiểm tên) |
|---|---|---|---|
| rtx | `NvidiaRtxPro6000` | `generalist-gaming-agent` | 1 × "RTX PRO 6000" |
| l4 | `NvidiaL4` | `gemma-4-developer-agent` | 4 × "L4" |
| t4 | `NvidiaTeslaT4` | không có | 2 × "T4" |

## T4 x2: chỉ ở yeshenhi và mxuanquy

- **Chỉ hai tài khoản** `yeshenhi` và `mxuanquy` có T4 x2 (`config.json: t4_only`). Chúng không bao giờ nhận RTX/L4, các tài khoản khác không bao giờ nhận T4.
- Việc **chạy được trên T4 x2, không cần GPU lớn** → đánh dấu `"t4_ok": true` trong job (CLI: `--t4-ok`). Những job này được ưu tiên giao cho hai tài khoản T4 trước (cũng 15 phút × 5 lần).
- T4 đầy (2 phiên × 2 tài khoản = 4 phiên):
  - Job `t4_ok` chỉ chuyển sang RTX/L4 khi một slot GPU lớn **đang trống mà không job lớn nào chờ** (`t4_overflow`).
  - Job nhỏ không bao giờ chiếm chỗ của job lớn.
- Job nào là `t4_ok`:
  - vừa 16 GB VRAM mỗi GPU (hoặc chia được ra 2 GPU);
  - chạy được với FP32 hoặc FP16 (T4 không có BF16 thật, BF16 bị giả lập nên chậm ~7×);
  - 4 vCPU đủ (T4 x2 chỉ có 4 vCPU; việc nặng CPU không đưa lên T4, A82);
  - thời gian chạy ước trên T4 < 12 h. L4 x4 ≈ 10–14 × một T4.
- Chưa kiểm live: `NvidiaTeslaT4` là tên dùng ở nhánh core. Nhánh cũ xin T4 bằng cách bỏ `machine_shape`. Chạy `gpu_probe --t4-ok` trên hai tài khoản này trước đợt đầu.

## Giới hạn không đổi

- 2 phiên GPU / tài khoản (mọi tier cộng chung, **kể cả phiên CPU chạy trên VM L4 của orchestrate**); 30 GPU-giờ / tuần / tài khoản (L4 x4 tính 4 GPU-giờ mỗi giờ); 12 h / phiên.
- Dispatcher tự bỏ qua tài khoản sắp hết hạn mức tuần (ledger + phiên đang chạy + `expect_min` của job). Luôn ghi `expect_min` cho job GPU để phép tính này đúng. Ngày reset hạn mức chưa xác minh → mặc định cửa sổ trượt 7 ngày (`gpu_quota_reset_weekday` = null).
- Gặp `Maximum weekly GPU quota` → bỏ tài khoản đó khỏi pool; hết hạn mức toàn pool → báo người dùng.
- Trước mỗi đợt: chạy `gpu_probe` trên pool (grant còn hiệu lực? tài khoản mới đã xác minh số điện thoại?).

## Lệnh

```bash
python3 -m kaggle_ops.gpu_dispatch run --state $SP/gpu_w1.json --jobs jobs_gpu.json --pool all --out $SP/gpu_out --tag w1
```

```bash
python3 -m kaggle_ops.gpu_dispatch run --state $SP/probe_t4.json --kdir kaggle_ops/gpu_probe --pool yeshenhi,mxuanquy --t4-ok --tag probet4 --out $SP/probe_out
```

`jobs_gpu.json`: `[{"id": "j01", "kdir": "kernels/x", "t4_ok": false, "expect_min": 30, "params": {...}}]`.
