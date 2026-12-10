# kaggle_ops — điều phối nhiều tài khoản Kaggle (CPU + GPU RTX / L4 x4)

Bộ công cụ này được chuyển từ HMM-Develop (`research/sched/`, `kaggle/cpu/`, `kaggle/l4x4/`, `kaggle/gpu_guard.py`, `hmmloc/exp/par.py`).
- Đã bỏ phần riêng của HMM: registry, `sources.py`, lightglue.
- Quy tắc bắt buộc: `quy_tac_toi_uu/`. Bài học: `experience_good/`, `experience_faults/` (đọc `CLAUDE.md` ở gốc repo trước).
- **Chưa chạy thật trên Kaggle sau khi port.** Mới chạy test giả lập (xem cuối file).

## Quy tắc GPU của dự án này (người dùng chốt 10/12/2026)

**RTX PRO 6000 và L4 x4 cho việc lớn. T4 x2 chỉ trên 2 tài khoản chỉ-có-T4 (`yeshenhi`, `mxuanquy`).** Chi tiết: `quy_tac_toi_uu/03_QUY_TAC_GPU.md`.

| Tier | `machine_shape` | Grant (đúng 1 competition) | Số GPU | Guard kiểm tên | Tài khoản |
|---|---|---|---|---|---|
| `rtx` | `NvidiaRtxPro6000` | `generalist-gaming-agent` | 1 | `RTX PRO 6000` | mọi tài khoản GPU lớn |
| `l4` | `NvidiaL4` | `gemma-4-developer-agent` | 4 | `L4` | mọi tài khoản GPU lớn (trừ `no_rules.l4`) |
| `t4` | `NvidiaTeslaT4` | không | 2 | `T4` | chỉ `t4_only` |

- Vòng xin GPU lớn: RTX chờ **15 phút** không có `GPU_OK` → huỷ, đẩy lại; **5 lần**. Rồi **preflight** (kiểm code/metadata/guard). Rồi L4 15 phút × 5. Rồi quay lại RTX (`gpu_max_cycles` 0 = lặp tới khi xong).
- Job đánh dấu `--t4-ok` (vừa 2×T4, không cần GPU lớn) được giao cho tài khoản T4 trước. Chỉ tràn sang RTX/L4 khi T4 đầy **và** slot lớn đang rảnh, không job lớn nào chờ (`t4_overflow`).
- Preflight cũng chạy một lần trước lần push đầu tiên. Code hỏng → job `code_error`, có `ERROR.log`, không tốn giờ GPU.
- `gpu_guard` kiểm cả **số lượng** và **tên** GPU. Dispatcher kiểm lại tên trong log (`wrong_gpu`): xin RTX mà nhận 2×T4 (A96) là lỗi hạ tầng → huỷ, đẩy lại.
- **Hạn mức 30 GPU-giờ/tuần/tài khoản** (L4 x4 tính 4 GPU-giờ mỗi giờ): API không đọc được, nên dispatcher cộng ledger `state/gpu_ledger.jsonl` + phiên đang chạy, bỏ qua tài khoản mà `đã dùng + expect_min × số GPU > 30`. Không tài khoản nào còn hạn mức → job chờ, không đốt lượt thử.
- Phiên CPU-trên-VM-L4 của `orchestrate.py` và phiên của `gpu_dispatch.py` dùng chung 2 slot GPU: orchestrate đọc sổ `$SP/gpu_slots.json`, dispatcher đọc state của orchestrate.
- Mọi tham số nằm trong `config.json` (`gpu_week_quota_h`, `gpu_quota_reset_weekday`, `gpu_wait_min`, `gpu_attempts_per_tier`, `gpu_max_cycles`, `t4_only`, `t4_overflow`).

## Thành phần

| File | Vai trò |
|---|---|
| `config.json` | Thứ tự tài khoản (chỉ username), loại trừ GPU, `no_rules`, số slot, cổng API. **Xác nhận với người dùng trước đợt đầu.** |
| `accounts.py` | Đọc config cùng `$SP/secrets/accounts.tsv` (chỉ cột username). |
| `kag.sh` | `kag.sh <acc> <lệnh kaggle…>`: lấy token của tài khoản rồi gọi CLI; không bao giờ in token. Copy vào `$SP/kag.sh`. |
| `costs.py` | Mô hình thời gian và RAM: số đo trong `state/observed.jsonl` > ước lượng của job > trung vị module > mặc định. |
| `plan.py` | Chia job thành các phiên CPU: LPT, phiên riêng cho job dài, lấp đầy tài khoản trước rồi mới sang tài khoản mới (`cpu_priority`, `plan_eps`). `--l4` dùng thêm VM L4 x4 (48 vCPU). |
| `orchestrate.py` | Chạy kế hoạch trực tuyến: lấp slot trống, poll thích ứng, cổng API dùng chung, có thể resume, retry 1 lần, phụ thuộc `after`. |
| `cpu_runner/build_cpu.py` | Dựng một kernel CPU: đóng gói code, chạy `lanes` job song song, ghi `cpu_manifest.json`. |
| `collect.sh` | Tải output của kernel CPU rồi merge (idempotent). Hook dự án tuỳ chọn qua `MERGE_CMD`. |
| `gpu_dispatch.py` | Mọi kernel GPU đều đi qua đây: chọn tier, gắn guard, re-push khi lỗi hạ tầng, sổ slot dùng chung, ledger, nhân bản job chậm. |
| `gpu_guard.py` | Được chèn vào đầu mọi kernel GPU. In `GPU_OK <names> <n>`, hoặc in `NO_GPU …` rồi exit 97. |
| `gpu_probe/` | Kernel thăm dò nhỏ: kiểm nhanh tài khoản và tier trước đợt lớn. |
| `multigpu/` | Runner dùng hết 4 GPU của phiên L4 (hàng đợi file, NG×WPG worker, hồi sinh worker chết, merge có kiểm tra). |
| `par.py` | `pmap`: song song trong một job, kết quả giống hệt chạy tuần tự (fork pool, phục hồi khi worker chết). |
| `publish_dataset.py` | Lưu kết quả/dataset tái sử dụng thành dataset **public** trên `nhatlong1103` (bận thì `yuan1103`), ghi vào `DATASETS.md`. `--dry-run` để kiểm trước. |

## Cách dùng nhanh

```bash
export SP=/tmp/claude-0/s/<id>/scratchpad
```

```bash
mkdir -p $SP/secrets && chmod 700 $SP/secrets
```

Tạo `$SP/secrets/accounts.tsv` (`username<TAB>KGAT_…`) rồi `chmod 600`. Người dùng tự dán token vào file; không dán vào chat.

```bash
cp kaggle_ops/kag.sh $SP/kag.sh && chmod +x $SP/kag.sh
```

Thăm dò GPU trên mọi tài khoản trước đợt lớn:

```bash
python3 -m kaggle_ops.gpu_dispatch run --state $SP/probe.json --kdir kaggle_ops/gpu_probe --pool all --tag probe --out $SP/probe_out
```

Lập kế hoạch rồi chạy một đợt CPU:

```bash
python3 -m kaggle_ops.plan jobs.jsonl $SP/plan.json --sources owner/dataset
```

```bash
python3 -m kaggle_ops.orchestrate $SP/plan.json $SP/orch --wave w1 --kag $SP/kag.sh --code kaggle_ops,src
```

Chạy các job GPU:

```bash
python3 -m kaggle_ops.gpu_dispatch run --state $SP/gpu_w1.json --jobs jobs_gpu.json --pool all --out $SP/gpu_out --tag w1
```

```bash
python3 -m kaggle_ops.gpu_dispatch status --state $SP/gpu_w1.json
```

Định dạng job CPU (JSONL), mỗi dòng một job:

```json
{"cmd": "src.exp.run cfgA --seed 0", "sources": "owner/dataset", "pin": null, "key": "run cfgA", "est_min": 12, "mem_gb": 4, "par_fraction": 0.9, "after": []}
```

## Test (không gọi Kaggle)

```bash
python3 kaggle_ops/tests/test_par.py
```

```bash
python3 kaggle_ops/tests/test_gpu_dispatch.py
```

```bash
python3 kaggle_ops/tests/test_sched.py
```

```bash
python3 kaggle_ops/multigpu/test_runner_local.py
```

```bash
python3 kaggle_ops/tests/test_publish_dataset.py
```

`test_sched` mất khoảng 2–3 phút vì orchestrator chạy theo thời gian thực đã thu nhỏ.

## Bảo mật

- Token chỉ nằm trong `$SP/secrets/accounts.tsv` (chmod 600). Không commit, in, log, lưu vào memory, hay dán vào chat.
- Trước mỗi commit chạy `git grep -n KGAT_`; kết quả phải rỗng.
- Không tự chấp nhận luật cuộc thi thay người dùng. `no_rules` chỉ ghi nhận tài khoản nào chưa chấp nhận.
