# kaggle_ops — điều phối nhiều tài khoản Kaggle (CPU + GPU RTX / L4 x4)

Bộ công cụ này được chuyển từ HMM-Develop (`research/sched/`, `kaggle/cpu/`, `kaggle/l4x4/`, `kaggle/gpu_guard.py`, `hmmloc/exp/par.py`).
- Đã bỏ phần riêng của HMM: registry, `sources.py`, lightglue.
- Bài học và lý do của từng quy tắc nằm ở `experience/` (đọc `experience/README.md` trước).
- **Chưa chạy thật trên Kaggle sau khi port.** Mới chạy test giả lập (xem cuối file).

## Quy tắc GPU của dự án này (người dùng chốt 10/12/2026)

**Chỉ dùng RTX PRO 6000 và L4 x4. Không có fallback xuống T4.**

| Tier | `machine_shape` | Grant (đúng 1 competition) | Số GPU | Guard kiểm tên |
|---|---|---|---|---|
| `rtx` | `NvidiaRtxPro6000` | `generalist-gaming-agent` | 1 | `RTX PRO 6000` |
| `l4` | `NvidiaL4` | `gemma-4-developer-agent` | 4 | `L4` |

- Mỗi tier được thử 3 lần, theo thứ tự `rtx` → `l4`.
- Hết lượt thì job ở trạng thái **failed** và được báo lại. Dispatcher không tự chuyển sang T4 hay CPU; người dùng quyết định.
- `gpu_guard` kiểm cả **số lượng** và **tên** GPU. Dispatcher kiểm lại tên trong log (`wrong_gpu`).
  - Vì vậy trường hợp A96 (xin RTX nhưng nhận 2×T4) bị coi là lỗi hạ tầng: huỷ kernel rồi đẩy lại, không bao giờ coi là thành công.
- Các tài khoản trong `config.json: gpu_excluded` (chỉ có T4 hoặc không có GPU) không nhận việc GPU nào.

## Thành phần

| File | Vai trò |
|---|---|
| `config.json` | Thứ tự tài khoản (chỉ username), loại trừ GPU, `no_rules`, số slot, cổng API. **Xác nhận với người dùng trước đợt đầu.** |
| `accounts.py` | Đọc config cùng `$SP/secrets/accounts.tsv` (chỉ cột username). |
| `kag.sh` | `kag.sh <acc> <lệnh kaggle…>`: lấy token của tài khoản rồi gọi CLI; không bao giờ in token. Copy vào `$SP/kag.sh`. |
| `costs.py` | Mô hình thời gian và RAM: số đo trong `state/observed.jsonl` > ước lượng của job > trung vị module > mặc định. |
| `plan.py` | Chia job thành các phiên CPU: LPT, phiên riêng cho job dài, ít tài khoản nhất có thể (eps 5 %). `--l4` dùng thêm VM L4 x4 (48 vCPU). |
| `orchestrate.py` | Chạy kế hoạch trực tuyến: lấp slot trống, poll thích ứng, cổng API dùng chung, có thể resume, retry 1 lần, phụ thuộc `after`. |
| `cpu_runner/build_cpu.py` | Dựng một kernel CPU: đóng gói code, chạy `lanes` job song song, ghi `cpu_manifest.json`. |
| `collect.sh` | Tải output của kernel CPU rồi merge (idempotent). Hook dự án tuỳ chọn qua `MERGE_CMD`. |
| `gpu_dispatch.py` | Mọi kernel GPU đều đi qua đây: chọn tier, gắn guard, re-push khi lỗi hạ tầng, sổ slot dùng chung, ledger, nhân bản job chậm. |
| `gpu_guard.py` | Được chèn vào đầu mọi kernel GPU. In `GPU_OK <names> <n>`, hoặc in `NO_GPU …` rồi exit 97. |
| `gpu_probe/` | Kernel thăm dò nhỏ: kiểm nhanh tài khoản và tier trước đợt lớn. |
| `multigpu/` | Runner dùng hết 4 GPU của phiên L4 (hàng đợi file, NG×WPG worker, hồi sinh worker chết, merge có kiểm tra). |
| `par.py` | `pmap`: song song trong một job, kết quả giống hệt chạy tuần tự (fork pool, phục hồi khi worker chết). |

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

`test_sched` mất khoảng 2–3 phút vì orchestrator chạy theo thời gian thực đã thu nhỏ.

## Bảo mật

- Token chỉ nằm trong `$SP/secrets/accounts.tsv` (chmod 600). Không commit, in, log, lưu vào memory, hay dán vào chat.
- Trước mỗi commit chạy `git grep -n KGAT_`; kết quả phải rỗng.
- Không tự chấp nhận luật cuộc thi thay người dùng. `no_rules` chỉ ghi nhận tài khoản nào chưa chấp nhận.
