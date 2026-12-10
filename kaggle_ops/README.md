# kaggle_ops — điều phối nhiều tài khoản Kaggle (CPU)

Bộ công cụ này được chuyển từ HMM-Develop (`research/sched/`, `kaggle/cpu/`, `kaggle/l4x4/`, `kaggle/gpu_guard.py`, `hmmloc/exp/par.py`).
- Đã bỏ phần riêng của HMM: registry, `sources.py`, lightglue.
- Quy tắc bắt buộc: `quy_tac_toi_uu/`. Bài học: `experience_good/`, `experience_faults/` (đọc `CLAUDE.md` ở gốc repo trước).
- **Chưa chạy thật trên Kaggle sau khi port.** Mới chạy test giả lập (xem cuối file).

## Phạm vi

Repo này chỉ chạy CPU. Phần GPU (`gpu_dispatch`, `gpu_guard`, `gpu_probe`, `multigpu`, quy tắc GPU) đã bỏ; bản gốc còn trên nhánh `query-aware`. `plan.py --l4` và phiên `l4` của `orchestrate.py` (việc CPU trên VM L4) vẫn còn trong code nhưng không dùng.

## Thành phần

| File | Vai trò |
|---|---|
| `config.json` | Thứ tự tài khoản (chỉ username), `no_rules`, số slot, cổng API. **Xác nhận với người dùng trước đợt đầu.** |
| `accounts.py` | Đọc config cùng `$SP/secrets/accounts.tsv` (chỉ cột username). |
| `kag.sh` | `kag.sh <acc> <lệnh kaggle…>`: lấy token của tài khoản rồi gọi CLI; không bao giờ in token. Copy vào `$SP/kag.sh`. |
| `costs.py` | Mô hình thời gian và RAM: số đo trong `state/observed.jsonl` > ước lượng của job > trung vị module > mặc định. |
| `plan.py` | Chia job thành các phiên CPU: LPT, phiên riêng cho job dài, lấp đầy tài khoản trước rồi mới sang tài khoản mới (`cpu_priority`, `plan_eps`). `--l4` dùng thêm VM L4 x4 (48 vCPU). |
| `orchestrate.py` | Chạy kế hoạch trực tuyến: lấp slot trống, poll thích ứng, cổng API dùng chung, có thể resume, retry 1 lần, phụ thuộc `after`. |
| `cpu_runner/build_cpu.py` | Dựng một kernel CPU: đóng gói code, chạy `lanes` job song song, ghi `cpu_manifest.json`. |
| `collect.sh` | Tải output của kernel CPU rồi merge (idempotent). Hook dự án tuỳ chọn qua `MERGE_CMD`. |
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

Lập kế hoạch rồi chạy một đợt CPU:

```bash
python3 -m kaggle_ops.plan jobs.jsonl $SP/plan.json --sources owner/dataset
```

```bash
python3 -m kaggle_ops.orchestrate $SP/plan.json $SP/orch --wave w1 --kag $SP/kag.sh --code kaggle_ops,src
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
python3 kaggle_ops/tests/test_sched.py
```

```bash
python3 kaggle_ops/tests/test_publish_dataset.py
```

`test_sched` mất khoảng 2–3 phút vì orchestrator chạy theo thời gian thực đã thu nhỏ.

## Bảo mật

- Token chỉ nằm trong `$SP/secrets/accounts.tsv` (chmod 600). Không commit, in, log, lưu vào memory, hay dán vào chat.
- Trước mỗi commit chạy `git grep -n KGAT_`; kết quả phải rỗng.
- Không tự chấp nhận luật cuộc thi thay người dùng. `no_rules` chỉ ghi nhận tài khoản nào chưa chấp nhận.
