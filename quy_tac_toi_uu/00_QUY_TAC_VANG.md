# 00. Quy tắc vàng (đọc trước khi chạy bất cứ thứ gì trên Kaggle)

Tóm tắt từ `experience_good/`, `experience_faults/`. Quy tắc tối ưu mới của người dùng (10/12/2026) ở các file 01–06 cùng thư mục; khi mâu thuẫn, file 01–06 thắng.

**Token & tài khoản**
1. Token chỉ nằm trong `$SP/secrets/accounts.tsv` (`username<TAB>KGAT_...`, `chmod 600`, trong scratchpad, ngoài repo). Mọi lệnh Kaggle đi qua `kag.sh <acc> ...`. Không bao giờ commit / in / log / dán token vào chat. Grep `KGAT_` trước mỗi commit.
2. `export SP=...` trước khi chạy orchestrator. Thiếu `SP` → mọi lệnh fail mà vẫn tưởng "pushed" (A74, mất 50 phút, 68 phiên ma).
3. Token mất khi container/scratchpad mất → mỗi phiên mới phải cấp lại. Mọi thứ đáng giữ phải nằm trên git hoặc Kaggle dataset.

**GPU**
4. Xin GPU = `machine_shape` **+ đúng MỘT competition grant**: RTX PRO 6000 = `NvidiaRtxPro6000` + `generalist-gaming-agent`; L4 x4 = `NvidiaL4` (không phải `NvidiaL4x4`) + `gemma-4-developer-agent`. T4 x2 = `NvidiaTeslaT4`, không grant, **chỉ trên yeshenhi / mxuanquy**. Thiếu grant hoặc **hai grant cùng lúc** → Kaggle âm thầm cho T4 x2 (A96: 29/29 kernel "RTX" chạy trên T4) → đó là lỗi, guard + dispatcher bắt và push lại. Grant có hạn chót: kiểm lại cho dự án mới.
5. `machine_shape` chỉ là yêu cầu, không phải bảo đảm. Mọi kernel GPU chạy `gpu_guard` đầu tiên; ~10 % phiên RTX/L4 lên máy **không có GPU** mà Kaggle vẫn báo COMPLETE. Guard phải kiểm cả **số lượng và TÊN** GPU.
6. Kernel đầu tiên của mỗi builder mới: `kag.sh <acc> kernels pull <acc>/<slug> -p D -m` rồi so `machine_shape` + `competition_sources` với tier đích. Loại trừ code của mình trước khi đổ lỗi cho Kaggle.
7. Tối đa **2 phiên GPU / tài khoản** (RTX + L4 cộng chung) và **30 GPU-giờ / tuần / tài khoản** (L4 x4 tính 4 GPU-giờ mỗi giờ wall, reset 00:00 UTC). Phiên Kaggle chết cứng ở **12 giờ**.
8. **RTX: chưa `GPU_OK` sau 15 phút → cancel + push lại, 5 lần → preflight kiểm code → L4: 15 phút × 5 lần → quay lại RTX** (người dùng 10/12/2026, `03_QUY_TAC_GPU.md`). Việc lớn không bao giờ xuống T4. Lỗi hạ tầng thì push lại; lỗi code (traceback sau `GPU_OK`) thì dừng, không push lại.
9. GPU chỉ cho việc thật sự cần GPU. Việc CPU nặng có thể chạy trên **VM 48 vCPU / 189 GB của phiên L4/RTX**, nhưng tốn slot + hạn mức. Việc GPU nhỏ (vừa 2 × T4) đánh dấu `t4_ok` → giao trước cho yeshenhi / mxuanquy (chỉ có T4 x2).

**CPU & chia việc**
10. Mỗi tài khoản: tối đa **5 phiên CPU** (4 vCPU, ~30 GB RAM, không internet, ≤ 12 h; lập kế hoạch ≤ 11 h).
11. Không chạy việc > 2 ô / > 10 phút trên container cục bộ (4 vCPU, có thể restart bất cứ lúc nào). Cục bộ chỉ: code, test, kiểm ≤ 2 ô; còn lại đẩy Kaggle (D36).
12. Song song bằng **tiến trình**, không bằng luồng BLAS (đo: 4 luồng BLAS 199.5 s vs 1 luồng 203 s; 4 tiến trình 64.7 s, giống hệt từng bit). `làn × tiến_trình_mỗi_job = số vCPU`; `OMP/OPENBLAS/MKL_NUM_THREADS = vCPU // (làn × ipar)`.
13. Makespan ≥ job dài nhất → rút ngắn job dài trước (phiên solo + song song trong job). LPT (dài trước) ở mọi cấp.
14. Không round-robin + đẩy tất cả một lúc. Dùng planner + orchestrator lấp slot trống; kết quả cũ → mới: 126 phút/122 phiên/14 tài khoản → 65.5 phút/39 phiên/4 tài khoản.
15. Job nặng RAM chạy một mình trong phiên (2 job lớn trong 30 GB → OOM rc −9). Worker fork bị OOM làm `multiprocessing.Pool` treo vĩnh viễn (A92: 13 phiên treo > 9 h) → phát hiện worker chết + heartbeat 10 phút.
16. Cộng thời gian dự phòng cho job mới: mô hình chi phí từng sai 2× (A57) và 4× (A98, job bị giết ở 12 h không ghi gì). Ghi kết quả chính TRƯỚC phần phụ; checkpoint.
17. Straggler > 2 × trung vị → nhân bản đúng job đó (cùng commit) sang tài khoản/máy khác; bản xong trước thắng, bản kia hủy và không import (D33).

**Dữ liệu & output**
18. Tài khoản B **không mount được** output kernel riêng tư / dataset riêng tư của tài khoản A. Dataset mà job CPU cần → tạo **public** ngay từ đầu (`datasets create --public`; mặc định là private, A85a). Dữ liệu private ghim cả đợt vào một tài khoản (A75: 45–60 phút thay vì 20).
19. Script kernel ≤ ~1 MiB (1 034 247 B qua; 1 095 372 B → HTTP 400). Payload lớn → dataset.
20. Upload dataset bằng hardlink (`cp -al`), không symlink (zip rỗng 22 B). Chờ version `ready`, liệt kê file **từ tài khoản sẽ dùng** trước khi build đợt.
21. Kernel COMPLETE ≠ job thành công: luôn kiểm `rc` trong manifest của mình. `kernels output` có thể tải thiếu mà không báo lỗi (A89) và 429 khi ~5 000 file → gom output thành ít file lớn, dùng `--file-pattern`, đối chiếu với danh sách job.

**Vận hành**
22. Một cổng API dùng chung mọi tiến trình: ≥ 1.5 s giữa 2 lệnh (tối đa; tháng 10–11 bị chặn theo IP 30+ phút khi ~2 lệnh/s + tải output hàng loạt → bị chặn thì tăng giãn cách 15–60 s), nghỉ 90 s sau 429 và **gấp đôi mỗi lần bị chặn liên tiếp** (tới 30 phút); chỉ parse dòng `has status "KernelWorkerStatus.X"` (A70: đọc nhầm lỗi 429 thành FAILED → 9 phiên trùng). Poll thích nghi, chỉ poll phiên đang chạy.
23. Mọi trạng thái điều phối ghi nguyên tử lên đĩa; chạy lại cùng lệnh là resume, không push trùng (container restart 3 lần/24 h; giới hạn 5 giờ dừng mọi agent).
24. Sau khi phát động đợt, trong **5 phút** phải xác nhận MỘT kernel thật sự tồn tại và log cho thấy job đang chạy. Luôn chạy canary 2–3 ô trước đợt đầy đủ.
25. Một đợt = một commit; ghi `build_commit` + `code_sha` vào mỗi kết quả. Không sửa code lõi khi đợt đang chạy. `git add` theo đường dẫn cụ thể, không `git add -A` khi có agent khác đang sửa.

**Quy tắc người dùng đã chốt ở dự án trước (áp dụng tiếp trừ khi người dùng đổi):**
- D28: giữa các phương án cho kết quả giống hệt, **luôn chọn phương án nhanh hơn**.
- D37: không âm thầm chấp nhận đường chậm để khỏi hỏi. Nếu một lệnh / một thao tác của người dùng làm đợt nhanh hơn (public dataset, thêm tài khoản, cấp token) thì làm ngay nếu trong quyền, hoặc hỏi ngay.
- D38: tự động nối các giai đoạn phụ thuộc (stage 2 tự đẩy khi output stage 1 về), không chờ người poll.
