# Lỗi đã mắc: quy trình agent, container, git

Mỗi dòng là thời gian đã mất thật. Thêm lỗi mới theo mẫu trong `experience_faults/README.md`.

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Sự cố → quy tắc

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| A30/R4 | Container restart giết job cục bộ | Job > 10 phút không chạy cục bộ; job cục bộ phải resumable |
| A79/A86/A99g | Giới hạn 5 giờ dừng cả 7 agent; restart giết mọi orchestrator cục bộ (Kaggle vẫn chạy); 3 restart/24 h; mất 2–4 h dispatch | Mọi trạng thái trên đĩa; resume bằng một lệnh; hẹn giờ check-in sau khi reset giới hạn |
| A67/A93/A94b | Mất chat / container mới → mất scratchpad: token, feature bank ~19 GB, artifact `.npz` | Artifact giữ trên Kaggle dataset/output; script tái dựng spec từ kernel đã chạy |
| A80/A97 | Đĩa local 100 % → orchestrator chết, output bị cắt âm thầm | Kiểm đĩa trước dispatch/collect; xoá staging ngay |
| A77 | `git add -A` cuốn code dở của agent khác vào commit khoá đợt | `git add` theo đường dẫn; chỉ build từ commit đã xem diff |
| R14 | Poller lặp sự kiện cũ; merge tay quên commit | `.merged`; `collect.sh` tự merge + commit + push |
| — | Ước đoán thời gian thực sai | Luôn kiểm `date -u` thay vì đoán |

## Bổ sung từ nhánh cũ: container, tiến trình, git

_Nguồn: HMM-Develop nhánh `hmm-2nd-idea` + `hmm-navigation-5` (28/10–11/11/2026)._


- **Dừng tiến trình:**
  - `pkill -f <mẫu>` khớp cả shell của chính mình (exit 144). Dùng `pgrep -f "[r]un_x.py"` hoặc PID cụ thể.
  - Dừng bằng PID của tiến trình **python**, không phải vỏ bash (từng có hai monitor ghi cùng một state).
  - `cd X && cmd &` chỉ đổi thư mục trong subshell → dùng đường dẫn tuyệt đối.
  - `rm` với biến → `"${M:?}"`.
- **Monitor:**
  - Monitor chết vì `ProxyError … IntrospectToken` nhưng vẫn ghi `DONE:error` dù kernel còn RUNNING. Lỗi mạng của chính mình không được coi là trạng thái kernel.
  - Lập lịch poll phải hỏi kernel quá hạn lâu nhất trước. Ưu tiên tài khoản của lần gọi trước làm 21 kernel không được hỏi trong 50 phút.
- **Giới hạn của agent:**
  - Tác vụ nền có trần khoảng 2 giờ.
  - Waiter chờ một đợt đã dừng sẽ chờ mãi.
  - `… | tail -20` mất hết output khi job bị `timeout` giết → ghi thẳng ra file log với `flush=True`.
- **Container:** 4 CPU, 15 GB RAM. Sau khi khởi động lại phải cài lại các gói pip đã cài thêm. Ghi tên đợt đang chạy vào file trạng thái để resume.
- **Git:**
  - Không force-push. Hai phiên push cùng branch → `git fetch` và merge/rebase trước khi push.
  - `os.walk` không theo symlink thư mục → `followlinks=True`.
  - Nhiều job cùng tạo symlink trong `/tmp` → mỗi tiến trình dùng `tempfile.mkdtemp()` riêng.
- **Monitor log orchestrator (10/12/2026):** bộ lọc `rc=[1-9]` không khớp dòng thật `1 job(s) with rc != 0`, nên monitor wave im lặng khi job lỗi (chỉ monitor riêng của smoke bắt được). Bộ lọc phải lấy **đúng chuỗi trong code** (`grep -n "rc != 0" kaggle_ops/orchestrate.py`) và gồm mọi trạng thái kết thúc: `rc != 0|FAILED|collect failed|ORCH_EXIT|Traceback|rate limit`. Sau khi đổi bộ lọc, `grep` lại toàn bộ log để tìm lỗi đã bị bỏ sót.
- **Monitor trên file chưa tồn tại (10/12/2026):** `tail -f` một file chưa được tạo sẽ thoát ngay, nên monitor tắt im lặng. Luôn dùng `tail -F` (chờ file xuất hiện, theo cả khi file bị xoay vòng).
- **Chèn phiên vào state bằng tay (10/12/2026):** phiên mới thiếu khoá `acc` → orchestrator chết ngay khi khởi động (`KeyError: 'acc'`, ORCH_EXIT 1). Phiên chèn tay phải có đúng các khoá mà `orchestrate.py` tạo khi khởi tạo (`dict(s, sid=i, status="planned", attempts=0, acc=None)`); sau mỗi lần khởi động lại, `tail` log 1–2 phút để chắc chắn có dòng `push`.
- **Container khởi động lại (10/12/2026):** mọi tiến trình nền (orchestrator, monitor) chết; scratchpad còn nguyên. Sau mỗi thông báo restart: `pgrep -af kaggle_ops.orchestrate`, chạy lại orchestrator (nó resume từ state), re-arm monitor. Trong lúc chết, slot Kaggle bỏ trống — kiểm tra ngay.
- **Tác vụ nền của agent bị giới hạn ~2 giờ (10/12/2026, w1r):** orchestrator chạy như tác vụ nền thường sẽ bị dừng giữa wave. Đã chuyển sang `setsid nohup python -m kaggle_ops.orchestrate …` (lệnh ở HANDOFF_OPERATIONS §2), resume từ state, không đẩy trùng. Nguyên tắc E5 trong `experiences_TONG_HOP.md`.
- **5 helper smoke cùng lúc trên 4 lõi (10/12/2026, vòng 3):** load ~10, thời gian smoke bị méo nên không dùng được làm ước lượng chi phí; smoke chạy chậm hơn. Helper smoke với `OMP_NUM_THREADS=2`, lần lượt; ước lượng chi phí bằng đếm phép tính (nguyên tắc F1).
- **Helper bị dừng ở giới hạn 5 giờ của API (11/12/2026, 00:22 UTC):** helper W dừng ở bước "Re-smoking", bản sửa theo review đã có trong `dirs_w.py` nhưng commit `d4e7dca` lại ghi "fixes pending". Kiểm `git diff` và nội dung file, không tin commit message (D4, F2).
- **Helper gửi lại cùng một báo cáo (10/12/2026, 22:44, họ X):** chỉ xác nhận đã xử lý, không làm lại (F2).
- **Stop hook "uncommitted changes / untracked files" lặp lại hơn 10 lần trong phiên (15:27–01:19):** commit theo từng mốc nhỏ; `research_plan/results_data/r3_local_smoke/` vẫn untracked lúc audit lần 3 (F3, D2).
- **Kiểm tra "còn sót gì không" dựa vào trí nhớ (11/12/2026, lần thứ 4 người dùng hỏi):** mỗi lần kiểm tra lại lòi ra thứ mới, và người dùng mất niềm tin. Lần 4 làm đối chiếu máy móc thì tìm thêm được:
  - 21 bài arXiv đã khảo sát nhưng chưa ghi, trong đó có prior art trực tiếp 2110.08919;
  - B03, H05 dbp và J09 t2i đã về nhưng `RESULTS_R1` vẫn ghi MISSING;
  - kết quả local (X sau sửa, cost counts, W review checks, smoke vòng 1–2) chưa lưu;
  - 4 lỗi code chưa ghi, trong đó 2 lỗi là tái phạm.

  Nguyên tắc: kiểm tra phải liệt kê **mọi nguồn** rồi đối chiếu từng mục, chạy `kaggle_ops/audit_knowledge.py` (xem TONG_HOP G4). Không trả lời "đã đủ" khi script còn in MISSING.
- **Smoke cục bộ song song bị ghi đè và tranh CPU (11/12/2026, review vòng 3):**
  - `directions.py` ghi `dir_<D>_<dataset>_s<seed>.json` mà tên không chứa tham số synth, nên hai smoke synth chạy song song đè file của nhau. Cách tránh: mỗi run dùng một `JOB_OUT` riêng.
  - 6 job song song với BLAS mặc định đẩy load lên 26 trên máy 4 lõi. Cách tránh: đặt `OMP/OPENBLAS/MKL_NUM_THREADS=1` cho smoke cục bộ chạy song song.
  - `pkill -f sa_runs.directions` của một reviewer có thể giết smoke của reviewer khác. Cách tránh: chỉ kill theo PID của mình.

## Vòng 4, 12–13/12/2026
- **Bộ điều phối chết gần 5 giờ, lỡ hạn đã hứa (7:00 sáng 13/12 giờ VN).**
  - Container khởi động lại lúc 15:53 UTC. Tác vụ lên lịch 3 giờ/lần ở 18:09 không tới được vì tiến trình phiên cũng khởi động lại, nên tới 20:47 mới chạy lại.
  - Sau đó container khởi động lại gần như mỗi giờ.
  - Cách tránh:
    - tác vụ tự khởi động lại phải chạy mỗi giờ (mức tối thiểu cho phép);
    - khi hứa giờ xong, tính thêm dự phòng cho thời gian chết vì khởi động lại;
    - sau khi trả bớt tài khoản, giữ dư biên lớn hơn.
- **Ước tính giờ xong sai**: lấy hệ số "thật/ước lượng" của job đã xong áp cho job đang chạy, ra mọi job "đã xong". Cách đúng: cận trên `t_push + min(est, 720 phút)`.
- **Vòng kiểm tra chạy nền dừng sớm khi bị rate limit**: vòng lặp `case *QUEUED*` coi chuỗi "rate limited" là trạng thái mới. Cách tránh: chỉ dừng khi gặp đúng RUNNING/COMPLETE/ERROR; giãn cách ≥ 3 giây; không chạy nhiều vòng kiểm tra cùng lúc với bộ điều phối.
- **Bộ điều phối ưu tiên job dài nhất**, nên job đầy đủ có ước lượng bị chặn trần lên trước smoke của chính nó. Đã ghi trong `experiences_accounts.md`. Dùng `after`.
- **Chép số đếm từ báo cáo của agent phụ mà không đối chiếu với file nó viết** (13/12): agent báo AD = 3 MIXED / 8 DIAG, nhưng `RESULTS_R4.md` ghi verdict từng hướng thành 2 / 9 (AD05–AD07 dùng chung một verdict DIAG). Số sai đã vào HANDOFF_RESEARCH §11.2 và chỉ được sửa ở lần audit thứ ba. Cách làm: sinh file verdict máy đọc (`r4_verdicts.json`) từ chính báo cáo, rồi đếm lại bằng script trước khi chép số.
- **Các dòng "đang chạy" / "việc còn treo" không được cập nhật khi việc đã xong** (13/12): HANDOFF_OPERATIONS §18.2, HANDOFF_RESEARCH §5.4/§10 và HANDOFF_WORK vẫn ghi trạng thái cũ sau khi vòng 4 xong. Khi đóng một giai đoạn: grep `đang chạy|còn treo|chưa đọc|TODO` trong các file handoff, đánh dấu XONG, và thêm khung "Trạng thái hiện tại" ở đầu mỗi file handoff.
