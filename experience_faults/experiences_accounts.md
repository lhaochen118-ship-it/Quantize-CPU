# Lỗi đã mắc: chia tài khoản, token, slot

Mỗi dòng là thời gian đã mất thật. Thêm lỗi mới theo mẫu trong `experience_faults/README.md`.

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Sự cố → quy tắc

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| A83/A90 | Giới hạn 2 phiên GPU/tài khoản (RTX+L4 chung) → ~60 push fail khi 7 agent tranh slot | Sổ slot chung khoá `fcntl` cho mọi dispatcher của mọi agent |
| A74 | Không export `SP` → mọi lệnh fail nhưng được ghi "pushed" (68 phiên ma); sau đó thiếu module → mọi job chết | Từ chối chạy thiếu `SP`; push chỉ tính khi có `successfully`; trong 5 phút kiểm một kernel thật sự chạy |
| A76 | Orchestrator đóng băng danh sách tài khoản ở lần chạy đầu → chỉ 5/20 phiên được push | Đặt tài khoản trước lần chạy đầu; sửa file state |
| A91 | (10/12/2026) Thêm token từ transcript bằng regex `name(\\n|\s)+KGAT_` trên dòng JSON chưa giải mã → tên bị dính chữ `n` của `\n` (nanderson1202, nduylnng…) | Giải mã JSON (`json.loads`) rồi mới regex; sau khi ghi, in **tên + độ dài token** để soát, không in token |
| A92 | (10/12/2026) Acc mới thêm giữa wave không được dùng vì `CPU_ACCOUNTS` đọc lúc import | Thêm acc vào `config.json` + `accounts.tsv`, kill orchestrator (pid của mình), **sửa `state["accounts"]`** trong `state_<wave>.json` (resume dùng danh sách đã lưu, không đọc lại config: lần restart đầu vẫn chỉ 15 acc), rồi chạy lại đúng lệnh. Kiểm tra: `len(state['accounts'])` |
| A93 | (10/12/2026) Người dùng đưa tên `BichThuy`, nhưng username Kaggle thật là `bichthuy93`. Kaggle vẫn nhận push (kernel tạo dưới `bichthuy93/…`), còn orchestrator poll `bichthuy/…` → `Permission 'kernels.get' was denied` mãi; 5 phiên đã chạy xong bị kẹt ở `pushed` 3 giờ, chiếm 5 slot | Khi thêm acc: chạy `kag.sh <acc> kernels list --mine` và lấy cột `author` (chữ thường) làm tên trong `accounts.tsv`/`config.json`; theo dõi phiên `pushed` quá `est_min` + 30 phút |

## Lỗi liên quan wrapper

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| A74 | Orchestrator chạy mà **không export `SP`** → `kag.sh` fail mọi lệnh; parser coi mọi output không chứa "error" là push thành công → 68 phiên ghi "pushed" nhưng không tồn tại, mất ~50 phút | Orchestrator từ chối chạy khi thiếu `SP`; push chỉ được tính khi CLI in đúng dòng `successfully pushed` (kèm `version N`) |
| R7 | Timeout 120 s cắt upload/tải lớn | `KAG_TIMEOUT` ≥ 1800 s cho lệnh dài |

## Phiên kẹt QUEUED nhiều giờ trên tài khoản sắp nhả (2026-12-11)
- Lỗi: hai tài khoản seeksnap, vhonghoavin có 10 phiên ở trạng thái QUEUED ~4 giờ; lệnh chờ nhả tài khoản chỉ đợi "hết phiên chạy" nên chờ mãi tới khi hết thời gian.
- Cách tránh: khi chờ nhả tài khoản, kiểm tra trạng thái thật trên Kaggle; phiên QUEUED > 30 phút thì đưa job về `planned` (quy trình G3) để đẩy sang tài khoản khác, rồi nhả tài khoản ngay.

## Job đầy đủ bị đẩy trước khi smoke của nó xong (12/12/2026)
- Triệu chứng: smoke AA trên dbp 50k chạy > 3 giờ, trong khi job dbp 300k tương ứng (ước 540 phút, bị chặn trần) đứng đầu hàng đợi vì bộ điều phối ưu tiên job dài nhất.
- Nguy cơ: job đầy đủ vượt giới hạn 12 giờ của Kaggle, mất trắng cả phiên.
- Cách xử lý: thêm `after: ["<acc>/<slug smoke>"]` vào phiên đầy đủ (theo G3). Phiên chỉ được đẩy khi smoke đã xong, để có thời gian thật mà quyết định có tách theo B hay không.
- Số đo vòng 3: trên dbp, thời gian 300k/50k thường 1–3×, tối đa 6,3× (V10).

## congducdinh: CPU kẹt QUEUED (12/12/2026)
- 5 phiên kẹt ở trạng thái QUEUED hơn 40 phút. Token hợp lệ, API vẫn trả lời bình thường. Người dùng cũng ghi nhận CPU trên tài khoản này "chưa lần nào chạy được".
- Đã xử lý: bỏ tài khoản khỏi `st["accounts"]`, đưa 5 job về `planned` kèm `avoid`, xoá các kernel `qsa-*` đang kẹt của chính mình.
- Quy tắc: với tài khoản mới, kiểm tra trạng thái sau 15–20 phút. Nếu mọi phiên vẫn QUEUED thì xử lý như trên ngay, không chờ hàng giờ. nguyenptnz cũng từng được ghi là "kẹt", nhưng lần này chạy được ngay.

## Tài khoản chạy được ít hơn 5 phiên CPU cùng lúc (12/12/2026)
- Push vẫn thành công, nhưng Kaggle chỉ cho chạy 0–1 phiên; các phiên còn lại nằm QUEUED.
  - tn7012 thì Kaggle báo thẳng lúc push: "Maximum batch CPU session count of 1 reached".
  - Đo lúc khoảng 10:35 UTC:
    - 1 RUNNING + 4 QUEUED: vuxxuv, bundau123, nhannguyen24.
    - 5/5 QUEUED: quandeptraivodich, nhatnammai, anhho99, dangnguyenngoc, internswe, nhtgiangc, nhtnguyn1234 (và congducdinh từ trước).
  - Thí nghiệm trên congducdinh: kernel chỉ in "hello" (không dataset, không internet) cũng QUEUED hơn 30 phút, trên tài khoản không có kernel nào khác chạy; GPU trên cùng tài khoản vẫn chạy bình thường. Nguyên nhân nằm ở phía Kaggle, theo từng tài khoản, API không cho thấy.
- Cách xử lý:
  - `$SP/w1/orch/cpu_slot_caps.json` (`{acc: n}`, orchestrator đọc lại mỗi vòng) giới hạn số phiên CPU riêng cho từng tài khoản.
  - Phiên QUEUED thừa thì đưa về `planned` và xoá kernel `qsa-*` tương ứng, để chúng không chạy trùng về sau.
  - Mỗi tài khoản giữ 1 phiên làm phép thử; khi nó chạy thì nâng giới hạn lên.
- Quy tắc: với mọi tài khoản mới, kiểm tra RUNNING/QUEUED theo từng phiên sau khoảng 20 phút. Gọi API giãn cách ≥ 3 giây, vì quét dồn dập làm Kaggle chặn tần suất gọi.
- `kag.sh` hỗ trợ khoá kiểu cũ (`username` + `key` 32 ký tự hex, không có tiền tố KGAT_): dùng biến KAGGLE_USERNAME/KAGGLE_KEY.
