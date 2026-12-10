# Lỗi đã mắc: chia tài khoản, token, slot

Mỗi dòng là thời gian đã mất thật. Thêm lỗi mới theo mẫu trong `experience_faults/README.md`.

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Sự cố → quy tắc

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| A83/A90 | Giới hạn 2 phiên GPU/tài khoản (RTX+L4 chung) → ~60 push fail khi 7 agent tranh slot | Sổ slot chung khoá `fcntl` cho mọi dispatcher của mọi agent |
| A74 | Không export `SP` → mọi lệnh fail nhưng được ghi "pushed" (68 phiên ma); sau đó thiếu module → mọi job chết | Từ chối chạy thiếu `SP`; push chỉ tính khi có `successfully`; trong 5 phút kiểm một kernel thật sự chạy |
| A76 | Orchestrator đóng băng danh sách tài khoản ở lần chạy đầu → chỉ 5/20 phiên được push | Đặt tài khoản trước lần chạy đầu; sửa file state |

## Lỗi liên quan wrapper

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| A74 | Orchestrator chạy mà **không export `SP`** → `kag.sh` fail mọi lệnh; parser coi mọi output không chứa "error" là push thành công → 68 phiên ghi "pushed" nhưng không tồn tại, mất ~50 phút | Orchestrator từ chối chạy khi thiếu `SP`; push chỉ được tính khi CLI in đúng dòng `successfully pushed` (kèm `version N`) |
| R7 | Timeout 120 s cắt upload/tải lớn | `KAG_TIMEOUT` ≥ 1800 s cho lệnh dài |
