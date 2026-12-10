# Lỗi đã mắc: chia luồng / song song

Mỗi dòng là thời gian đã mất thật. Thêm lỗi mới theo mẫu trong `experience_faults/README.md`.

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Sự cố → quy tắc

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| R20 | Phiên CPU chỉ 2 job / 4 vCPU; tăng luồng BLAS không nhanh hơn | Song song tiến trình; `làn × ipar = vCPU` |
| A92 | Worker fork bị OOM kill → `Pool` treo vĩnh viễn, 13 phiên treo > 9 h | Phát hiện worker chết, chạy lại với nửa số worker; heartbeat 10 phút; `oom_score_adj` |
