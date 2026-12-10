# 01. Giảm 50 % token của Claude Agent mà không giảm chất lượng nghiên cứu

**Quy tắc (người dùng 10/12/2026):** trước mỗi lần chạy, phải nghĩ phương án giảm token Claude Agent sử dụng xuống 50 % mà không làm giảm chất lượng nghiên cứu.

Token tốn nhiều nhất ở ba chỗ: **đọc** (file, output lệnh), **viết lại** (gửi lại code/tài liệu dài), và **vòng lặp chờ** (poll, chạy lại). Mỗi mục dưới đây nhắm vào một chỗ.

## A. Trước khi bắt đầu (30 giây suy nghĩ, tiết kiệm nhiều nhất)

1. Đọc `CLAUDE.md` → README của **đúng** thư mục cần dùng. Không mở cả thư mục.
2. Đã có code/kết quả cho việc này chưa? Kiểm tra `kaggle_ops/`, `DATASETS.md`, `positive_findings/`, `negative_findings/` trước khi viết mới hoặc chạy lại.
3. Viết ra (trong đầu hoặc 3 dòng) kế hoạch: cần đọc gì, sửa gì, kiểm gì. Không thăm dò lan man.
4. Việc lặp lại → viết script một lần (trong scratchpad hoặc `kaggle_ops/`), sau đó chỉ gọi script.

## B. Đọc ít mà đủ

| Thay vì | Làm |
|---|---|
| `cat` cả file dài | `grep -n` tìm vị trí → `sed -n 'a,bp'` đúng đoạn |
| In cả JSON state / log | `jq`/python in **vài trường**; `tail -n 20`; `cut -c1-200` |
| Đọc lại file vừa sửa để "chắc chắn" | Tin vào kết quả của lệnh sửa (lỗi sẽ báo) |
| Chạy test in toàn bộ output | Test in 1 dòng `PASS/FAIL` + thông điệp lỗi **ngắn** |
| `assert x, x` với x là dict lớn | `assert ok, (x["status"], x.get("error"))` (lần này một assert in cả dict job ≈ 10 000 token) |
| Đọc lại cả repo khi bắt đầu phiên mới | Đọc file hand-off / state (`06_QUY_TRINH_AGENT` → hand-off) |

## C. Viết ít mà đủ

- Sửa nhỏ → sửa đúng chỗ (Edit / `sed` / script thay chuỗi), không viết lại cả file.
- Sửa nhiều chỗ → **một** script Python lưu trong scratchpad, có hàm `rep(a, b)` khẳng định `a` khác rỗng và có trong file. Script lỗi giữa chừng thì sửa và chạy lại file, **không gửi lại** toàn bộ nội dung (lần này một heredoc dài phải gửi lại 2 lần).
- Di chuyển / tách tài liệu → script tách theo tiêu đề (`## `), không chép tay từng đoạn.
- Báo cáo cho người dùng: kết quả + việc còn thiếu + câu hỏi cần quyết. Không kể lại quá trình.

## D. Chờ ít

- Việc dài → chạy nền, chờ bằng một vòng `until <điều kiện>; do sleep 5; done` hoặc thông báo hoàn thành. Không kiểm tra định kỳ bằng tay.
- Orchestrator/dispatcher chỉ in **thay đổi trạng thái**, không in mỗi lần poll.
- Gộp các lệnh độc lập vào một lần gọi; chạy song song các tool không phụ thuộc nhau.

## E. Không làm lại

- Kết quả tái sử dụng được → Kaggle dataset public (`06_DATASET_TAI_SU_DUNG.md`) + ghi vào `DATASETS.md`.
- Bài học mới → ghi ngay vào `experience_*` / `*_findings` để phiên sau không phải khám phá lại.
- Subagent chỉ dùng cho tìm kiếm rộng song song, brief đủ để nó không phải hỏi lại. Không làm trùng việc đã giao.

## F. Kiểm tra chất lượng không bị giảm

Tiết kiệm token **không** được cắt: test, canary, kiểm chứng kết quả, đọc đoạn code mình sắp sửa. Chỉ cắt phần đọc/in thừa và phần viết lại thừa.

## Checklist (trả lời trước mỗi lần chạy)

- [ ] Đã kiểm tra code/kết quả có sẵn chưa?
- [ ] Mỗi lệnh đọc chỉ lấy đúng đoạn cần?
- [ ] Output của lệnh dài đã được rút gọn (tail/grep/cut) hoặc ghi ra file?
- [ ] Sửa bằng script/Edit thay vì viết lại cả file?
- [ ] Việc chờ chạy nền với điều kiện dừng rõ ràng?
