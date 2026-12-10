# 01. Kaggle API token và tài khoản

## 1. Lưu token

- Dùng **token kiểu mới** (bắt đầu bằng `KGAT_`), truyền qua biến môi trường `KAGGLE_API_TOKEN`. Dự án trước không dùng
  `kaggle.json`, `KAGGLE_CONFIG_DIR` hay `KAGGLE_USERNAME/KAGGLE_KEY` (`kaggle.json` chỉ nằm trong `.gitignore`).
- Mọi token nằm trong một file: `$SP/secrets/accounts.tsv`, mỗi dòng `username<TAB>KGAT_...`, `chmod 600`.
  `$SP` là scratchpad của phiên, **không bao giờ** nằm trong repo.
- Máy đơn một tài khoản: Kaggle CLI 2.2.x đọc `~/.kaggle/access_token` và tự suy ra username.
- Kaggle CLI dùng bản 2.2.x (2.2.5 đã kiểm), SDK `kagglesdk` 0.1.38.

## 2. Wrapper `kag.sh` (xem `tools/kag.sh`)

```bash
# usage: kag.sh <account> <kaggle CLI args...>
SP=${SP:?set SP to the session scratchpad}
u=$1; shift
t=$(awk -F'\t' -v u="$u" '$1==u{print $2}' "$SP/secrets/accounts.tsv")
[ -n "$t" ] || { echo "no token for $u" >&2; exit 2; }
KAGGLE_API_TOKEN="$t" exec timeout ${KAG_TIMEOUT:-120} kaggle "$@"
```

- Token chỉ sống trong biến môi trường của **một lệnh**, nên chuyển tài khoản = đổi tham số đầu.
- `KAG_TIMEOUT` mặc định 120 s. Upload/tải lớn phải đặt `KAG_TIMEOUT=1800` trở lên (R7: timeout cắt ngang upload).
- Lệnh mà CLI không có (lấy session id, stream log, cancel, `failure_message`): tạo `kagglesdk.KaggleClient(api_token=tok)`
  **trong tiến trình**, đọc token từ cùng file TSV, cache một client mỗi tài khoản, không in token.

## 3. Bảo mật (bắt buộc)

- Không bao giờ commit, in ra, ghi log, lưu vào memory hay dán vào chat token. Grep `KGAT_` trước mỗi commit.
- Sự cố: người dùng từng dán 20 token vào chat → khuyến nghị **rotate** các token đó.
- Token không đi theo container mới: phiên mới phải được cấp lại `accounts.tsv` (blocker B1 của dự án trước).
  Mất chat / mất scratchpad từng làm mất token + feature bank + artifact (A67, A93) → mọi thứ đáng giữ đẩy lên git hoặc dataset.

## 4. Lỗi liên quan wrapper

| Mã | Chuyện gì xảy ra | Quy tắc |
|---|---|---|
| A74 | Orchestrator chạy mà **không export `SP`** → `kag.sh` fail mọi lệnh; parser coi mọi output không chứa "error" là push thành công → 68 phiên ghi "pushed" nhưng không tồn tại, mất ~50 phút | Orchestrator từ chối chạy khi thiếu `SP`; push chỉ được tính khi CLI in đúng dòng `successfully pushed` (kèm `version N`) |
| R7 | Timeout 120 s cắt upload/tải lớn | `KAG_TIMEOUT` ≥ 1800 s cho lệnh dài |

## 5. Chính sách tài khoản (lịch sử quyết định của người dùng)

- D09 (27/11): ban đầu chỉ dùng 1 tài khoản (điều khoản Kaggle: mỗi người một tài khoản).
- D10 (28/11): người dùng xác nhận các tài khoản khác thuộc thành viên lab và cho phép dùng.
- D16: CPU dùng **mọi tài khoản đã cấp token** theo thứ tự ưu tiên của người dùng, chỉ dùng **ít tài khoản/phiên nhất**
  đạt makespan ≤ 1.05 × tốt nhất ("không ỷ có nhiều tài khoản mà spam").
- D29: sau đó người dùng cho dùng **tất cả** (19 tài khoản → 95 phiên CPU + 38 phiên GPU cùng lúc) khi việc đó nhanh hơn (D28).
  Về sau lên 20 rồi 30 tài khoản.
- Cần nhiều tài khoản hơn số đã cấp → **hỏi người dùng**.
- Thứ tự ưu tiên CPU ở dự án trước: nhatlong1103 → yuan1103 → synchan5704 → loinguyentran → mucnokieu → huyenco → còn lại.
  (Dự án này: hỏi người dùng xác nhận lại danh sách và thứ tự.)
- Tài khoản xấu: `yeshenhi` (4/4 phiên GPU không có GPU) và `mxuanquy` (6/6) → ở dự án trước người dùng chốt chỉ dùng T4 x2 (D48). **Dự án này không dùng T4** → hai tài khoản này chỉ chạy CPU
  (`kaggle_ops/config.json: gpu_excluded`).
  `thanhnhan2007` chưa chấp nhận luật cuộc thi của L4 → loại khỏi tier L4.
- Pool GPU theo thứ tự trong TSV: "extract" = tài khoản 1–10, "compute" = 11–20 (khi cần 2 làn GPU song song).

## 6. Chấp nhận luật cuộc thi (competition grant)

- API **không** có lệnh chấp nhận luật cuộc thi; chỉ làm được trên web, bởi chủ tài khoản (là cam kết pháp lý: agent không tự làm).
- Kiểm (chỉ đọc): `kag.sh <acc> competitions list -s <comp> -v` → trường `userHasEntered`.
- Push vào tier mà tài khoản chưa chấp nhận → lỗi `must accept this competition's rules` → loại cặp (tài khoản, tier) vĩnh viễn.
- Chỉ gắn competition grant khi người dùng đã xác nhận được phép (ở dự án trước người dùng xác nhận ngày 28/11).
