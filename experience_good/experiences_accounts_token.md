# Cách làm hay: token Kaggle và tài khoản

_Nguồn: HMM-Develop nhánh `hmm-core-localization` (27/11–08/12/2026); mã `Axx/Rxx/Dxx` tra trong `research/ISSUES.md`, `ENGINEERING_LESSONS.md`, `DECISIONS.md` của repo đó._

## Lưu token

- Dùng **token kiểu mới** (bắt đầu bằng `KGAT_`), truyền qua biến môi trường `KAGGLE_API_TOKEN`. Dự án trước không dùng
  `kaggle.json`, `KAGGLE_CONFIG_DIR` hay `KAGGLE_USERNAME/KAGGLE_KEY` (`kaggle.json` chỉ nằm trong `.gitignore`).
- Mọi token nằm trong một file: `$SP/secrets/accounts.tsv`, mỗi dòng `username<TAB>KGAT_...`, `chmod 600`.
  `$SP` là scratchpad của phiên, **không bao giờ** nằm trong repo.
- Máy đơn một tài khoản: Kaggle CLI 2.2.x đọc `~/.kaggle/access_token` và tự suy ra username.
- Kaggle CLI dùng bản 2.2.x (2.2.5 đã kiểm), SDK `kagglesdk` 0.1.38.

## Wrapper `kag.sh` (xem `kaggle_ops/kag.sh`)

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

## Bảo mật (bắt buộc)

- Không bao giờ commit, in ra, ghi log, lưu vào memory hay dán vào chat token. Grep `KGAT_` trước mỗi commit.
- Sự cố: người dùng từng dán 20 token vào chat → khuyến nghị **rotate** các token đó.
- Token không đi theo container mới: phiên mới phải được cấp lại `accounts.tsv` (blocker B1 của dự án trước).
  Mất chat / mất scratchpad từng làm mất token + feature bank + artifact (A67, A93) → mọi thứ đáng giữ đẩy lên git hoặc dataset.

## Chính sách tài khoản (lịch sử quyết định của người dùng)

- D09 (27/11): ban đầu chỉ dùng 1 tài khoản (điều khoản Kaggle: mỗi người một tài khoản).
- D10 (28/11): người dùng xác nhận các tài khoản khác thuộc thành viên lab và cho phép dùng.
- D16: CPU dùng **mọi tài khoản đã cấp token** theo thứ tự ưu tiên của người dùng, chỉ dùng **ít tài khoản/phiên nhất**
  đạt makespan ≤ 1.05 × tốt nhất ("không ỷ có nhiều tài khoản mà spam").
- D29: sau đó người dùng cho dùng **tất cả** (19 tài khoản → 95 phiên CPU + 38 phiên GPU cùng lúc) khi việc đó nhanh hơn (D28).
  Về sau lên 20 rồi 30 tài khoản.
- Cần nhiều tài khoản hơn số đã cấp → **hỏi người dùng**.
- Thứ tự ưu tiên CPU ở dự án trước: nhatlong1103 → yuan1103 → synchan5704 → loinguyentran → mucnokieu → huyenco → còn lại.
  (Dự án này: hỏi người dùng xác nhận lại danh sách và thứ tự.)
- Tài khoản xấu: `yeshenhi` (4/4 phiên GPU không có GPU) và `mxuanquy` (6/6) → ở dự án trước người dùng chốt chỉ dùng T4 x2 (D48). Người dùng 10/12/2026: hai tài khoản này **chỉ có T4 x2** → chỉ nhận job `t4_ok` (GPU nhỏ), được ưu tiên giao trước; không bao giờ nhận RTX/L4 (`kaggle_ops/config.json: t4_only`).
  `thanhnhan2007` chưa chấp nhận luật cuộc thi của L4 → loại khỏi tier L4.
- Pool GPU theo thứ tự trong TSV: "extract" = tài khoản 1–10, "compute" = 11–20 (khi cần 2 làn GPU song song).

## Chấp nhận luật cuộc thi (competition grant)

- API **không** có lệnh chấp nhận luật cuộc thi; chỉ làm được trên web, bởi chủ tài khoản (là cam kết pháp lý: agent không tự làm).
- Kiểm (chỉ đọc): `kag.sh <acc> competitions list -s <comp> -v` → trường `userHasEntered`.
- Push vào tier mà tài khoản chưa chấp nhận → lỗi `must accept this competition's rules` → loại cặp (tài khoản, tier) vĩnh viễn.
- Chỉ gắn competition grant khi người dùng đã xác nhận được phép (ở dự án trước người dùng xác nhận ngày 28/11).

## Bổ sung từ nhánh cũ

_Nguồn: HMM-Develop nhánh `hmm-2nd-idea` + `hmm-navigation-5` (28/10–11/11/2026)._


- Nhánh cũ lưu mỗi token một file (`~/.kaggle/tok_<username>`, chmod 600). Nhánh core gom về `$SP/secrets/accounts.tsv`; dùng cách mới.
- **Ghi token vào `~/.bashrc` bị sandbox từ chối.** Không thử lại.
- Biết token thuộc tài khoản nào: `KAGGLE_API_TOKEN=<tok> kaggle config view`, chạy trong wrapper, không in token.
  - Tên hiển thị khác username (ví dụ "CaoTienMinh" là `caotienminh1`) → luôn lấy username từ `config view`.
- Kiểm token còn sống: `kag.sh <acc> kernels list --mine --page-size 1`.
- Chính sách số tài khoản thay đổi nhiều lần trong nhánh cũ: 4 → 8 → 10 tài khoản. Mỗi lần bị chặn API thì bớt 1 tài khoản. Một số tài khoản được giữ riêng cho người dùng (`reserved_accounts.txt`).
  - **Dự án này: hỏi người dùng danh sách và giới hạn trước đợt đầu** (`kaggle_ops/config.json`).
- Dataset dùng chung được đăng dưới một tài khoản chủ (nhánh cũ: nhatlong1103). Cuộc thi có luật "one account" thì chỉ nộp bài từ một tài khoản.
- Tài khoản chưa chấp nhận luật cuộc thi thì không gắn được dữ liệu của cuộc thi đó.
