# experience_faults: lỗi đã mắc → quy tắc chống tái phạm

**Có lỗi mới là ghi ngay** vào file đúng loại (không chờ cuối phiên). Một dòng mỗi lỗi:

`| Mã/ngày | Chuyện gì xảy ra (mất bao nhiêu thời gian/tài nguyên) | Quy tắc chống tái phạm |`

| File | Loại lỗi |
|---|---|
| `experiences_TONG_HOP.md` | **Đọc đầu tiên**: mọi lỗi phiên 10–11/12 đã tổng quát hoá thành nguyên tắc (đo lường, code, vận hành, báo cáo) |
| `experiences_CPU.md` | Gói job, phiên CPU, mô hình chi phí, danh mục lỗi không tối ưu |
| `experiences_parallel.md` | Chia luồng: tiến trình/luồng, Pool, worker chết, đa GPU |
| `experiences_accounts.md` | Chia tài khoản, token, wrapper, slot |
| `experiences_dataset_api.md` | Dataset, output, giới hạn API, push/huỷ kernel |
| `experiences_code.md` | Bug code, kiểm chứng, so sánh số, công cụ sửa file |
| `experiences_agent_workflow.md` | Quy trình agent, container, tiến trình, git |

Cách làm hay tương ứng: `experience_good/`. Sự thật đo được: `positive_findings/`, `negative_findings/`.
Mã `Axx/Rxx/Dxx` là mã gốc ở repo HMM-Develop.
