# positive_findings: điều đã đo được là ĐÚNG / CÓ LỢI

Phân biệt với các thư mục khác:
- `*_findings/`: **sự thật đo được** (số liệu, hành vi của nền tảng/phần cứng/phương pháp).
- `experience_good/`: **cách làm** hay.
- `experience_faults/`: **lỗi mình đã mắc** + quy tắc.
- `negative_findings/`: điều đo được là sai / không hiệu quả / bẫy.

| File | Chủ đề |
|---|---|
| `findings_CPU_parallel.md` | Song song, gói job, planner |
| `findings_GPU.md` | Phần cứng GPU Kaggle, hàng đợi, tốc độ |
| `findings_kaggle_platform.md` | API, SDK, dataset, mạng |
| `findings_precision.md` | Số học, precision, tái lập |
| `findings_research.md` | Kết quả nghiên cứu của dự án này (quantize) |

Mẫu một dòng: `| Ngày | Phát hiện (có số) | Điều kiện đo | Nguồn |`. Ghi ngay khi đo được. Số liệu chưa kiểm chứng ghi `[H]` (giả thuyết).
