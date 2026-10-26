# ADR-0002: Split theo ngày UTC, có đệm, cố định bằng manifest

## Status
Proposed

## Date
2026-10-26

## Context
- 14.589 event của `NHB_CD1_hyb` chồng nhau (bước 30 phút, dài 280 phút); chỉ khoảng 1.664 cửa sổ độc lập. Chia ngẫu nhiên theo event sẽ rò rỉ: cùng một trận mưa xuất hiện ở cả train và test.
- Model cũ dùng test 05–06/2023; val cũ 12/2022–03/2023 rơi vào mùa khô.
- User đã chốt quy tắc (D-14).

## Decision
- Test = 01/04–30/06/2023. Val = ngày 1–3 mỗi tháng từ 07/2020 đến 03/2023. Đệm 1 ngày quanh mỗi khối val và ngày 31/03/2023. Train = phần còn lại.
- Event chỉ thuộc một tập khi cả 29 khung nằm trong các ngày của tập đó; event chạm ngày đệm hay vắt qua hai tập bị bỏ.
- Kết quả ghi một lần vào `meta/splits/NHB_CD1_hyb.json` (commit), kèm sha256 của `events.csv`; mọi code đọc split từ file này, không tự tính lại.
- Tập con cố định: `test_indep`, `val_indep` — ca không chồng nhau, chọn tham lam từ sớm nhất.
- (D-28) Đơn vị chia là **ca** (mọi cửa sổ có khung đầu ở :00/:30, đủ 29 khung phủ, không điều kiện theo mưa), không phải event của `events.csv`. Quy tắc chia theo ngày giữ nguyên; số đếm: train 30.380 cửa sổ · val 3.373 · test 4.230 · `test_indep` 427 · `val_indep` 353. Số theo `events.csv` bên dưới giữ để tham chiếu.

## Alternatives Considered

### Chỉ ngày 1 mỗi tháng làm val
- Nhược: val chỉ 39 cửa sổ độc lập — chọn hyperparameter theo CSI ≥10 mm/h quá nhiễu.
- Bác.

### Ngày 1 và 16 mỗi tháng
- Nhược: val 665 event nhưng mất 1.891 event cho đệm (nhiều hơn chính val).
- Bác: 3 ngày liền nhau dùng chung đệm, val 1.198, chỉ mất 914.

### Giữ split của model cũ
- Nhược: val mùa khô, gần như không có mưa to.
- Bác.

## Consequences
- Số đếm: train 10.698 (1.226 cửa sổ độc lập) · val 1.198 (141) · test 1.779 (198) · bỏ 914.
- Test chỉ phủ đầu mùa mưa (04–06), không đại diện cho cuối mùa (09–11) — ghi trong phần hạn chế.
- Trục D lấy 10/25/50/100% số **ngày** train (tập lồng nhau), không lấy theo event.
- Đổi split sau khi chốt là cổng "hỏi trước" và phải train/chấm lại toàn bộ.
