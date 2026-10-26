# ADR-0001: Luồng dữ liệu `NHB_CD1_hyb` và cách dùng mask

## Status
Proposed

## Date
2026-10-26

## Context
- Mọi model và truth phải dùng chung một luồng (D-10). User đã chốt `NHB_CD1_hyb` (D-13): PPI 0,5° ở nơi có phủ, vùng bị chắn lấp bằng cmax (`radar_prep.hybrid_png`).
- Bên trong vùng lấp, giá trị lấy từ cực đại cột nên **đọc cao** so với mưa mặt đất. 4.693 / 125.199 khung không có cmax nên vùng đó còn trống.
- Tháng 01/2022 không có khung mưa nào nhưng có 252 khung ≥45 dBZ, tức là clutter tĩnh còn sót.
- Biên miền 512 km: mưa đi vào từ ngoài miền trong 3 giờ không model nào đoán được; code `nowcastnet` mặc định cắt 384, và ablation 26/10 cũng chấm trên 384² ở tâm.

## Decision
- Input của mọi model: khung hyb, `NaN` ở pixel không phủ và pixel clutter; mỗi adapter tự điền (mặc định 0).
- Loss và metric chỉ tính trên pixel có phủ, **không** thuộc vùng lấp bằng cmax, **không** thuộc clutter map. Metric thêm điều kiện nằm trong 384 × 384 km ở tâm.
- Clutter map tĩnh, tính từ khung của riêng tập train: pixel có tần suất echo ≥20 dBZ cao bất thường so với lân cận 15 km và ổn định theo thời gian; lưu trong `meta/clutter/` cùng tham số và sha256. (Bản đầu chỉ xét echo ≥35 dBZ trong khung khô; reviewer chỉ ra clutter 23–35 dBZ vẫn lọt vào ngưỡng 1 và 5 mm/h.)
- Mọi model nhận cùng input có vùng lấp. Đánh đổi được chấp nhận: model học được có thể học cách bỏ qua vùng này còn pysteps thì không; đo độ nhạy bằng LK với input PPI có vùng chắn = NaN, trên val.

## Alternatives Considered

### Chấm trên toàn bộ vùng có phủ của hyb (gồm vùng lấp)
- Ưu: nhiều pixel hơn, đơn giản.
- Nhược: truth trong vùng lấp là cmax (đọc cao) — model nào "học" được độ lệch đó sẽ được thưởng sai.
- Bác: làm bẩn chính truth mà mọi model được chấm.

### Mask vùng chắn bằng một hình quạt tĩnh
- Ưu: không cần đọc thêm khung PPI.
- Nhược: hướng chắn đổi theo thời kỳ (Tây Nam năm 2020 RAW, Tây Bắc từ 2021).
- Bác: mask theo từng khung (`png_ppi == 0 & png_hyb > 0`) chính xác mà chi phí chỉ là đọc thêm 20 PNG mỗi event.

### Chấm trên cả 512²
- Ưu: dùng hết dữ liệu.
- Nhược: dải biên bị chi phối bởi mưa đi vào miền, làm loãng khác biệt giữa các model.
- Bác (đề xuất): giữ 384² như ablation; cần user duyệt (SPEC §14).

## Consequences
- Harness phải đọc thêm khung `NHB_CD1_ppi` cho các lead để dựng `filled[t]`.
- Model vẫn thấy vùng lấp trong input (thông tin chuyển động), nhưng không bị phạt hay thưởng ở đó.
- Clutter map là một artifact có phiên bản; đổi nó phải chấm lại mọi model.
