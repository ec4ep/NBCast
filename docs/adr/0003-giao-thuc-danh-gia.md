# ADR-0003: Giao thức đánh giá — chỉ số chính chốt trước, ca không nhìn tương lai, bootstrap theo khối ngày, test chấm một lần

## Status
Proposed (user đã duyệt nội dung ở cổng P1: D-28…D-32; chuyển Accepted ở P5)

## Date
2026-10-26

## Context
- Số liệu giữa các bài báo không so trực tiếp được (ít nhất 3 giao thức "SEVIR"; có bài chép bảng của bài khác). Mọi đối chứng phải chạy lại trên giao thức Nhà Bè.
- Loss có trọng số và guidance làm tăng CSI chủ yếu nhờ dự báo dư; ở lead dài, CSI tăng theo bias > 1 (Baldwin & Kain 2006).
- Với hàng chục ô (lead × ngưỡng × metric), chọn ô đẹp sau khi thấy kết quả là rủi ro thật.
- `events.csv` chỉ giữ cửa sổ có ≥20/29 khung mưa, tức là đã nhìn vào khung đích: 4.230 thời điểm phát dự báo có đủ phủ trong 04–06/2023 chỉ còn 1.779 event; ca mưa tan và ca khởi phát gần như bị loại.
- Các ngày trong một đợt mưa tương quan với nhau; 67 ngày test có event không phải 67 mẫu độc lập.
- User đã chốt lead, ngưỡng và chỉ số chính (D-15). Reviewer phản biện (doubt-driven, chu kỳ 1) nêu các điểm trên.

## Decision
- **Chỉ số chính, chốt trước:** `P` = CSI ≥10 mm/h trung bình trên lead +70…+180 phút, contingency cộng dồn trên `eval_mask` (ADR-0001).
- **Tập ca** (D-28): `test_cases` = mọi cửa sổ có khung đầu ở :00/:30, đủ 29 khung phủ, không điều kiện theo mưa (4.230 ca). `test_events` (1.779) chỉ là tập phụ.
- **Ý nghĩa thống kê** (D-29): paired moving-block bootstrap trên chuỗi ngày lịch (khối 5 ngày; kiểm với 3 và 7), 10.000 lần, seed 0; "thắng" khi khoảng phân vị 95% của hiệu không chứa 0.
- **Chốt chặn bias** (D-30): "thắng" cần cả `P` và `P_QM` (CSI sau khớp phân vị từng model, từng lead, fit trên val).
- **Kỷ luật test** (D-31): phát triển và báo mốc trên val; test chấm một lần cho mỗi model đã đóng băng, có log truy cập; ngân sách tuning như nhau và ghi trước.
- **Sản phẩm được chấm** chốt trước cho từng metric (SPEC §5.2): ensemble chấm CSI trên probability-matched mean tính trên `eval_mask`, M = 8 ở bảng chính, CRPS fair cho mọi model.
- **Một script chấm:** `python -m nhabe eval`; mọi bảng trong `docs/results` sinh từ JSON của nó (CONSTRAINTS C4); run khác nguồn (hash) không được ghép cặp (C13).

## Alternatives Considered

### Báo nhiều chỉ số ngang hàng, không chốt chỉ số chính
- Bác: kết luận phụ thuộc ô được chọn sau.

### Chấm trên `events.csv`
- Nhược: chọn ca theo tương lai; FAR thấp giả; thưởng model "giữ mưa"; gần như không có ca khởi phát cho hướng C.
- Bác (đề xuất); giữ làm tập phụ.

### Bootstrap từng ngày độc lập, hoặc theo event
- Nhược: bỏ qua tương quan giữa các ngày trong đợt mưa (CI hẹp giả); theo event còn tệ hơn vì các event cùng ngày chồng nhau.
- Bác (đề xuất).

### Lưu toàn bộ dự báo rồi chấm sau
- Nhược: ~1,3 MB/ca/thành viên × 4.230 ca × hàng chục model.
- Bác: chấm cộng dồn khi suy luận, lưu contingency theo ngày và 30 ca trưng bày.

## Consequences
- Harness lưu contingency theo ngày lịch cho từng model để bootstrap mà không chạy lại model.
- Chi phí chấm tăng khoảng 2,4 lần so với 1.779 event (vẫn nhỏ so với train).
- Đổi chỉ số chính, ngưỡng hay tập ca sau khi thấy kết quả là vi phạm D-15 (test ghim hằng số, C11).
- Tiến độ từng mốc được đánh giá trên val; con số test chỉ có ở bước đóng băng (~20/11).

## Bổ sung (26/10, trước mọi kết quả)
- Bootstrap đổi sang khối vòng (D-40): điểm đầu khối chọn đều trong mọi ngày, khối vòng từ ngày cuối về ngày đầu, nên mọi ngày có cùng trọng số kỳ vọng. Moving-block thường cho ngày đầu và cuối lịch trọng số thấp (01/04 trên test: 0,22 so với 1,05).
- Chọn checkpoint (best so với last trên toàn val): P trước, hoà thì CSI ≥ 1 mm/h trung bình lead 7–18, hoà nữa thì checkpoint muộn hơn. Lý do: B0 có P = 0 ở mọi checkpoint và luật cũ giữ checkpoint đầu tiên.
- `P_QM` trên test chỉ fit từ run val của cùng `model_id` (cấu hình eval + sha256 checkpoint), chấm đủ ca, cùng mask và manifest; eval có `limit` không bao giờ ghi vào thư mục của run đầy đủ.
- Đóng băng (F-01): `nhabe freeze` ghim checkpoint bằng sha256; eval đóng băng từ chối checkpoint đã đổi.
