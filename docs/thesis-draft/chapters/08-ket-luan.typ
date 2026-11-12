#import "../lib.typ": *

= Kết luận và kế hoạch hoàn thành

== Kết luận sơ bộ

#prelim[
  Trên tập validation của radar Nhà Bè, với cùng một giao thức đánh giá cho mọi mô hình:

  - Mô hình B4 (prior evolution của NowcastNet + SimVP-v2 học phần dư + L1 có trọng số + nhánh vượt ngưỡng) đạt P
    #Pe("val", "b4"), hơn có ý nghĩa persistence, pysteps và NowcastNet zero-shot.
  - So với NowcastNet fine-tune GAN, đối chứng mạnh nhất, B4 không phân biệt được về CSI thô nhưng hơn rõ sau khi hiệu
    chỉnh bias; lợi thế CSI của GAN chủ yếu đến từ dự báo dư.
  - Loss có trọng số tạo bước nhảy lớn nhất về CSI nhưng chủ yếu là hiệu chỉnh cường độ; pretrain là yếu tố còn tạo
    khác biệt sau khi hiệu chỉnh bias. Loss phổ, ngữ cảnh và mô hình sinh chỉ thay đổi kết quả ở mức nhỏ, hoặc tăng CSI
    nhờ dự báo dư.
]

Luận văn không tuyên bố một kiến trúc đột phá. Đóng góp là một đánh giá công bằng, có kiểm định và có giả thuyết chốt
trước, trả lời câu hỏi yếu tố nào thật sự quan trọng cho dự báo mưa to 1–3 giờ từ dữ liệu một radar nhiệt đới.

== Kế hoạch hoàn thành

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    stroke: 0.4pt + gray,
    table.header[*Thời gian*][*Công việc*],
    [đến 07/11], [Seed, trục D, hướng C (kể cả C-film), B4+GAN, xác suất hiệu chỉnh bằng khí hậu, B4-cmax: xong],
    [07–10/11], [Báo cáo 3 tầng với P_opt (D-64); FACL + ngữ cảnh trên hai backbone (D-65); tải Himawari, mô hình
      thêm vệ tinh và đối chứng vệ tinh xáo trộn (D-66)],
    [10–16/11], [Cấu hình thắng: thêm 2 seed và ensemble; hiệu chỉnh xác suất của nhánh vượt ngưỡng; vệ tinh trên
      backbone còn lại nếu cần],
    [17–22/11], [Dự phòng chạy lại; chốt mô hình cuối theo luật đã đăng ký (P_QM và P_opt trên val, kiểm tra trên
      `val_indep`)],
    [23–24/11], [Đóng băng; chấm test một lần (máy GPU + laptop); xuất bảng và hình],
    [25–30/11], [Hoàn thiện luận văn theo kết quả test; hạn nộp coi như 30/11 (nộp đầu tháng 12)],
  ),
  caption: [Kế hoạch đến hạn nộp (cập nhật 07/11).],
)

== Hướng phát triển

Các hướng để dành có chủ đích (D-67, 07/11); vệ tinh Himawari và hiệu chỉnh ngưỡng theo lead đang được làm trong luận
văn (D-64, D-66) nên không còn trong danh sách.

- Trường môi trường từ NWP (CAPE, độ ẩm cột, gió tầng thấp) lấy từ bản dự báo phát hành ≥ 6 giờ trước t#sub[0] (GFS);
  ERA5 chỉ làm cận trên vì cửa sổ đồng hóa 12 giờ đã chứa chính các cơn dông cần dự báo. Bằng chứng ở 1–3 giờ còn yếu.
- Mở rộng vệ tinh: miền rộng hơn tầm radar, hiệu chỉnh thị sai (đỉnh mây sâu lệch 10–13 km), thêm kênh, pretrain bộ mã
  hóa ảnh vệ tinh trên SEVIR.
- Sét (WWLLN, GLD360 là dữ liệu thương mại), vận tốc Doppler đã khử gấp, ghép nhiều radar Việt Nam.
- Pretrain trên radar ở vùng khí hậu gần hơn (HKO-7, Thượng Hải 2020, MRMS Caribbean/Guam); prior pretrain trên dữ liệu
  Mỹ chỉ hơn prior ngẫu nhiên, không hơn mô hình bỏ prior.
- Mô hình khuếch tán làm tinh phần dư (CasCast, DiffCast): vượt một GPU 12 GB; lợi ích giảm trên backbone mạnh.
- Học trong hệ quy chiếu Lagrange (kiểu L-CNN): dời cả 9 khung quá khứ về vị trí tại t#sub[0] theo trường chuyển động
  rồi để mạng chỉ học phần tăng/giảm cường độ; luận văn mới làm một phần ý này (B3/B4 học phần dư trên dự báo đã dời).
- Loss nhắm vào CSI (soft-CSI), loss phân vị theo lead, chưng cất ngắn → dài (SimCast); TTA xoay/lật cho mô hình
  đẳng biến (bờ biển và gió mùa phá đối xứng).
- Đánh giá bằng lượng mưa trạm đo để kiểm tra quan hệ Z–R; hiệu chỉnh isotonic cho xác suất vượt ngưỡng; dự báo viên
  chấm mù; chạy thời gian thực với độ trễ dữ liệu thật.
