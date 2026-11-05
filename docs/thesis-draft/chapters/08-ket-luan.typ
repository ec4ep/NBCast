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
    [03–04/11], [Tốc độ trên RTX 3060; B4 trên `val_indep`; seed 1 và 2 của B4],
    [04–05/11], [Trục D mức 25 % (pretrain và từ đầu); chấm các seed và trục D],
    [05–06/11], [Hướng C: C-base và C, chấm theo giai đoạn vòng đời],
    [đến 07/11], [Trục D mức 10 % và 50 % (máy thứ hai); dự phòng chạy lại],
    [08–09/11], [Đóng băng mô hình; chấm test một lần; xuất bảng và hình],
    [10–23/11], [Hoàn thiện luận văn theo kết quả test],
    [24–26/11], [Sửa bài, chuẩn bị trình bày; hạn nộp 26/11],
  ),
  caption: [Kế hoạch đến hạn nộp.],
)

== Hướng phát triển

- Thêm nguồn thông tin ngoài reflectivity: vệ tinh (Himawari), sản phẩm NWP (độ ẩm, CAPE), vận tốc Doppler đã khử gấp.
- Pretrain trên nhiều radar trong khu vực rồi fine-tune cho từng radar.
- Hiệu chỉnh hậu kỳ theo giờ và theo lead như một bước rẻ, tách khỏi mô hình.
- Học trong hệ quy chiếu Lagrange (kiểu L-CNN): dời cả 9 khung quá khứ về vị trí tại t#sub[0] theo trường chuyển động
  rồi để mạng chỉ học phần tăng/giảm cường độ; luận văn mới làm một phần ý này (B3/B4 học phần dư trên dự báo đã dời).
- Đánh giá bằng lượng mưa trạm đo để kiểm tra quan hệ Z–R.
