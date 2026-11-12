#import "../lib.typ": *

#let F = "b1_ctx_facl_ens"

= Kết luận và hướng phát triển

== Kết luận

Trên dữ liệu radar Nhà Bè, với cùng một giao thức đánh giá cho mọi mô hình:

- Mô hình đề xuất SimVP-FACL-Ctx-Ens hơn mọi mô hình so sánh trên tập test theo tiêu chí đã chốt trước (CI 95 % của
  cả ΔP#sub[QM] lẫn ΔP#sub[opt] không chứa 0). So với NowcastNet fine-tune GAN, đối chứng mạnh nhất, hiệu P#sub[opt]
  (GAN − đề xuất) là #dci(dref("test", "nowcastnet_ft_gan", "P_opt")) trên test và
  #dci(dref("test_indep", "nowcastnet_ft_gan", "P_opt")) trên `test_indep`.
- Về CSI thô, mô hình đề xuất và GAN không phân biệt được; lợi thế CSI thô của GAN đến từ dự báo dư. Báo CSI mà không báo
  bias và một phiên bản đã hiệu chỉnh bias thì dễ đánh giá sai mô hình.
- Loss có trọng số tạo bước nhảy lớn nhất về CSI thô nhưng chủ yếu là hiệu chỉnh cường độ. Prior chuyển động của
  NowcastNet không thêm kỹ năng định vị ở thang pixel; pretrain chỉ giúp prior so với prior khởi tạo ngẫu nhiên. FACL,
  ngữ cảnh và ensemble ba seed mỗi thứ thêm một phần nhỏ nhưng đáng tin cậy. Mô hình sinh, Doppler, CMAX và ảnh vệ tinh
  không cải thiện.
- Trường mưa thô của mô hình đề xuất mờ ở thang nhỏ và gần như không còn mưa trên 30 mm/h sau 30–60 phút. Ưu thế đã
  chứng minh là ưu thế về vị trí vùng mưa ≥ 10 mm/h sau khi hiệu chỉnh ngưỡng quyết định.

Luận văn không tuyên bố một kiến trúc đột phá. Đóng góp là một đánh giá công bằng, có kiểm định và có giả thuyết chốt
trước, trả lời câu hỏi yếu tố nào thật sự quan trọng cho dự báo mưa to 1–3 giờ từ dữ liệu một radar nhiệt đới, cùng một
mô hình đơn giản (SimVP-v2 không prior) vượt các đối chứng khi được đánh giá công bằng.

== Tiến độ

Thí nghiệm kết thúc ngày 12/11/2026: các mô hình được đóng băng và chấm test một lần ngay trong ngày, sớm hơn kế hoạch
(23–24/11) vì không còn thí nghiệm đáng chạy thêm. Phần còn lại đến hạn nộp (cuối tháng 11) là hoàn thiện văn bản.

== Hướng phát triển

- Trường môi trường từ NWP (CAPE, độ ẩm cột, gió tầng thấp) lấy từ bản dự báo phát hành ≥ 6 giờ trước t#sub[0] (GFS);
  ERA5 chỉ làm cận trên vì cửa sổ đồng hóa 12 giờ đã chứa chính các cơn dông cần dự báo.
- Mở rộng vệ tinh: miền rộng hơn tầm radar để thấy hệ mây từ xa, hiệu chỉnh thị sai (đỉnh mây sâu lệch 10–13 km), thêm
  kênh, pretrain bộ mã hóa ảnh vệ tinh trên SEVIR.
- Sét (WWLLN, GLD360 là dữ liệu thương mại), vận tốc Doppler đã khử gấp, ghép nhiều radar Việt Nam.
- Pretrain trên radar ở vùng khí hậu gần hơn (HKO-7, Thượng Hải 2020, MRMS Caribbean/Guam).
- Giảm độ mờ ở thang nhỏ: mô hình khuếch tán làm tinh phần dư (CasCast, DiffCast) khi có tài nguyên lớn hơn một GPU
  12 GB; học trong hệ quy chiếu Lagrange (kiểu L-CNN).
- Loss nhắm thẳng vào CSI (soft-CSI), loss phân vị theo lead, chưng cất ngắn → dài (SimCast).
- Hiệu chỉnh isotonic cho xác suất vượt ngưỡng; đánh giá bằng lượng mưa trạm đo để kiểm tra quan hệ Z–R; dự báo viên
  chấm mù; chạy thời gian thực với độ trễ dữ liệu thật.
