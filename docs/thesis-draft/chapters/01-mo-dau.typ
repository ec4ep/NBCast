#import "../lib.typ": *

= Mở đầu

== Bối cảnh

TP.HCM chịu mưa đối lưu mạnh trong mùa mưa (khoảng tháng 5 đến tháng 11). Các cơn mưa này hình thành và phát triển
trong vòng một đến vài giờ, thường vào buổi chiều, và gây ngập cục bộ chỉ sau vài chục phút mưa to. Mô hình dự báo số
trị (NWP) cần thời gian đồng hóa quan sát nên chưa phản ánh kịp các ô đối lưu mới ở quy mô 0–3 giờ. Ở quy mô này,
nguồn thông tin trực tiếp nhất là radar thời tiết: một chuỗi ảnh reflectivity cập nhật mỗi 10 phút, độ phân giải
khoảng 1 km.

Theo phân loại của WMO, nowcasting là 0–2 giờ, very short-range là tới 12 giờ. Luận văn dự báo tới 3 giờ
(+10 đến +200 phút), nên dùng thuật ngữ *dự báo mưa ngắn hạn* (short-term rainfall forecasting) và định nghĩa rõ
"ngắn hạn" là 0–3 giờ; từ khóa "precipitation nowcasting" vẫn được dùng để nối với tài liệu quốc tế.

Hai nhóm phương pháp chính là ngoại suy theo chuyển động (pysteps @pulkkinen2019pysteps) và học sâu, từ
ConvLSTM @shi2015convlstm tới các mô hình kết hợp vật lý như NowcastNet @zhang2023nowcastnet và các mô hình sinh
(GAN, diffusion, flow matching). Phần lớn các mô hình học sâu được phát triển và đánh giá trên các bộ dữ liệu lớn
của Mỹ, Trung Quốc hay Hồng Kông, với giao thức khác nhau giữa các bài; số liệu giữa các bài vì thế không so trực
tiếp được với nhau (xem @sec-tq-danhgia).

== Điểm xuất phát: đồ án trước

Đồ án tốt nghiệp trước của nhóm đã xây dựng một mô hình U-Net với bottleneck Transformer cho radar Nhà Bè: 6 khung
vào, 6 khung ra (tới +60 phút), lưới 360 × 360, train bằng MAE có trọng số trong không gian log của cường độ mưa
(pixel ≥ 10 mm/h nặng gấp 8 lần) cộng loss gradient. Luận văn này kế thừa hai ý tưởng của đồ án đó: tập trung vào
mưa to, và loss có trọng số theo cường độ. Luận văn mở rộng ở bốn điểm:

- *Tầm dự báo dài gấp ba*: 20 khung, tới +200 phút; chỉ số chính đo ở +70…+180 phút, nơi bài toán khó nhất.
- *Đánh giá công bằng và có kiểm định*: tám đối chứng chạy lại trên cùng giao thức, cùng chương trình chấm, khoảng
  tin cậy theo ngày, chốt chặn bias.
- *Đầu ra xác suất*: xác suất vượt 5/10/20 mm/h, đánh giá bằng Brier và reliability.
- *Các hướng mở rộng được kiểm định bằng giả thuyết chốt trước*: prior vật lý, ngữ cảnh, mô hình sinh, Doppler,
  pretrain.

Mô hình của đồ án trước không được chạy lại theo giao thức mới, nên không có trong các bảng so sánh (xem
@sec-hanche).

== Mục tiêu và câu hỏi nghiên cứu

Mục tiêu là xây dựng và đánh giá công bằng một mô hình dự báo mưa ngắn hạn 0–3 giờ cho radar Nhà Bè, ưu tiên mưa
to, chạy được trên một GPU 12 GB. Các câu hỏi nghiên cứu:

/ RQ1: Mô hình đề xuất có hơn các phương pháp hiện đại (ngoại suy pysteps, NowcastNet zero-shot và fine-tune,
  SimVP-v2, STLDM) về độ chính xác mưa to ở tầm 1–3 giờ khi đánh giá trên cùng giao thức không? Mức hơn có còn khi
  loại ảnh hưởng của bias không?
/ RQ2: Thành phần nào của mô hình thật sự đóng góp: hàm mất mát, loss phổ, prior chuyển động, hay nhánh xác suất?
/ RQ3: Thông tin ngữ cảnh (giờ trong ngày, mùa, khí hậu mưa theo giờ) có cải thiện dự báo không, và cải thiện ở
  khía cạnh nào?
/ RQ4: Một head sinh (flow matching) gắn trên mô hình tất định có cải thiện dự báo trên lượng dữ liệu của một radar
  không?
/ RQ5: Vận tốc Doppler có giúp dự báo các ca đối lưu khởi phát và phát triển không?
/ RQ6: Khởi tạo từ một mô hình pretrain trên dữ liệu nước ngoài (NowcastNet, MRMS) có lợi so với train từ đầu
  không, và lợi ích thay đổi thế nào theo lượng dữ liệu?

== Đóng góp

+ Bộ dữ liệu và giao thức đánh giá cho radar Nhà Bè: luồng hybrid scan có mask, tập ca không lọc theo mưa, chia tập
  theo ngày có ngày đệm, chương trình chấm duy nhất với khoảng tin cậy block bootstrap và chốt chặn bias.
+ Đánh giá lại tám phương pháp đối chứng trên cùng giao thức, trong đó có NowcastNet fine-tune hai bước và STLDM.
+ Mô hình đề xuất SimVP-FACL-Ctx-Ens (SimVP-v2 + L1 có trọng số + loss phổ FACL + ngữ cảnh thời gian và khí hậu +
  nhánh vượt ngưỡng, ensemble ba seed, ngưỡng quyết định theo lead) và bảng ablation từng thành phần.
+ Báo cáo ba tầng P, P#sub[QM], P#sub[opt], tách kỹ năng định vị khỏi bias.
+ Kết quả của các hướng mở rộng (ngữ cảnh, prior evolution, mô hình sinh, Doppler, CMAX, ảnh vệ tinh, pretrain), kể cả
  kết quả âm, mỗi hướng kèm giả thuyết chốt trước.

Luận văn không tuyên bố một kiến trúc đột phá. Đóng góp chính là trả lời có kiểm định câu hỏi: *trên dữ liệu
radar đơn, lượng dữ liệu nhỏ, yếu tố nào thật sự quan trọng cho dự báo mưa to 1–3 giờ?*

== Phạm vi

- Chỉ dùng dữ liệu radar Nhà Bè; không dùng MRMS, SEVIR hay HKO-7 làm dữ liệu train hoặc test.
- Mô hình cuối chỉ dùng radar; ảnh vệ tinh Himawari được thử như một hướng mở rộng và không được giữ; không dùng
  sản phẩm NWP.
- Quan hệ Z–R cố định Marshall–Palmer @marshall1948; không hiệu chỉnh bằng vũ lượng kế.
- Không chạy lại Earthformer và FlowCast (chi phí vượt một GPU 12 GB trong thời gian của luận văn).
- Phần cứng: một RTX 3060 12 GB (máy chính) và một RTX 3060 Laptop 6 GB; không dùng cloud.

== Cấu trúc luận văn

Chương 2 tổng quan các phương pháp và thực hành đánh giá. Chương 3 mô tả dữ liệu, mask và cách chia tập. Chương 4
trình bày các mô hình đối chứng, mô hình đề xuất và các hướng mở rộng. Chương 5 trình bày giao thức đánh giá.
Chương 6 báo cáo kết quả trên val và trên test. Chương 7 thảo luận và nêu hạn chế. Chương 8 kết luận và nêu hướng phát
triển.
