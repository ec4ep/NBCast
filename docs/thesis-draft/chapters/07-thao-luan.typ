#import "../lib.typ": *

= Thảo luận

== Điều gì thật sự quan trọng trên dữ liệu một radar

Kết quả trên val và test cho một bức tranh nhất quán. Trên 3 năm dữ liệu của một radar, các mô hình mạnh đều hội tụ quanh cùng
một mức kỹ năng ở tầm 1–3 giờ, và các khác biệt lớn đến từ những yếu tố đơn giản:

+ *Hàm mất mát sửa cường độ, không sửa vị trí.* Đổi MSE sang L1 có trọng số theo cường độ là bước nhảy lớn nhất về CSI
  (SimVP-MSE → SimVP-WL1). Với MSE, mô hình dự báo trung bình có điều kiện, và trung bình có điều kiện của mưa to ở tầm 2–3 giờ là
  mưa nhẹ. Nhưng sau khớp phân vị, SimVP-MSE gần bằng SimVP-WL1 và EvoSimVP: mô hình train bằng MSE đã đặt mưa gần đúng chỗ, chỉ với cường
  độ quá thấp. Nói cách khác, phần lớn mức tăng CSI của loss có trọng số là hiệu chỉnh, không phải kỹ năng mới.
+ *Prior chuyển động không thêm kỹ năng định vị.* Prior evolution lấy từ NowcastNet (học trên dữ liệu Mỹ) hơn hẳn
  cùng prior khởi tạo ngẫu nhiên, nhưng hai mô hình chỉ khác nhau ở prior (EvoSimVP-Ctx-FACL và SimVP-FACL-Ctx) không
  phân biệt được sau hiệu chỉnh bias. Prior đã pretrain chỉ bù lại phần mà chính nó lấy đi khi khởi tạo ngẫu nhiên; mô
  hình cuối bỏ prior.
+ *Các thành phần bổ sung* chỉ thay đổi kết quả ở mức nhỏ. FACL, ngữ cảnh và ensemble ba seed mỗi thứ thêm khoảng
  0,002–0,004 về P#sub[opt], nhỏ nhưng đáng tin cậy và cộng dồn được; loss phổ PCPSD, head sinh, Doppler, CMAX và ảnh
  vệ tinh không thêm gì.

Nhận xét này phù hợp với tổng quan: trên dữ liệu một radar, phần sinh của các mô hình hiện đại chỉ tăng CSI theo pixel
vài phần trăm (@sec-tq-danhgia). Trần kỹ năng ở đây đến từ việc *thiếu thông tin* trong 80 phút reflectivity gần
nhất, không phải từ việc thiếu kiến trúc.

== CSI cao không đồng nghĩa với kỹ năng cao

NowcastNet fine-tune bằng GAN đạt CSI cao nhất trong các đối chứng nhưng vẽ diện tích mưa to gấp khoảng hai lần thực
tế. Ở lead dài, khi vị trí mưa đã khó đoán, vẽ rộng hơn làm tăng số hit nhanh hơn số false alarm, nên CSI tăng
@baldwin2006bias. Chốt chặn P#sub[QM] cho thấy rõ điều này: sau khi đưa mọi mô hình về cùng phân phối cường độ, thứ
tự thay đổi. Một kết luận phương pháp của luận văn là: báo CSI mà không báo bias và một phiên bản đã hiệu chỉnh bias
thì dễ đánh giá sai mô hình, nhất là với mô hình sinh và mô hình train bằng loss có trọng số.

== Ngữ cảnh: hiệu chỉnh chứ không phải dự báo <sec-tl-ngucanh>

Hướng ngữ cảnh chỉ thắng một phần vì loại thông tin nó đưa vào. Bốn số giờ và mùa, và bản đồ tần suất mưa theo giờ đã
làm trơn, mô tả khí hậu: giờ này, vùng này, thường mưa nhiều cỡ nào. Chúng sửa đúng lỗi hệ thống đã chẩn đoán (bias của
B4 đổi theo giờ trong ngày), tức là một bài toán hiệu chỉnh. Hiệu chỉnh thì khớp phân vị cũng làm được, nên sau khớp
phân vị lợi ích gần như mất. Lợi ích còn lại nằm ở thang vùng (CSI pooled 16 km) và ở nhóm khởi phát + phát triển, nơi
biết "buổi chiều hay mưa" là có ích. Ở ngưỡng cao, khi mô hình bị đẩy lên dự báo mạnh hơn, xác suất vượt ngưỡng trở nên
tự tin quá mức (Brier ≥ 20 mm/h xấu đi). Muốn có thứ thật sự mới, phải đưa vào thông tin mà reflectivity không có.
Luận văn đã thử ba nguồn như vậy (vận tốc Doppler, CMAX và ảnh vệ tinh Himawari), và không nguồn nào giúp ở dạng đã
thử (@sec-kq-ngucanh và các mục sau trong chương 6).

== Mô hình sinh trên dữ liệu nhỏ

Cả hai mô hình sinh (head flow matching và STLDM) đều không hơn mô hình tất định sau khi hiệu chỉnh bias. Các bài gốc
của mô hình sinh dùng dữ liệu và tài nguyên lớn hơn nhiều (hàng chục đến hàng trăm GPU-giờ trên A100/H100). Trên khoảng
30.000 ca train và một GPU 12 GB, head sinh hoặc học một phép sửa gần như tất định (với loss không trọng số), hoặc bị đẩy
sang dự báo dư (với loss có trọng số): khi đó CSI thô cao hơn cả EvoSimVP, nhưng sau khớp phân vị lại thấp hơn. Đây là một kết
quả âm có giá trị cho các radar có ít dữ liệu: nên đầu tư vào pretrain và hiệu chỉnh trước khi đầu tư vào mô hình sinh,
và luôn báo CSI cùng bias.

== Hạn chế <sec-hanche>

- *Một seed* cho phần lớn các hàng; chỉ SimVP-MSE, EvoSimVP và mô hình đề xuất có 3 seed. Các hiệu nhỏ (cỡ
  0,001–0,005) cần được đọc cùng độ dao động giữa các seed (khoảng ±0,003 về P#sub[opt] trên `val_indep`).
- *Ngưỡng quyết định và khớp phân vị fit trên val*, cùng tập dùng để chọn mô hình; số trên val vì thế hơi lạc quan, và
  kết luận cuối dựa trên test.
- *Trường mưa thô mờ và dự báo thiếu mưa lớn*: ở bước sóng 4 km, phổ của mô hình đề xuất thấp hơn quan sát 23–26 dB, và
  gần như không còn pixel nào ≥ 30 mm/h sau 30–60 phút. Trường mưa thô không nên dùng trực tiếp để ước lượng cường độ
  mưa lớn.
- *Xác suất vượt ngưỡng quá tự tin*; hiệu chỉnh bằng khí hậu theo giờ chỉ đưa nó về ngang khí hậu.
- *Mô hình của đồ án trước không được chạy lại* theo giao thức mới (khác tầm dự báo, lưới và cách chia tập), nên luận
  văn không có so sánh định lượng trực tiếp với nó.
- *Truth là sản phẩm radar* (hybrid scan, Z–R Marshall–Palmer cố định), không phải lượng mưa đo tại trạm.
- *Khu vực che chắn* được lấp bằng cmax và loại khỏi chấm; còn sót clutter yếu ở phía nam, cách radar 5–14 km.
- *Vận tốc Doppler chưa được khử gấp*.
- *Tập test chỉ gồm 04–06/2023*, đầu mùa mưa.
- *Ngân sách tính toán* (một GPU 12 GB, trần 12 giờ mỗi run) giới hạn kích thước mô hình, đặc biệt với STLDM (crop 128²)
  và mô hình sinh.
