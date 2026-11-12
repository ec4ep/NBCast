#import "../lib.typ": *

#let F = "b1_ctx_facl_ens"

Luận văn nghiên cứu bài toán dự báo mưa ngắn hạn 0–3 giờ (short-term rainfall forecasting, thường gọi là
precipitation nowcasting) từ ảnh radar thời tiết Nhà Bè (TP.HCM), giai đoạn 07/2020–06/2023. Từ 9 khung radar quá
khứ (80 phút), mô hình dự báo 20 khung tiếp theo (+10 đến +200 phút) trên lưới 512 × 512 km, độ phân giải 1 km.
Trọng tâm là mưa to (≥ 10 mm/h) ở tầm dự báo dài, nơi các phương pháp ngoại suy và học sâu thông thường đều suy
giảm nhanh.

Luận văn có hai phần đóng góp. Thứ nhất, một *giao thức đánh giá công bằng* cho radar đơn: tập ca không lọc theo
mưa, chia tập theo ngày có ngày đệm, một chương trình chấm duy nhất cho mọi mô hình, khoảng tin cậy bằng block
bootstrap theo ngày, báo cáo ba tầng (P thô, P#sub[QM] sau khớp phân vị, P#sub[opt] ở ngưỡng quyết định tối ưu chọn
ngoài mẫu) để tách kỹ năng định vị khỏi bias, và các giả thuyết được ghi lại *trước* khi có kết quả. Tám đối chứng được
chạy lại trên cùng giao thức: persistence, pysteps (Lucas–Kanade, S-PROG, STEPS), NowcastNet (zero-shot và fine-tune
hai bước), SimVP-v2 và STLDM. Thứ hai, mô hình đề xuất *SimVP-FACL-Ctx-Ens*: ba lần train SimVP-v2 với L1 có trọng số
theo cường độ, loss phổ FACL, ngữ cảnh thời gian và khí hậu theo giờ và nhánh xác suất vượt ngưỡng, gộp bằng PMM, kèm
ngưỡng quyết định theo từng lead chọn trên val.

Trên tập test (04–06/2023, #int-vi(run("test", F).n_cases) ca, chấm một lần sau khi đóng băng), mô hình đề xuất đạt
P#sub[opt] #POPTe("test", F, nd: 3) và P#sub[QM] #PQMe("test", F, nd: 3), hơn mọi mô hình so sánh theo tiêu chí đã chốt
(CI 95 % của cả hai hiệu không chứa 0), kể cả NowcastNet fine-tune GAN, đối chứng mạnh nhất (P#sub[opt]
#POPTe("test", "nowcastnet_ft_gan", nd: 3)). Về CSI thô hai mô hình không phân biệt được, vì GAN đạt CSI nhờ dự báo
diện tích mưa to gấp hơn hai lần thực tế. Các phát hiện chính: (i) loss có trọng số tạo bước nhảy lớn nhất về CSI thô
nhưng chủ yếu bằng cách sửa phân phối cường độ; (ii) prior chuyển động của NowcastNet không thêm kỹ năng định vị ở thang
pixel và được bỏ khỏi mô hình cuối, dù pretrain giúp prior hơn hẳn prior khởi tạo ngẫu nhiên; (iii) FACL, ngữ cảnh và
ensemble ba seed mỗi thứ thêm một phần nhỏ nhưng đáng tin cậy; (iv) mô hình sinh (head flow matching, STLDM), vận tốc
Doppler, CMAX và ảnh vệ tinh Himawari không cải thiện; (v) trường mưa thô của mô hình đề xuất mờ ở thang nhỏ và dự báo
thiếu mưa trên 20 mm/h, nên ưu thế của nó là ưu thế về vị trí vùng mưa ≥ 10 mm/h sau khi hiệu chỉnh ngưỡng.

*Từ khóa:* dự báo mưa ngắn hạn, radar thời tiết, học sâu, NowcastNet, SimVP, đánh giá công bằng, Nhà Bè.
