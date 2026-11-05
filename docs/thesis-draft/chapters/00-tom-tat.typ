#import "../lib.typ": *

Luận văn nghiên cứu bài toán dự báo mưa ngắn hạn 0–3 giờ (short-term rainfall forecasting, thường gọi là
precipitation nowcasting) từ ảnh radar thời tiết Nhà Bè (TP.HCM), giai đoạn 07/2020–06/2023. Từ 9 khung radar quá
khứ (80 phút), mô hình dự báo 20 khung tiếp theo (+10 đến +200 phút) trên lưới 512 × 512 km, độ phân giải 1 km.
Trọng tâm là mưa to (≥ 10 mm/h) ở tầm dự báo dài, nơi các phương pháp ngoại suy và học sâu thông thường đều suy
giảm nhanh.

Luận văn có hai phần đóng góp. Thứ nhất, một *giao thức đánh giá công bằng* cho radar đơn: tập ca không lọc theo
mưa, chia tập theo ngày có ngày đệm, một chương trình chấm duy nhất cho mọi mô hình, khoảng tin cậy bằng block
bootstrap theo ngày, chốt chặn bias bằng khớp phân vị (quantile mapping), và các giả thuyết được ghi lại *trước*
khi có kết quả. Tám đối chứng được chạy lại trên cùng giao thức: persistence, pysteps (Lucas–Kanade, S-PROG,
STEPS), NowcastNet (zero-shot và fine-tune hai bước), SimVP-v2 và STLDM. Thứ hai, mô hình B: SimVP-v2 học phần dư
trên một prior chuyển động lấy từ mạng evolution của NowcastNet, train bằng L1 có trọng số theo cường độ và có
thêm nhánh xác suất vượt ngưỡng. Các hướng mở rộng được kiểm định bằng giả thuyết chốt trước: ngữ cảnh thời gian
và khí hậu theo giờ, head sinh flow matching (A), vận tốc Doppler (C) và pretrain (trục D).

#prelim[
  Trên tập validation (3.373 ca), chỉ số chính P (CSI ≥ 10 mm/h trung bình trên +70…+180 phút) của B4 là
  #Pe("val", "b4"), so với persistence #Pe("val", "persistence"), pysteps LK #Pe("val", "lk_b0"), NowcastNet
  zero-shot 2 km #Pe("val", "nowcastnet_zs_2km") và NowcastNet fine-tune GAN #Pe("val", "nowcastnet_ft_gan").
  Bản có ngữ cảnh B4-ctx đạt #Pe("val", "b4_ctx"). Các phát hiện chính đến lúc này: (i) loss có trọng số tạo bước
  nhảy lớn nhất về CSI nhưng chủ yếu bằng cách sửa phân phối cường độ: sau khớp phân vị, SimVP-v2 train bằng MSE gần
  bằng B4; (ii) CSI cao của NowcastNet fine-tune GAN phần lớn đến từ dự báo dư (bias
  #val("val", "nowcastnet_ft_gan", "bias10", nd: 2)), và sau khi khớp phân vị thì B4 hơn rõ; (iii) khởi tạo prior từ
  weights NowcastNet (pretrain trên dữ liệu Mỹ) cải thiện kỹ năng thật so với train từ đầu, kể cả sau khớp phân vị;
  (iv) ngữ cảnh thời gian chủ yếu hiệu chỉnh lượng mưa chứ không thêm kỹ năng định vị; (v) các mô hình sinh (head flow
  matching, STLDM) không hơn mô hình tất định sau khi hiệu chỉnh bias.
]

#pending[06–09/11/2026][Ba seed của B4, hướng C (Doppler), các điểm 10/25/50 % của trục D, tốc độ trên RTX 3060 và
  lần chấm test duy nhất. Tóm tắt sẽ được viết lại theo kết quả test.]

*Từ khóa:* dự báo mưa ngắn hạn, radar thời tiết, học sâu, NowcastNet, SimVP, đánh giá công bằng, Nhà Bè.
