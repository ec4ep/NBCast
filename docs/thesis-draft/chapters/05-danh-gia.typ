#import "../lib.typ": *

= Giao thức đánh giá

== Nguyên tắc chung

Mọi mô hình, kể cả đối chứng, được chấm bởi *một chương trình duy nhất*. Chương trình nhận dự báo 20 khung cho mỗi ca,
so với khung radar quan sát, và cộng dồn số đếm theo từng ngày lịch. Không con số nào trong luận văn được tính bằng
tay hay bằng notebook: các bảng được sinh tự động từ thư mục kết quả, và một lệnh kiểm tra sinh lại từng bảng để phát
hiện mọi chỉnh sửa tay. Giao thức (chỉ số chính, ngưỡng, lead, tập ca, khoảng tin cậy, tiêu chí thắng) được chốt
*trước* khi có kết quả của mô hình đề xuất, và mọi quyết định được ghi kèm ngày.

== Ngưỡng, lead và chỉ số chính

Ngưỡng 1 / 5 / 10 / 20 / 30 mm/h (≈ 23,0 / 34,2 / 39,0 / 43,8 / 46,6 dBZ theo Marshall–Palmer); 50 mm/h chỉ ở phụ
lục. Mọi ngưỡng so bằng ≥.

*Chỉ số chính* là CSI ở mưa to, trung bình trên các lead +70…+180 phút:
$ P = 1/12 sum_(l=7)^(18) "CSI"_l (>= 10 "mm/h"). $
Số hit, miss, false alarm được cộng dồn trên toàn tập ca rồi mới chia, không lấy trung bình CSI của từng ca. Tầm
+70…+180 phút được chọn vì đây là nơi các phương pháp khác nhau rõ nhất và là nơi bài toán khó nhất.

*Chốt chặn bias.* Ở lead dài, dự báo vẽ dư mưa có thể tăng CSI một cách giả tạo @baldwin2006bias. Vì vậy một mô hình
chỉ được tính là *thắng* khi cả P lẫn P#sub[QM] đều có khoảng tin cậy của hiệu không chứa 0. P#sub[QM] là P tính lại
sau khi khớp phân vị (quantile mapping) phân phối dự báo của từng mô hình, từng lead, về phân phối quan sát; ánh xạ fit
trên val. Trên val và `val_indep` (tập con của val), P#sub[QM] là in-sample; chỉ trên test nó là out-of-sample.
Vì ánh xạ đơn điệu, số hit/miss/false alarm sau ánh xạ suy ra trực tiếp từ hai histogram lưu theo ngày, không phải
chạy lại mô hình.

== Ngưỡng quyết định tối ưu: P#sub[opt] <sec-danhgia-popt>

Ở mức kỹ năng của bài toán (CSI ≈ 0,04–0,07), CSI đạt cực đại khi bias khoảng 3 chứ không phải 1 @baldwin2006bias. Vì
vậy P#sub[QM] (bias ≈ 1) có thể bất lợi cho mọi mô hình như nhau, còn P thô thì thưởng cho mô hình dự báo dư. Tầng thứ ba
(D-64, chốt ngày 07/11, trước khi chấm test) cho mỗi mô hình ngưỡng quyết định của riêng nó: với mỗi lead, chọn ngưỡng
mm/h trên dự báo sao cho CSI ≥ 10 mm/h của quan sát là lớn nhất. Ngưỡng được chọn *ngoài mẫu* trên val, chia thành 5
khối ngày liên tiếp (fit trên 4 khối, chấm trên khối còn lại); khi nhiều ngưỡng cùng cho CSI cực đại thì lấy ngưỡng gần
10 mm/h nhất. Trên test, ngưỡng lấy từ lần chấm val của chính mô hình đó. Cũng như P#sub[QM], P#sub[opt] tính trực tiếp
từ histogram lưu theo ngày, không chạy lại mô hình.

*Luật thắng* (D-64): một mô hình được tính là hơn mô hình khác khi CI 95 % của *cả* ΔP#sub[QM] lẫn ΔP#sub[opt] đều không
chứa 0. P thô vẫn được báo, cùng bias, để người đọc thấy mô hình đạt CSI bằng cách nào.

== Các chỉ số phụ

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, left),
    stroke: 0.4pt + gray,
    table.header[*Chỉ số*][*Cách tính*][*Tập ca*],
    [CSI, POD, FAR, bias], [cộng dồn trên `eval_mask`], [toàn tập],
    [CSI pooled 4, 16 km], [max-pool k × k, stride k], [toàn tập],
    [FSS @roberts2008fss], [cửa sổ 1, 5, 9, 17 km], [toàn tập],
    [Lượng mưa 1 giờ], [tổng các lead theo giờ; MAE, CSI ≥ 10 và ≥ 20 mm], [toàn tập],
    [RAPSD], [cửa sổ 256 km ở tâm; tỉ số phổ dự báo/quan sát theo bước sóng 4–64 km], [`*_indep`],
    [CRPS (fair) @ferro2014fair], [dạng đóng; dự báo điểm thì CRPS = MAE], [`*_indep`],
    [Rank histogram, spread/skill], [phá thế hòa ngẫu nhiên @hamill2001rank], [`*_indep`],
    [Brier, reliability], [xác suất vượt 5/10/20 mm/h], [toàn tập],
  ),
  caption: [Các chỉ số phụ.],
)

*Mô hình ensemble.* Các chỉ số phân loại tính trên probability-matched mean (PMM) trong `eval_mask`; mọi ensemble
trong bảng chính dùng M = 8 thành viên.

*Kiểm tra cài đặt.* Contingency, FSS và RAPSD được viết lại thay vì gọi pysteps, vì pysteps dùng `>` cho contingency và
coi NaN là "không mưa". Mỗi chỉ số được đối chiếu với pysteps trong test tự động (ngưỡng trừ 10#super[−6]).

== Ý nghĩa thống kê

Số đếm được lưu theo ngày lịch, kể cả ngày khô. Khoảng tin cậy dùng *block bootstrap vòng* @politis1992circular: lấy
mẫu lại theo khối 5 ngày liên tiếp, khối được phép vòng từ ngày cuối về ngày đầu; 10.000 lần lặp, seed 0, khoảng phân
vị 95 %; kiểm độ nhạy với khối 3 và 7 ngày. Mỗi thống kê là tỉ số của tổng trên mẫu lặp. Hiệu giữa hai mô hình dùng
cùng trọng số ngày trong mỗi mẫu lặp (paired); hai run chỉ được ghép khi đã chấm cùng tập ca, cùng mask và cùng cấu
hình chấm (so bằng sha256), ngược lại chương trình từ chối.

== Kỷ luật dùng tập test <sec-test>

- Mọi lựa chọn (siêu tham số, hướng phát triển, checkpoint) chỉ dựa trên val.
- Ngân sách tuning như nhau: tối đa 4 cấu hình mỗi mô hình học được; lưới nhỏ cố định cho pysteps.
- Mỗi mô hình được tuyên bố trong luận văn được đóng băng bằng một config ghim checkpoint theo sha256. Test chỉ được
  chấm *một lần* cho mỗi mô hình đóng băng, và mọi lần truy cập test được ghi vào một log chỉ-ghi-thêm.

Đóng băng ngày 12/11/2026 (sớm hơn kế hoạch 23/11 vì không còn thí nghiệm đáng chạy thêm), chấm test cùng ngày.
Danh sách: các đối chứng (persistence, LK, S-PROG, NowcastNet zero-shot 1 km và 2 km, NowcastNet-FT hai bước,
SimVP-MSE; STEPS và STLDM chỉ trên `test_indep`), EvoSimVP, EvoSimVP-Ens, EvoSimVP-Ctx, SimVP-FACL-Ctx (một seed) và mô
hình đề xuất SimVP-FACL-Ctx-Ens. Các hàng ablation và các hướng mở rộng khác chỉ báo trên val.

== Tốc độ và tài nguyên

Số tham số; VRAM đỉnh; giây mỗi dự báo ở batch 1, lưới 512², trên RTX 3060 (5 lần khởi động, trung vị của 50 lần, đồng
bộ CUDA trước khi bấm giờ); mô hình ensemble báo thêm giây mỗi thành viên. pysteps đo trên CPU, ghi số luồng và tải
máy lúc đo.
