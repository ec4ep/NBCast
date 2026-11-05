#import "../lib.typ": *

= Dữ liệu

== Radar Nhà Bè và tiền xử lý

Dữ liệu là radar thời tiết Nhà Bè (TP.HCM), hệ thống Vaisala IRIS, từ 07/2020 tới 06/2023, lưu thành 30 tệp nén.
Tháng 07/2020 là dữ liệu khối thô (RAW volume); từ 02/2021 là các sản phẩm đã dựng sẵn (PPI, CAPPI, cực đại cột
cmax). Hai cấu hình quét được dùng:

- *CD1*: tầm xa, cho reflectivity. Vận tốc Nyquist chỉ 4 m/s nên không dùng cho vận tốc.
- *CD2*: Doppler, bán kính khoảng 120 km; dùng cho vận tốc xuyên tâm của hướng C.

Tiền xử lý (công cụ `radar_prep`):

- chiếu lên lưới đẳng cự phương vị tâm radar, 512 × 512 ô, mỗi ô 1 km, hàng 0 ở phía bắc;
- mỗi khung 10 phút theo slot UTC;
- lọc nhiễu vô tuyến dạng tia (RLAN và các nguồn phát khác), xuất hiện nhiều nhất vào 05–06/2021;
- đổi dBZ sang cường độ mưa theo Marshall–Palmer Z = 200 R#super[1,6] @marshall1948, kẹp trong 15–55 dBZ
  (khoảng 0,32–100 mm/h).

*Luồng dùng chung `NHB_CD1_hyb` (hybrid scan).* Dùng PPI góc ngẩng 0,5° nơi có phủ; khu vực bị che chắn (tây nam năm
2020, tây bắc từ 2021, khoảng 14 % diện tích) được lấp bằng cmax. Tổng cộng 125.199 khung; 120.506 khung có phần
lấp bằng cmax, 4.693 khung không có cmax nên khu vực che chắn để trống. Luồng này là input và truth của mọi mô hình
và metric. Hybrid được chọn thay cho cmax vì gần mưa mặt đất hơn: trên 80 sự kiện, CSI tương đương nhưng bias thấp
hơn (1,24 so với 1,53 ở ngưỡng ≥ 1 mm/h, +60 phút).

*Mã hóa.* Mỗi khung lưu PNG 16 bit với `png = round((R + 3)·10)`, `png = 0` là không có phủ. Mọi giá trị hợp lệ qua
mã hóa rồi giải mã giữ nguyên, sai số giải mã của R tối đa 0,05 mm/h. Truth là bội số 0,1 mm/h nên mọi ngưỡng so
bằng ≥.

== Clutter và mask

Bản đồ clutter tĩnh tính trên 93.759 khung của ngày train: một pixel là clutter khi tần suất có echo ≥ 20 dBZ vừa bất
thường so với lân cận (≥ 3 lần trung vị trong cửa sổ 15 km và ≥ 10 %), vừa ổn định (độ lệch chuẩn dBZ ≤ 5,53). Có 7
pixel đạt cả hai điều kiện, đều cách radar 1,6–4,5 km. Trên 5.185 cặp khung val khô, bản đồ loại 8,5 % số "hit" giả
của persistence.

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, left),
    stroke: 0.4pt + gray,
    table.header[*Mask*][*Định nghĩa*][*Dùng cho*],
    [`cover`], [có phủ radar (`png > 0`)], [input, loss, chấm],
    [`filled`], [khu vực lấp bằng cmax (giá trị cực đại cột, đọc cao)], [loại khỏi loss và chấm],
    [`clutter`], [7 pixel tĩnh], [NaN ở input và target],
    [`region`], [384 × 384 km ở tâm], [chỉ khi chấm],
    [`eval_mask`], [`cover` & ¬`filled` & ¬`clutter` & `region`], [mọi metric],
    [`loss_mask`], [`cover` & ¬`filled` & ¬`clutter`], [loss khi train],
  ),
  caption: [Các mask dùng chung cho mọi mô hình.],
)

Khu vực lấp bằng cmax bị loại khỏi chấm vì giá trị ở đó cao hơn mưa mặt đất; giữ lại thì mô hình học theo độ lệch đó
sẽ được thưởng sai. Kiểm tra theo tháng (chỉ báo cáo, không hiệu chỉnh) cho thấy tỉ lệ diện tích ≥ 35 dBZ / ≥ 20 dBZ
ở 11/2021 và 05/2022 thấp hơn một nửa so với cùng tháng các năm khác; các tháng test 04–06/2023 không bất thường.

== Tập ca và chia tập

*Định nghĩa ca.* Một ca là cửa sổ 29 khung liên tiếp (9 khung vào, 20 khung ra), khung đầu ở phút :00 hoặc :30. Mọi
khung phải có tỉ lệ pixel hợp lệ ≥ 0,5, và *không có điều kiện nào theo mưa*. Tập sự kiện cũ đòi ≥ 20/29 khung có
mưa, tức đã chọn ca theo tương lai: loại hầu hết ca mưa tan và gần hết ca khởi phát, làm FAR thấp giả và thưởng cho
mô hình "giữ mưa".

*Chia theo ngày UTC có ngày đệm.* Test là 01/04–30/06/2023. Val là ngày 1–3 mỗi tháng từ 07/2020 tới 03/2023 (99
ngày). Đệm 1 ngày trước và sau mỗi khối val, cộng ngày 31/03/2023. Train là phần còn lại. Một ca chỉ thuộc một tập khi
mọi khung của nó nằm trọn trong các ngày của tập đó. Lý do: các ca chồng nhau (cách nhau 30 phút, dài 280 phút), nên
chia ngẫu nhiên theo ca sẽ rò rỉ cùng một trận mưa sang cả train và test.

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, right, right, right),
    stroke: 0.4pt + gray,
    table.header[*Tập*][*Số ca*][*Ca độc lập*][*Ca có velocity CD2*],
    [train], [30.380], [—], [21.884],
    [val], [3.373], [353 (`val_indep`)], [2.343],
    [test], [4.230], [427 (`test_indep`)], [4.229],
  ),
  caption: [Số ca của các tập. Tập `*_indep` chọn tham lam sao cho hai ca cách nhau ≥ 290 phút (không dùng chung
    khung nào); dùng cho metric ensemble, RAPSD, STEPS và STLDM.],
)

Hạn chế: test chỉ phủ đầu mùa mưa (04–06/2023).

== So với các bộ dữ liệu công khai <sec-sosanh-dulieu>

Radar thời tiết đo theo khối (nhiều góc ngẩng), nhưng các bộ dữ liệu nowcasting đều lưu 2D. Chỗ khác nhau là cách gom
chiều cao về một lớp, và cách đó quyết định đại lượng mà mô hình học. @tab-sosanh-dulieu đặt luồng `NHB_CD1_hyb` cạnh ba
bộ dữ liệu mà các mô hình đối chứng được phát triển trên đó.

#figure(
  text(size: 9pt, { set par(justify: false); table(
    columns: (auto, 1fr, 1fr, 1fr, 1fr),
    align: (left, left, left, left, left),
    stroke: 0.4pt + gray,
    table.header[][*SEVIR* @veillette2020sevir][*HKO-7* @shi2017hko][*MRMS (bài NowcastNet)* @zhang2023nowcastnet][*Nhà Bè (luận văn)*],
    [Vùng], [Mỹ (CONUS), mosaic NEXRAD; mỗi ca 384 × 384 km], [512 × 512 km quanh Hồng Kông],
      [Mỹ (CONUS), mosaic nhiều radar; crop 512 × 512 ô ≈ 1.024 km#cvk], [một radar băng C; 512 × 512 km quanh radar],
    [Thời gian], [2017–2019], [2009–2015], [train 2016–2020, test 2021#cvk], [07/2020–06/2023],
    [Gom 3D → 2D], [VIL (tích phân nước lỏng theo cột)], [CAPPI ở độ cao 2 km],
      [rain rate từ hybrid scan (bin thấp nhất không bị che) @zhang2016mrms; bài không nêu tên sản phẩm],
      [hybrid scan: PPI 0,5°, sector bị che lấp bằng cmax],
    [Lưới, bước], [1 km (384²); 5 phút], [480² (≈ 1,07 km); 6 phút], [≈ 2 km (lưới 0,01° thu còn một nửa)#cvk; 10 phút],
      [1 km (512²); 10 phút],
    [Giá trị lưu], [VIL mã 0–255; ngưỡng theo 6 mức VIP], [dBZ mã 0–255, pixel = ⌊255·(dBZ + 10)/70 + 0,5⌋; Z-R
      với a = 58,53, b = 1,56], [mm/h, chặn 128 mm/h#cvk], [mm/h theo Marshall–Palmer, 15–55 dBZ (0,32–100 mm/h)],
    [Chọn mẫu], [ca ngẫu nhiên (ưu tiên nơi VIL cao) và ca theo NOAA Storm Events; 20.393 ca có VIL],
      [chỉ ngày mưa (theo rain gauge): 812 / 50 / 131 ngày], [crop train lấy mẫu ưu tiên mưa lớn#cvk],
      [mọi cửa sổ 29 khung đủ phủ, không lọc theo mưa],
    [No-data, nhiễu], [—], [mask outlier tĩnh (clutter, sun spike) theo khoảng cách Mahalanobis; bỏ pixel giá trị
      rất nhỏ], [ô thiếu mang giá trị âm, loại khi chấm#cvk], [mask `cover`, `filled`, `clutter` (mục Clutter và mask)],
    [Chia tập], [theo thời gian, mốc 01/06/2019], [train/val 2009–2014, test 2015], [theo năm], [theo ngày UTC có ngày
      đệm; test 04–06/2023],
    [Truy cập], [công khai (AWS), không hạn chế], [xin HKO: bản cam kết do giảng viên ký, gửi từ email cơ quan, xử lý
      vài tuần], [MRMS gốc công khai (NOAA)], [nội bộ, chưa công khai],
  ) }),
  caption: [Luồng Nhà Bè so với ba bộ dữ liệu công khai. "—": bài gốc không mô tả.],
) <tab-sosanh-dulieu>

Ba điểm rút ra từ bảng:

- *Đại lượng khác nhau.* VIL là lượng nước tích phân theo cột, không phải mưa mặt đất; CAPPI 2 km lấy ở một độ cao
  cố định. Nhà Bè dùng hybrid scan, cùng cách với rain rate MRMS mà NowcastNet học, vì mục tiêu là mưa gần mặt đất.
  Lựa chọn này ảnh hưởng tới kết quả chứ không chỉ để tiện lưu trữ: với cùng truth, input cmax cho bias 1,53 so với
  1,24 của hybrid ở ≥ 1 mm/h, +60 phút.
- *Phân bố mưa khác nhau.* SEVIR chọn ca bão, HKO-7 chỉ giữ ngày mưa; Nhà Bè giữ mọi ca, kể cả mùa khô gần như không
  mưa. Tỉ lệ ca ít mưa vì thế cao hơn, nên CSI không so trực tiếp được với số trong các bài trên các bộ này
  (@sec-tq-danhgia).
- *Lệch miền của mô hình pretrain.* Weights NowcastNet học trên mosaic nhiều radar ở Mỹ, lưới khoảng 2 km; Nhà Bè là
  một radar nhiệt đới ở 1 km. Điều này giải thích vì sao NowcastNet zero-shot chạy ở 2 km tốt hơn ở 1 km và vì sao
  luận văn fine-tune thay vì dùng nguyên weights. STLDM được phát triển trên HKO-7 nhưng ở đây được train lại trên
  Nhà Bè.

== Lấy mẫu crop khi train

Theo DGMR @ravuri2021dgmr, mỗi ứng viên là một cửa sổ train cùng một crop 256² có gốc trên lưới bước 32 px (81 gốc
mỗi cửa sổ, tổng 2.460.780 ứng viên); khi đọc, crop được dịch thêm ngẫu nhiên 0–32 px. Trọng số
q = q#sub[min] + (m/C)·Σ(1 − exp(−x/s)) lấy tổng trên cả 29 khung, với C = 29·256², s = 1, m = 0,1,
q#sub[min] = 2·10#super[−4]. Vì tổng gồm cả khung vào lẫn khung ra, ca mưa tan và ca khởi phát vẫn có trọng số đáng
kể. Kết quả: 30,4 % ứng viên là ô khô nhưng chỉ nhận 2,6 % xác suất. Trọng số chỉ dùng để bốc mẫu, không nhân vào
loss.

== Vận tốc Doppler CD2

Luồng `NHB_CD2_vel` có 93.581 khung, phủ khoảng 120 km. Vận tốc *chưa được khử gấp* (dealias): Nyquist 31,6 m/s cho
dữ liệu RAW 07/2020 và 15,8 m/s cho sản phẩm 08/2021–06/2023. Mỗi khung trong 3 khung vào cuối cho 4 đặc trưng: pha
(sin, cos)(π·v/V#sub[n]), liên tục qua chỗ gấp và cùng thang cho cả hai Nyquist; đạo hàm theo bán kính ∂V#sub[r]/∂r
(xấp xỉ hội tụ/phân kỳ) và theo phương vị (1/r)∂V#sub[r]/∂φ (xấp xỉ xoáy), tính trên hiệu đã quấn về [−V#sub[n],
V#sub[n]), làm trơn Gauss σ = 1,5 km. Cộng một kênh vùng phủ, tổng cộng 13 kênh.

== Giai đoạn vòng đời <sec-vongdoi>

Diện tích A là tỉ lệ pixel có echo ≥ 35 dBZ trong 240 × 240 km ở tâm; A#sub[in] là trung bình 3 khung vào cuối,
A#sub[out] là trung bình 12 khung ra đầu. Phân loại theo thứ tự: *khởi phát* nếu A#sub[in] < 0,05 % và A#sub[out] ≥
0,2 %; *phát triển* nếu (A#sub[out] + ε)/(A#sub[in] + ε) ≥ 1,5; *tan* nếu tỉ số ≤ 2/3; còn lại là *ổn định*
(ε = 0,05 %). Giai đoạn dùng khung tương lai, nên chỉ để phân tầng kết quả; không mô hình nào nhìn thấy nó.

#figure(
  table(
    columns: (auto, auto, auto, auto),
    align: (left, right, right, right),
    stroke: 0.4pt + gray,
    table.header[*Giai đoạn*][*val*][*val có velocity*][*val_indep*],
    [khởi phát], [58], [32], [5],
    [phát triển], [532], [379], [51],
    [tan], [484], [339], [53],
    [ổn định], [2.299], [1.593], [244],
  ),
  caption: [Số ca theo giai đoạn vòng đời trên tập val.],
)
