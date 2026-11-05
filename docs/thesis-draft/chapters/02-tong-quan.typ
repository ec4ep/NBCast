#import "../lib.typ": *

= Tổng quan

Số liệu có dấu #cvk lấy từ bài gốc nhưng chưa được đối chiếu lại; sẽ kiểm trước khi nộp. Số đo trên các bộ dữ
liệu và giao thức khác nhau không so trực tiếp được với nhau (@sec-tq-danhgia).

== Bài toán dự báo mưa ngắn hạn bằng radar

Bài toán: từ chuỗi ảnh radar gần nhất, dự báo trường mưa trong vài giờ tới. Ba khó khăn chung của mọi phương pháp:

- mưa to (≥ 10 mm/h) hiếm và chiếm diện tích nhỏ, nên chi phối rất ít trong các hàm mất mát trung bình;
- mô hình học bằng sai số trung bình (MSE, MAE) có xu hướng dự báo trung bình có điều kiện, tức trường mưa bị làm
  mờ và mất cường độ đỉnh;
- mưa hình thành mới, hoặc đi vào từ ngoài miền quan sát, không suy ra được từ ảnh quá khứ.

== Ngoại suy Lagrangian và pysteps

Nhóm phương pháp cổ điển ước lượng trường chuyển động từ vài khung cuối rồi ngoại suy theo chuyển động đó bằng sơ
đồ semi-Lagrangian. Thư viện chuẩn là pysteps @pulkkinen2019pysteps.

- *Lucas–Kanade (LK)* @lucas1981: luồng quang học thưa, rồi ngoại suy. Sắc nét nhưng giả định cường độ không đổi.
- *S-PROG* @seed2003sprog: phân rã trường mưa thành các thang không gian và cho mỗi thang tắt dần theo một mô hình
  tự hồi quy, nhờ vậy các thang nhỏ, khó đoán, mất đi nhanh hơn. Đổi lại, trường mưa mờ hơn.
- *STEPS* @bowler2006steps: S-PROG cộng nhiễu ngẫu nhiên theo từng thang để sinh ensemble.

Các baseline này rất khó thắng ở ngưỡng mưa to. Trong MAG-Net @magnet, SimVP-v2, Earthformer và FlowCast được train
lại cùng giao thức và đều thua hoặc ngang LK ở 40 dBZ (CSI 0,189 / 0,160 / 0,158 so với 0,193)#cvk. Với RainNet
@ayzel2020rainnet, luồng quang học thắng CNN ở ngưỡng 10–15 mm/h#cvk.

== Học sâu tất định

ConvLSTM, TrajGRU và bộ dữ liệu HKO-7 @shi2015convlstm @shi2017hko mở đầu hướng học sâu cho bài toán này; RainNet
dùng U-Net @ayzel2020rainnet. SimVP và SimVP-v2 @gao2022simvp @tan2022simvpv2 dịch chuyển hoàn toàn bằng tích chập
với khối gSTA; đơn giản nhưng thường dẫn đầu về CSI theo pixel trong benchmark OpenSTL @tan2023openstl. Earthformer
@gao2022earthformer dùng cuboid attention nhưng tốn bộ nhớ: phải dùng gradient checkpointing, và trên GPU 16 GB chỉ
chạy được batch 2–4 ở 384².

*Hiện tượng làm mờ.* DGMR @ravuri2021dgmr chỉ ra rằng U-Net đạt CSI cao chính nhờ làm mờ, và đề xuất đo thêm độ nét
bằng phổ công suất trung bình theo bán kính (RAPSD). Trên HKO-7, MSE gần như không tương quan với CSI mưa to#cvk.
Luận văn dùng SimVP-v2 train bằng MSE làm hàng B0 của bảng ablation, đồng thời là đối thủ tất định hiện đại.

== Kết hợp vật lý: NowcastNet

NowcastNet @zhang2023nowcastnet gồm hai phần. *Mạng evolution* dự đoán trường chuyển động và một thành phần
tăng/giảm cường độ, rồi advect trường mưa bằng toán tử semi-Lagrangian khả vi. *Mạng generative* train theo kiểu GAN
có điều kiện, thêm chi tiết đối lưu lên trường đã advect. Bài báo pretrain trên dữ liệu Mỹ (MRMS) rồi fine-tune
sang Trung Quốc, với learning rate của mạng evolution bằng 1/10 mạng generative.

Chạy zero-shot ở vùng khác không phải so sánh công bằng: weights học ở pixel khoảng 2 km, còn lưới Nhà Bè là 1 km,
và khí hậu khác. Một nghiên cứu chuyển giao LightningCast sang vùng nhiệt đới Brazil @lightningcast cho thấy fine-tune
chỉ với 10 % dữ liệu đã hơn zero-shot 12,8 % CSI và hơn train từ đầu#cvk. Vì vậy luận văn có cả NowcastNet zero-shot
lẫn NowcastNet fine-tune. PG-FMM @pgfmm giữ ý tưởng prior Lagrangian, sinh chi tiết bằng flow-map matching, và cho
thấy một prior kém còn tệ hơn không dùng prior#cvk.

== Mô hình sinh: GAN, diffusion và flow matching

- *DGMR* @ravuri2021dgmr: GAN có điều kiện; đặt ra cách lấy mẫu crop ưu tiên mưa (importance sampling) mà luận văn
  dùng lại.
- *Diffusion trong không gian latent*: PreDiff @gao2023prediff và CasCast @gong2024cascast tốn kém (riêng stage
  diffusion của CasCast khoảng 72 A100-giờ); autoencoder làm mất thông tin ở cường độ cao.
- *DiffCast* @yu2024diffcast: backbone tất định cộng residual diffusion trên pixel; train chung tốt hơn đóng băng
  backbone, và bỏ loss MSE thì CSI tụt xuống dưới SimVP. Trên dữ liệu một radar, CSI theo pixel chỉ tăng 0,5–4,9 %.
- *STLDM* @stldm: VAE, translator SimVP-v2 và latent denoiser train end to end, phát triển trên HKO-7 (Hồng Kông,
  một radar, cận nhiệt đới). Code mở, nên được chọn làm đối thủ sinh của luận văn.
- *Flow matching* @lipman2023flow: FlowCast @flowcast báo CFM một bước tốt hơn DDIM 100 bước#cvk, nhưng train trên
  4 × H100 trong 7 ngày. FREUD @freud chỉ ra rằng classifier-free guidance phóng đại cường độ, nên CSI cao kèm
  bias > 1 có thể là ảo#cvk.

Nhận xét chung: phần sinh chủ yếu cải thiện CSI pooled, độ nét và CRPS; CSI theo pixel tăng ít, và trên dữ liệu một
radar còn ít hơn.

== Thiết kế hàm mất mát và đầu ra

- *Trọng số theo cường độ* w = min(24, 1 + R) (mm/h), dùng trong DGMR và NowcastNet. Loss có trọng số tăng CSI một
  phần nhờ dự báo dư, nên phải báo kèm bias và FAR.
- *Loss trong miền phổ*: PCPSD trong SDIR @sdir và FACL @yan2024facl. FACL làm CSI pooled 16 × 16 trên HKO-7 tăng
  gần gấp đôi, nhưng CSI theo pixel giảm ở 4/9 cặp backbone–dữ liệu#cvk.
- *Đầu ra hai nhánh*: MAG-Net @magnet thêm nhánh phân lớp xác suất vượt ngưỡng cạnh nhánh hồi quy#cvk.

== Thực hành đánh giá <sec-tq-danhgia>

Cùng tên SEVIR nhưng có ít nhất ba giao thức (384² với 13 → 12 khung; 128² với 5 → 20 khung; 128² với 7 → 6 khung),
và một số bài chép hàng baseline từ giao thức khác. Vì vậy mọi đối thủ trong luận văn đều được chạy lại trên cùng
giao thức Nhà Bè, và không số nào chép từ bài báo được đặt chung bảng với số tự chạy.

Bộ chỉ số thường dùng: CSI, POD, FAR, bias theo ngưỡng; CSI pooled (max-pool 4 và 16 km) để không phạt dự báo lệch vài
km; FSS @roberts2008fss; RAPSD để đo độ nét; với ensemble là CRPS @ferro2014fair, rank histogram @hamill2001rank và tỉ
lệ spread/skill. Về ý nghĩa thống kê, MAG-Net và DGMR dùng paired bootstrap; luận văn dùng block bootstrap theo ngày
@politis1992circular vì các ngày trong một đợt mưa tương quan với nhau. Ở lead dài, dự báo dư làm CSI tăng giả
@baldwin2006bias, nên luận văn báo thêm CSI sau khớp phân vị.

== Dữ liệu nhiều nguồn và khởi phát đối lưu

Khởi phát đối lưu (convective initiation) là điểm mù chung của mọi mô hình chỉ dùng reflectivity. Một nghiên cứu ở
Mumbai @mumbai dùng đặc trưng phân kỳ và xoáy từ vận tốc xuyên tâm nhưng không ablate so với chỉ dùng
reflectivity#cvk. MAG-Net ghép vệ tinh Himawari và thu thêm khoảng 0,02 CSI ở 40 dBZ#cvk, nhưng chưa có bằng chứng lợi
ích này chuyển được sang vùng khác.

== Khoảng trống và vị trí của luận văn

- *Dữ liệu*: chưa có đánh giá công bằng các phương pháp dự báo mưa ngắn hạn hiện đại trên một radar đơn ở Việt Nam.
- *Phương pháp đánh giá*: ít bài tách "thắng nhờ dự báo dư" khỏi thắng thật; luận văn báo bias/FAR và CSI sau khớp
  phân vị cạnh CSI.
- *Đầu vào*: đóng góp riêng của vận tốc Doppler cho từng giai đoạn vòng đời đối lưu chưa được ablate trên radar
  nhiệt đới.
- *Chuyển giao*: lợi ích của pretrain trên dữ liệu nước ngoài theo lượng dữ liệu địa phương chưa được đo cho radar
  Việt Nam.
