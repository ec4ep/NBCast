#import "../lib.typ": *

= Phương pháp

== Phát biểu bài toán

Từ 9 khung mưa quá khứ x (80 phút, 10 phút/khung, lưới 512 × 512 km, 1 km/pixel), dự báo 20 khung tiếp theo ŷ
(+10 … +200 phút). Cường độ mưa tính bằng mm/h; pixel không có dữ liệu đặt 0 ở đầu vào. Các mô hình học được làm
việc trong không gian T(R) = log(1 + R).

== Các phương pháp đối chứng

- *Persistence*: lặp lại khung cuối.
- *pysteps 1.18* @pulkkinen2019pysteps: LK, S-PROG và STEPS (8 thành viên). Cấu hình theo ví dụ chính thức; chọn
  trên val trong một lưới nhỏ cố định (LK `buffer_mask` ∈ {0, 10}; S-PROG và STEPS số tầng cascade ∈ {6, 8} × bậc
  AR ∈ {1, 2}). STEPS chỉ chấm trên `*_indep` vì chi phí CPU.
- *NowcastNet zero-shot* @zhang2023nowcastnet: weights công bố (train trên MRMS), chạy trực tiếp ở 1 km và ở 2 km
  (thu nhỏ lưới về độ phân giải lúc train rồi phóng lại).
- *NowcastNet fine-tune*, code tự viết theo phần Methods của bài báo, trong vòng train chung: bước 1 chỉ mạng
  evolution với evolution loss; bước 2 fine-tune đầy đủ bằng GAN (mạng generative cộng discriminator thời gian train
  từ đầu, mạng evolution học với lr bằng 1/10). Chuẩn hóa của mạng evolution giữ ở chế độ eval.
- *SimVP-v2* @tan2022simvpv2: là hàng B0 bên dưới.
- *STLDM* @stldm: repo chính thức, ghim commit. Crop 256² không vừa 12 GB kể cả batch 1, nên train ở crop 128²; khi
  dự báo trên lưới 512², denoiser chạy riêng trên từng ô 128² (đúng kích thước lúc train) với một backbone chạy trên
  toàn lưới. Latent của VAE có độ lệch chuẩn khoảng 0,17, nên với lịch nhiễu gốc chỉ 3/50 bước có SNR > 1; denoiser
  được train lại trên latent chia cho 0,17, các phần khác đóng băng. Chấm trên `*_indep` với M = 8, 20 bước DDIM.

== Họ mô hình B và mô hình đề xuất

Tên trong ngoặc là tên dùng trong bản luận văn cuối (bảng đối chiếu ở @tab-names).

=== Kiến trúc

- *Prior vật lý E*: mạng evolution của NowcastNet, khởi tạo từ weights MRMS. Từ 9 khung vào, E sinh 20 trường cường
  độ và 20 trường chuyển động 2 chiều; khung cuối được dịch chuyển từng bước theo các trường đó để có x#sub[evo]. Khi
  train dùng nội suy bilinear (khả vi), khi dự báo dùng nearest, đúng như NowcastNet.
- *Mạng phần dư*: SimVP-v2 (khối gSTA, lấy từ OpenSTL) nhận [T(x), T(x#sub[evo])] như 29 khung một kênh và dự báo
  phần dư Δ trong không gian T:
  $ hat(y) = max(T^(-1)(T(x_"evo") + Delta), 0). $
  Điều chỉnh so với SimVP-v2 gốc: xuất 20 khung một lần; skip của decoder lấy từ khung vào cuối; một conv 1 × 1 chiếu
  29 khung đã mã hóa về 9 trước translator, để translator giữ đúng kích thước của B0 (nếu không, translator tăng từ
  16,7 M lên 79,5 M tham số và hàng B3 vừa thêm prior vừa thêm dung lượng). B3 có 27,1 M tham số.
- *Nhánh vượt ngưỡng H* (B4): một conv 1 × 1 trên đặc trưng decoder cuối, cho xác suất vượt 5/10/20 mm/h. Trường mưa
  ŷ mới là thứ được chấm; xác suất là sản phẩm phụ, chấm bằng Brier và reliability.

=== Hàm mất mát

Mọi thành phần chỉ tính trên `loss_mask`:

- *L1 có trọng số*: Σ w(y)·|ŷ − y| với w(y) = min(24, 1 + y), y tính bằng mm/h. Trọng số lấy từ truth, không từ dự
  báo, nên mô hình không thể tự giảm trọng số cho mình.
- *PCPSD* (B2) @sdir: khoảng cách log-phổ bán kính, hệ số 0,001. Hệ số 0,01 của bài gốc được đo lại trên dữ liệu
  thật: gradient của nó gấp khoảng 5 lần gradient của L1, tức sẽ lấn át.
- *FACL* (B2-FACL) @yan2024facl: theo code của tác giả, hệ số 0,005, chọn sao cho tỉ lệ gradient so với L1 (≈ 0,30)
  bằng tỉ lệ của PCPSD ở B2.
- *λ#sub[evo]·J#sub[evo]* (λ#sub[evo] = 0,1): giữ E là một prior chuyển động hợp lý.
- *λ#sub[cls]·(BCE + Dice)* cho nhánh vượt ngưỡng (λ#sub[cls] = 0,1).

=== Bảng ablation

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, left),
    stroke: 0.4pt + gray,
    table.header[*Hàng*][*Thêm*][*So với*],
    [B0], [SimVP-v2, MSE trong không gian T], [—],
    [B1], [L1 có trọng số thay MSE], [B0],
    [B2], [B1 + PCPSD], [B1],
    [B2-FACL], [B1 + FACL], [B1],
    [B3], [hàng tốt hơn trong {B1, B2} theo P trên val (là B1) + prior E], [B1],
    [B4 = B], [+ nhánh vượt ngưỡng], [B3],
  ),
  caption: [Bảng ablation của B: mỗi hàng thêm đúng một thứ và được so cặp với hàng nó thêm vào. Tên trong luận văn:
    B0 SimVP-MSE, B1 SimVP-WL1, B2 SimVP-PCPSD, B2-FACL SimVP-FACL, B3 EvoSimVP-noHead, B4 EvoSimVP.],
)

=== Mô hình đề xuất cuối: SimVP-FACL-Ctx-Ens

Sau khi có báo cáo ba tầng (@sec-danhgia-popt), hai cấu hình ghép các thành phần có ích được train trên hai backbone
(D-65): FACL + ngữ cảnh bản 2 + nhánh vượt ngưỡng, có prior E (EvoSimVP-Ctx-FACL) và không có prior (SimVP-FACL-Ctx, tức
B1 + FACL + ngữ cảnh + H). Hai bản không phân biệt được trên val, nên bản không prior được chọn: nó đơn giản hơn, ít tham
số hơn (17,8 M) và train nhanh gấp đôi. Mô hình đề xuất gồm:

- *Ba thành viên* SimVP-FACL-Ctx cùng cấu hình, khác seed (một seed train trên laptop RTX 3060 6 GB với gradient
  checkpointing, cùng số bước); mỗi thành viên dùng checkpoint cuối.
- *Gộp bằng PMM* @ebert2001pmm: vị trí mưa theo trung bình ba thành viên, phân phối cường độ lấy từ chính các thành viên.
  Xác suất vượt ngưỡng của ensemble là trung bình xác suất của ba nhánh H.
- *Ngưỡng quyết định theo lead*: cảnh báo mưa ≥ 10 mm/h khi dự báo vượt ngưỡng P#sub[opt] của lead đó, chọn trên val
  rồi giữ nguyên trên test.

Mô hình được đóng băng ngày 12/11/2026 với ba checkpoint ghim bằng sha256 (D-70).

== Hướng ngữ cảnh

Chẩn đoán trên `val_indep` cho thấy bias của B4 ở ngưỡng ≥ 5 mm/h thay đổi mạnh theo giờ trong ngày (0,41 buổi sáng,
2,04 buổi trưa–chiều với các ca ổn định), và giai đoạn vòng đời bám theo giờ (ca t#sub[0] lúc 10–15 h phần lớn là
phát triển, 16–20 h phần lớn là tan). Hai bản thử, mỗi bản có giả thuyết chốt trước khi train:

- *B4-time* (bản 1): 4 đặc trưng thời gian của t#sub[0] (sin/cos giờ địa phương, sin/cos ngày trong năm) làm 4 khung
  hằng số vào SimVP. Sau đó phát hiện một lỗi thiết kế: encoder xử lý từng khung với GroupNorm nên độ lớn của khung
  hằng số bị chuẩn hóa mất.
- *B4-ctx* (bản 2): (a) đưa 4 đặc trưng thời gian qua một MLP 4 → 64 → 2·20·hid#sub[S] thành FiLM @perez2018film
  theo kênh trên đầu ra translator (lớp cuối khởi tạo 0, nên lúc đầu đúng bằng B4); (b) 3 bản đồ khí hậu theo giờ
  (tần suất R ≥ 5 mm/h tại từng pixel theo giờ địa phương, chỉ từ khung của ngày train, làm trơn Gauss 4 km và ± 1
  giờ) ở t#sub[0] + 1/2/3 giờ, làm 3 khung đầu vào.

Cả hai cùng config, seed, số bước và trần giờ với B4. Tiêu chí "thắng" chốt trước: P và P#sub[QM] đều hơn B4 với CI
không chứa 0 (H1); Brier của xác suất vượt 10 mm/h giảm có ý nghĩa (H2, bản 2); CSI pooled và P trên nhóm khởi phát +
phát triển (H3).

== Mô hình A: head sinh flow matching

A = B cộng một head sinh nhỏ (U-Net trên pixel, khoảng 13 M tham số) học phần dư r = T(y) − T(ŷ#sub[B]) bằng
conditional flow matching @lipman2023flow với đường thẳng z#sub[t] = (1 − t)ε + t·r, đích vận tốc r − ε, điều kiện
c = [T(x), T(ŷ#sub[B]), T(x#sub[evo])]. Lấy mẫu Euler K = 8 bước, M = 8 thành viên. Head được train với B đóng băng.
Các biến thể đã thử: loss flow matching không trọng số; có trọng số w = min(24, 1 + y); trọng số với trần 8; nhiệt
độ lấy mẫu τ.

== Hướng C: vận tốc Doppler

C-base là B4 train tiếp trên các ca có velocity; C giống hệt nhưng thêm 13 kênh velocity CD2 đặt ở *đầu* input
SimVP (vì skip của decoder lấy từ khung cuối), trọng số mới khởi tạo 0 nên lúc đầu C cho đúng output của B4. Hai bên
cùng lr (1/10 của B4), cùng số bước, cùng seed, cùng tập ca; chỉ khác 13 kênh. So sánh chính, chốt trước: P trên nhóm
gộp khởi phát + phát triển (@sec-vongdoi), vì nhóm khởi phát riêng quá nhỏ (32 ca có velocity trên val).

== Trục D: pretrain hay train từ đầu

B4 với E khởi tạo từ weights MRMS (pretrain), so với E khởi tạo ngẫu nhiên (train từ đầu), ở 10/25/50/100 % số ngày
train (chọn ngẫu nhiên, lồng nhau, seed 0). Ở mỗi mức, hai bên cùng số bước. Điểm "100 % + pretrain" chính là B4;
điểm "100 % từ đầu" train cùng 32.000 bước như B4.

== Các hướng mở rộng khác

Mỗi hướng có giả thuyết ghi trước khi train và được so với đúng mô hình nó thêm vào: *EvoSimVP-DopFiLM* đưa vận tốc
Doppler qua một nhánh FiLM theo từng pixel thay vì qua encoder ảnh mưa; *EvoSimVP-CMAX* thêm khung CMAX (thông tin chiều
đứng); *SimVP-FACL-Ctx-Sat* (D-66) thêm 10 kênh ảnh Himawari (ba kênh hồng ngoại C09, C13, C15 ở các thời điểm t#sub[0] − 80/50/20 phút, cộng
một kênh báo ảnh có đủ hay không) qua FiLM theo pixel, kèm đối chứng *SatShuffle* nhận ảnh của một ngày khác; *EvoSimVP+GAN* trộn dự báo của EvoSimVP với
NowcastNet-FT-GAN; và hiệu chỉnh xác suất của nhánh H bằng khí hậu theo giờ.

== Huấn luyện chung

- Một vòng train dùng chung cho mọi mô hình học được. AdamW, lr 10#super[−3] cho SimVP, weight decay 0,05 (mạng
  evolution đã pretrain học ở 1/10 lr, không weight decay); bf16; clip gradient 1,0; crop 256², batch 2.
- Lịch lr: warmup 500 bước rồi cosine về 0 theo tiến độ lớn hơn trong hai tiến độ (số bước, hoặc thời gian đã dùng
  trên trần giờ), để run bị trần giờ cắt trước vẫn được anneal.
- Ngân sách: trần 12 GPU-giờ mỗi run chính, 6 giờ mỗi run trục D ở mức 25 %, như nhau cho mọi mô hình. B4 dừng ở
  32.000 bước sau 9,7 giờ.
- Chọn checkpoint: giữa checkpoint tốt nhất theo `val_indep` và checkpoint cuối, chọn theo P trên toàn val. Với các
  mô hình train sau D-64 (kể cả mô hình đề xuất), dùng checkpoint cuối, vì chọn theo P thô trong lúc train chủ yếu bám
  theo bias.
- Phần cứng: RTX 3060 12 GB, chạy liên tục qua một hàng đợi; một số run trục D chạy trên RTX 3060 Laptop 6 GB với
  cùng config và cùng số bước.
