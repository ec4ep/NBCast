#import "../lib.typ": *

#let sig(d) = if excludes0(d) [CI 95 % không chứa 0] else [CI 95 % chứa 0]
#let fig(path, cap) = figure(image(path, width: 100%), caption: cap)

= Kết quả

#prelim[Toàn bộ chương này là kết quả trên tập validation: `val` (3.373 ca) và `val_indep` (353 ca độc lập). Checkpoint
  của các mô hình học được chọn trên val, nên số trên val hơi lạc quan như nhau cho mọi mô hình học được; `val_indep`
  là tập con của val nên cũng không độc lập hoàn toàn với bước chọn checkpoint. Kết quả chính thức của luận văn là lần
  chấm test duy nhất (dự kiến 08–09/11/2026). Trong các bảng hiệu, số in đậm là hiệu có CI 95 % không chứa 0. Khoảng
  tin cậy: block bootstrap vòng theo ngày, khối 5 ngày, #int-vi(R.bootstrap.reps) lần lặp.]

== Các phương pháp đối chứng

#main-table("val", ("persistence", "lk_b0", "sprog_c6_ar2", "nowcastnet_zs", "nowcastnet_zs_2km",
  "nowcastnet_ft_evo", "nowcastnet_ft_gan"),
  caption: [Các đối chứng trên val. P: CSI ≥ 10 mm/h trung bình +70…+180 phút; P#sub[QM]: P sau khớp phân vị (in-sample
    trên val); bias, FAR, POD ở ≥ 10 mm/h, trung bình cùng các lead.]) <tab-baselines>

Ở tầm 1–3 giờ, các phương pháp ngoại suy chỉ hơn persistence một chút: P của LK là #Pe("val", "lk_b0") so với
#Pe("val", "persistence"). S-PROG làm mượt các thang nhỏ nên CSI pooled giảm mạnh. NowcastNet zero-shot có P cao hơn các
phương pháp ngoại suy dù chưa từng thấy dữ liệu Nhà Bè; chạy ở 2 km (đúng độ phân giải lúc train) tốt hơn ở 1 km.
Fine-tune bước 1 (chỉ mạng evolution) giữ P gần như zero-shot nhưng đưa bias về gần 1. Fine-tune bước 2 (GAN) cho P cao
nhất trong các đối chứng (#Pe("val", "nowcastnet_ft_gan")), nhưng bias ≥ 10 mm/h là
#val("val", "nowcastnet_ft_gan", "bias10", nd: 2): mô hình vẽ diện tích mưa to gấp đôi thực tế, và sau khớp phân vị P
giảm còn #PQMe("val", "nowcastnet_ft_gan").

#csi-table("val", ("persistence", "lk_b0", "nowcastnet_zs_2km", "nowcastnet_ft_gan"), k: 2,
  caption: [CSI ≥ 10 mm/h theo lead (phút) của các đối chứng trên val.])

Trên `val_indep`, STEPS (ensemble 8 thành viên) có P #Pe("val_indep", "steps_c6_ar1_m8") và STLDM
#Pe("val_indep", "stldm_s017"), đều dưới persistence (#Pe("val_indep", "persistence")). STLDM được train ở crop 128² và
giới hạn bởi một GPU 12 GB; kết quả này không có nghĩa là STLDM kém trên dữ liệu và phần cứng của bài gốc.

== Ablation của mô hình B

#main-table("val", ("b0", "b0_seed1", "b0_seed2", "b1", "b2", "b2_facl", "b3", "b4"),
  caption: [Bảng ablation của B trên val.]) <tab-ablation>

#diff-table("val", (("b1", "b0"), ("b2", "b1"), ("b2_facl", "b1"), ("b3", "b1"), ("b4", "b3")),
  caption: [Hiệu ghép cặp giữa mỗi hàng ablation và hàng nó thêm vào (val).]) <tab-ablation-diff>

- *B0 → B1 (đổi hàm mất mát)* tạo bước nhảy lớn nhất về P thô. B0 (SimVP-v2, MSE trong không gian log) gần như không
  bao giờ dự báo tới 10 mm/h từ +60 phút, nên P ≈ 0 ở cả ba seed. Đây là hành vi thật của MSE, không phải lỗi: trên crop
  huấn luyện, MSE của B0 thấp hơn cả dự báo 0 lẫn persistence ở mọi lead. L1 có trọng số đưa P lên #Pe("val", "b1")
  (#sig(dP("val", "b1", "b0"))). Tuy vậy, *sau khớp phân vị B0 gần bằng B1 và B4*: P#sub[QM] của B0 là
  #PQMe("val", "b0"), hiệu B1 − B0 về P#sub[QM] là #dci(dPQM("val", "b1", "b0")). Tức là B0 đặt mưa ở gần đúng chỗ nhưng
  với cường độ quá thấp; L1 có trọng số chủ yếu sửa phân phối cường độ, việc mà một phép khớp phân vị cũng làm được.
- *Loss phổ*: PCPSD (B2) không cải thiện. FACL (B2-FACL) không tăng P thô nhưng tăng P#sub[QM] trên val
  (#dci(dPQM("val", "b2_facl", "b1"))); trên `val_indep` hiệu này
  #if excludes0(dPQM("val_indep", "b2_facl", "b1")) [vẫn có ý nghĩa] else [không còn có ý nghĩa], nên chưa đủ để kết luận.
- *Prior evolution* (B3 so với B1): #sig(dP("val", "b3", "b1")) về P, nhưng CSI pooled 16 km tăng gấp đôi
  (#pooled("val", "b1") → #pooled("val", "b3")) và bias về gần 1 hơn: prior chủ yếu giúp đặt mưa đúng vùng.
- *Nhánh vượt ngưỡng* (B4 so với B3) gần như không đổi P (#sig(dP("val", "b4", "b3"))), đúng với vai trò của nó: nhánh
  này cho thêm sản phẩm xác suất (@sec-kq-ngucanh) chứ không nhằm tăng CSI.

#pending[04–05/11/2026][Hai seed còn lại của B4 (`b4_seed1`, `b4_seed2`). Cần chúng để biết độ dao động của P giữa
  các seed, và từ đó xem các hiệu nhỏ trong @tab-ablation-diff có lớn hơn nhiễu do seed hay không.]

== So sánh B4 với các đối chứng

#diff-table("val", (("persistence", "b4"), ("lk_b0", "b4"), ("sprog_c6_ar2", "b4"), ("nowcastnet_zs", "b4"),
  ("nowcastnet_zs_2km", "b4"), ("nowcastnet_ft_evo", "b4"), ("nowcastnet_ft_gan", "b4"), ("b4_ctx", "b4")),
  caption: [Hiệu của từng đối chứng so với B4 trên val (âm: B4 tốt hơn).]) <tab-vs-b4>

B4 hơn có ý nghĩa mọi đối chứng ngoại suy và NowcastNet zero-shot, ở cả P lẫn P#sub[QM] (@tab-vs-b4). Với NowcastNet
fine-tune GAN, hiệu P là #dci(vsref("val", "nowcastnet_ft_gan").P.at("5")) và hiệu P#sub[QM] là
#dci(vsref("val", "nowcastnet_ft_gan").P_QM): về P thô hai mô hình #if excludes0(vsref("val", "nowcastnet_ft_gan").P.at("5")) [khác nhau có ý nghĩa] else [không phân biệt được], còn sau khi đưa về cùng phân phối cường độ thì B4 hơn rõ. Nói cách
khác, phần lớn lợi thế CSI của GAN đến từ việc dự báo dư diện tích mưa to. Ngược lại, B4 dự báo thiếu (bias
#val("val", "b4", "bias10", nd: 2)): nó đặt mưa to đúng chỗ thường xuyên hơn nhưng vẽ diện tích nhỏ hơn thực tế.

#csi-table("val", ("persistence", "lk_b0", "nowcastnet_ft_gan", "b1", "b4", "b4_ctx"), k: 2,
  caption: [CSI ≥ 10 mm/h theo lead (phút) trên val.]) <tab-csi-lead>

Trong 60 phút đầu, B1, B4 và B4-ctx gần như bằng nhau (@tab-csi-lead); các thành phần thêm vào sau B1 chỉ tạo khác biệt
sau +60 phút. Về độ sắc ở thang nhỏ (FSS 1–9 km), B4-ctx nhỉnh hơn NowcastNet fine-tune GAN; ở CSI pooled 16 km thì GAN
vẫn hơn, tức ở thang vùng GAN bắt được vị trí mưa tốt hơn.

#fig("../../results/thesis/thesis_prelim/csi10_val.png", [CSI ≥ 10 mm/h theo lead trên val (sinh tự động từ báo cáo).])

#main-table("val_indep", ("persistence", "lk_b0", "nowcastnet_zs_2km", "nowcastnet_ft_gan", "b1", "b3", "b4",
  "b4_ctx"),
  caption: [Các mô hình chính trên `val_indep` (353 ca độc lập; P#sub[QM] dùng ánh xạ fit trên val, nên
    vẫn in-sample vì `val_indep` là tập con của val).]) <tab-indep>

#pending[tối 03/11/2026][B4 trên `val_indep` (job `eval_b4_val_indep`). Bảng hiệu so với B4 trên `val_indep` sẽ được
  thêm khi có kết quả.]

== Hướng ngữ cảnh <sec-kq-ngucanh>

#diff-table("val", (("b4_time", "b4"), ("b4_ctx", "b4"), ("b4_ctx", "b4_time")),
  caption: [Các hàng ngữ cảnh so với B4 và với nhau (val).]) <tab-ctx>

*Bản 1 (B4-time)* không đạt tiêu chí chốt trước: hiệu P so với B4 là #dci(dP("val", "b4_time", "b4")). Trong phân tích
thăm dò (không có trong giả thuyết của bản 1), Brier của xác suất vượt 5/10/20 mm/h giảm 8,3 / 6,1 / 5,6 % so với B4, với
CI không chứa 0.

*Bản 2 (B4-ctx)* tăng P rõ (#dci(dP("val", "b4_ctx", "b4"))) nhưng P#sub[QM] thì không (#dci(dPQM("val", "b4_ctx", "b4"))),
nên theo tiêu chí chốt trước B4-ctx *không thắng* B4 (H1 không đạt). Brier ≥ 10 mm/h không giảm có ý nghĩa (H2 không đạt:
−0,9 %, CI [−3,5; +1,8] %), và Brier ≥ 20 mm/h còn tăng khoảng 11 %. H3 đạt: P trên nhóm khởi phát + phát triển tăng
#dci(split("val").pairs.at("b4_ctx - b4").by_group.at("initiation+growth")) (@tab-groups), và CSI pooled 16 km tăng
+0,023 [+0,013; +0,030] (tính riêng, 2.000 lần lặp).

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    stroke: 0.4pt + gray,
    table.header[*Model*][*bias ≥ 10*][*Brier ≥ 5*][*Brier ≥ 10*][*Brier ≥ 20*],
    ..("b4", "b4_time", "b4_ctx").map(m => (mname(m), val("val", m, "bias10", nd: 2), brier("val", m, t: "5"),
      brier("val", m, t: "10"), brier("val", m, t: "20"))).flatten().map(x => text(size: 8.5pt, x)),
  ),
  caption: [Bias và Brier của xác suất vượt ngưỡng (+70…+180 phút) của B4 và hai hàng ngữ cảnh trên val. Các CI tương
    đối của Brier trong đoạn văn được tính riêng bằng cùng phương pháp bootstrap (2.000 lần lặp) và sẽ được đưa vào báo
    cáo tự động.],
) <tab-brier>

#group-table("val", ("b4", "b4_time", "b4_ctx"),
  caption: [P theo giai đoạn vòng đời trên val (số ca trong ngoặc).]) <tab-groups>

Cách đọc: mức tăng P của B4-ctx chủ yếu đến từ việc giảm dự báo thiếu (bias #val("val", "b4", "bias10", nd: 2) →
#val("val", "b4_ctx", "bias10", nd: 2), FAR gần như không đổi). Khớp phân vị cũng làm được việc đó, nên sau khớp phân vị
hai mô hình gần bằng nhau. Thông tin giờ trong ngày và khí hậu theo giờ cho mô hình biết "giờ này thường mưa nhiều cỡ
nào", không cho biết ô đối lưu cụ thể sẽ xuất hiện ở đâu. Thảo luận thêm ở @sec-tl-ngucanh.

== Mô hình sinh: head flow matching (A) và STLDM

#main-table("val_indep", ("b4_time", "a_head", "a_head_w", "a_head_w8", "stldm_s017"),
  caption: [Các mô hình sinh trên `val_indep` (ensemble M = 8, chấm qua PMM). Head A gắn trên B4; B4-time ở đây chỉ để
    tham chiếu cho tới khi có B4 trên `val_indep`.]) <tab-gen>

Với loss flow matching không trọng số (cùng loại loss làm B0 thất bại), head học một phép sửa gần như tất định và xóa
mưa to: P #Pe("val_indep", "a_head"), bias #val("val_indep", "a_head", "bias10", nd: 2). Thêm trọng số theo cường độ thì
ngược lại: P thô tăng lên #Pe("val_indep", "a_head_w") (trần 24) và #Pe("val_indep", "a_head_w8") (trần 8), cao hơn
cả B4-ctx, nhưng bias là #val("val_indep", "a_head_w", "bias10", nd: 2) và #val("val_indep", "a_head_w8", "bias10", nd: 2),
và sau khớp phân vị P#sub[QM] chỉ còn #PQMe("val_indep", "a_head_w") và #PQMe("val_indep", "a_head_w8"), thấp hơn
B4-ctx (#PQMe("val_indep", "b4_ctx")). Đây đúng là trường hợp chốt chặn bias được thiết kế để bắt: CSI cao nhờ vẽ dư
diện tích mưa to. Thay đổi nhiệt độ lấy mẫu không giúp. Theo quyết định ngày 03/11, chuỗi A được đóng lại và báo như một
kết quả âm. STLDM, kể cả sau khi train lại denoiser trên latent đã chuẩn hóa, có P dưới persistence trên `val_indep`.

#pending[tối 03/11/2026][Hiệu ghép cặp của các head A so với B4 trên `val_indep` (cần B4 trên `val_indep`). Theo tiêu
  chí chốt trước, head A chỉ được tính là thắng nếu cả P lẫn P#sub[QM] đều hơn B4.]

== Trục D: pretrain hay train từ đầu

#diff-table("val", (("b4", "d_random_100"), ("b3", "d_random_100")),
  caption: [Prior khởi tạo từ weights NowcastNet (pretrain trên MRMS) so với khởi tạo ngẫu nhiên, ở 100 % dữ liệu, cùng
    32.000 bước (val).]) <tab-axisd>

Ở mức 100 % dữ liệu, khởi tạo prior từ NowcastNet cho hiệu P #dci(dP("val", "b4", "d_random_100")) và hiệu P#sub[QM]
#dci(dPQM("val", "b4", "d_random_100")). #if excludes0(dP("val", "b4", "d_random_100")) and excludes0(dPQM("val", "b4", "d_random_100")) [Cả hai CI đều không chứa 0, tức pretrain cải thiện kỹ năng thật chứ không chỉ lượng mưa. Trong họ B, đây là hiệu lớn nhất còn lại sau khớp phân vị.] else [Theo tiêu chí chốt trước, pretrain chưa được tính là thắng.] Đáng chú ý, prior khởi tạo ngẫu nhiên còn kém hơn không dùng prior: P của B4 train từ đầu là #Pe("val", "d_random_100"), thấp hơn B1 (#Pe("val", "b1")), giống nhận xét của PG-FMM rằng một prior kém còn tệ hơn không có prior.

#pending[05–07/11/2026][Các điểm 10 %, 25 % và 50 % số ngày train (mỗi mức một cặp pretrain / từ đầu, cùng 10.000 bước),
  để vẽ đường cong lợi ích của pretrain theo lượng dữ liệu. Giả thuyết: lợi ích của pretrain lớn dần khi dữ liệu ít đi.]

== Hướng C: vận tốc Doppler

#pending[06/11/2026][C-base và C (cùng khởi tạo từ B4, cùng 25.000 bước, cùng tập ca có velocity). Giả thuyết chốt
  trước: C hơn C-base về P trên nhóm gộp khởi phát + phát triển (411 ca trên val), với CI không chứa 0; nhóm khởi phát
  riêng (32 ca) chỉ là hàng thăm dò; các nhóm tan và ổn định báo như thường. Nếu C không hơn, đó là kết quả âm có giá
  trị: vận tốc chưa khử gấp, ở 3 khung cuối, không đủ để mô hình nhận ra đối lưu sắp hình thành.]

== Tốc độ và tài nguyên

#pending[tối 03/11/2026][Số tham số, VRAM đỉnh và giây mỗi dự báo (batch 1, 512², RTX 3060) của B0, B4, B4-ctx,
  NowcastNet-FT (hai bước) và STLDM. Đã có: NowcastNet zero-shot 1 km
  #{let s = run("val", "nowcastnet_zs"); if s != none and s.speed != none { fixed(s.speed.s_per_forecast_median, nd: 2) } else { "—" }} giây,
  2 km #{let s = run("val", "nowcastnet_zs_2km"); if s != none and s.speed != none { fixed(s.speed.s_per_forecast_median, nd: 2) } else { "—" }} giây
  mỗi dự báo (8 thành viên).]

== Kết quả trên tập test

#pending[08–09/11/2026][Lần chấm test duy nhất cho các mô hình đã đóng băng (@sec-test). Bảng chính
  của luận văn sẽ là bảng này.]
