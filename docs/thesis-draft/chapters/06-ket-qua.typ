#import "../lib.typ": *

#let sig(d) = if excludes0(d) [CI 95 % không chứa 0] else [CI 95 % chứa 0]
#let fig(path, cap) = figure(image(path, width: 100%), caption: cap)
#let F = "b1_ctx_facl_ens"

= Kết quả

Chương này trình bày kết quả trên val (3.373 ca) và `val_indep` (353 ca độc lập), dùng để chọn mô hình, rồi kết quả của
lần chấm test duy nhất (@sec-kq-test), là kết quả chính thức của luận văn. Các mô hình được đóng băng ngày 12/11/2026,
mỗi checkpoint được ghim bằng sha256, và test chỉ được chấm sau đó. Trong các bảng hiệu, số in đậm là hiệu có CI 95 %
không chứa 0. Khoảng tin cậy: block bootstrap vòng theo ngày, khối #R.bootstrap.block_days ngày,
#int-vi(R.bootstrap.reps) lần lặp. Tên mô hình theo bản luận văn cuối; bảng đối chiếu với tên cũ (B0–B4) ở @tab-names.

#figure(
  table(
    columns: (auto, auto, 1fr),
    align: (left, left, left),
    stroke: 0.4pt + gray,
    table.header[*Tên cũ*][*Tên trong luận văn*][*Thành phần*],
    [B0], [SimVP-MSE], [SimVP-v2, MSE trong không gian log],
    [B1], [SimVP-WL1], [+ L1 có trọng số theo cường độ],
    [B2 / B2-FACL], [SimVP-PCPSD / SimVP-FACL], [+ loss phổ PCPSD / FACL],
    [B3], [EvoSimVP-noHead], [+ prior evolution của NowcastNet],
    [B4], [EvoSimVP], [+ nhánh xác suất vượt ngưỡng],
    [B4-time / B4-ctx], [EvoSimVP-Time / EvoSimVP-Ctx], [+ giờ trong ngày / + FiLM thời gian và khí hậu theo giờ],
    [B1-ctx-FACL], [SimVP-FACL-Ctx], [SimVP-WL1 + FACL + ngữ cảnh + nhánh vượt ngưỡng, không prior],
    [—], [*SimVP-FACL-Ctx-Ens*], [*Mô hình đề xuất*: 3 seed của SimVP-FACL-Ctx gộp bằng PMM, ngưỡng quyết định theo lead],
    [A], [FlowHead, -W24, -W8], [head sinh flow matching gắn trên EvoSimVP],
    [trục D], [Pretrain / Từ đầu x %], [prior khởi tạo từ NowcastNet hay ngẫu nhiên],
  ),
  caption: [Tên mô hình.],
) <tab-names>

== Ba tầng chỉ số: P, P#sub[QM] và P#sub[opt] <sec-kq-tang>

Mỗi mô hình được báo ở ba tầng (D-64, chốt trước khi chấm test): P thô; P#sub[QM] sau khớp phân vị về phân phối quan
sát (bias ≈ 1); và P#sub[opt] ở ngưỡng quyết định tối ưu theo từng lead của chính mô hình đó, chọn ngoài mẫu trên val
(@sec-danhgia-popt). Lý do: ở mức kỹ năng này (CSI ≈ 0,04–0,07), CSI đạt cực đại khi bias khoảng 3 @baldwin2006bias,
nên P thô thưởng cho mô hình dự báo dư. Theo P#sub[QM] và P#sub[opt], mọi mô hình trong họ SimVP train trên toàn bộ
dữ liệu đều có điểm cao hơn NowcastNet-FT-GAN, còn theo P thô thì không (@fig-tang-val).

#fig("../../results/thesis/final/p_tiers_val.png", [Ba tầng P, P#sub[QM], P#sub[opt] của từng mô hình trên val; cột phải là
  bias ≥ 10 mm/h của dự báo thô.]) <fig-tang-val>

== Các phương pháp đối chứng

#main-table("val", ("persistence", "lk_b0", "sprog_c6_ar2", "nowcastnet_zs", "nowcastnet_zs_2km",
  "nowcastnet_ft_evo", "nowcastnet_ft_gan"),
  caption: [Các đối chứng trên val. P: CSI ≥ 10 mm/h trung bình +70…+180 phút; P#sub[QM], P#sub[opt]: sau khớp phân
    vị và ở ngưỡng tối ưu (fit trên val); bias, FAR, POD ở ≥ 10 mm/h, trung bình cùng các lead.]) <tab-baselines>

Ở tầm 1–3 giờ, các phương pháp ngoại suy chỉ hơn persistence một chút: P của LK là #Pe("val", "lk_b0") so với
#Pe("val", "persistence"). S-PROG làm mượt các thang nhỏ nên CSI pooled giảm mạnh. NowcastNet zero-shot có P cao hơn các
phương pháp ngoại suy dù chưa từng thấy dữ liệu Nhà Bè; chạy ở 2 km (đúng độ phân giải lúc train) tốt hơn ở 1 km.
Fine-tune bước 1 (chỉ mạng evolution) giữ P gần như zero-shot nhưng đưa bias về gần 1. Fine-tune bước 2 (GAN) cho P cao
nhất trong các đối chứng (#Pe("val", "nowcastnet_ft_gan")), nhưng bias ≥ 10 mm/h là
#val("val", "nowcastnet_ft_gan", "bias10", nd: 2): mô hình vẽ diện tích mưa to gấp đôi thực tế, và sau khớp phân vị P
giảm còn #PQMe("val", "nowcastnet_ft_gan").

Trên `val_indep`, STEPS (ensemble 8 thành viên) có P #Pe("val_indep", "steps_c6_ar1_m8") và STLDM
#Pe("val_indep", "stldm_s017"), đều dưới persistence (#Pe("val_indep", "persistence")). STLDM được train ở crop 128² và
giới hạn bởi một GPU 12 GB; kết quả này không có nghĩa là STLDM kém trên dữ liệu và phần cứng của bài gốc.

== Ablation và đường tới mô hình đề xuất

#main-table("val", ("b0", "b1", "b2", "b2_facl", "b3", "b4", "b4_ctx", "b4_ctx_facl", "b1_ctx_facl", F),
  caption: [Ablation trên val, từ SimVP-MSE tới mô hình đề xuất.]) <tab-ablation>

#diff-table("val", (("b1", "b0"), ("b2", "b1"), ("b2_facl", "b1"), ("b3", "b1"), ("b4", "b3"), ("b4_ctx", "b4"),
  ("b4_ctx_facl", "b4_ctx"), ("b4_ctx_facl", "b1_ctx_facl"), ("b1_ctx_facl", "b4"), (F, "b1_ctx_facl")),
  caption: [Hiệu ghép cặp giữa các hàng ablation (val).]) <tab-ablation-diff>

- *Đổi hàm mất mát* (SimVP-MSE → SimVP-WL1) tạo bước nhảy lớn nhất về P thô. SimVP-MSE gần như không bao giờ dự báo
  tới 10 mm/h từ +60 phút, nên P ≈ 0 ở cả ba seed. L1 có trọng số đưa P lên #Pe("val", "b1")
  (#sig(dP("val", "b1", "b0"))). Tuy vậy, sau khớp phân vị SimVP-MSE đạt P#sub[QM] #PQMe("val", "b0"): nó đặt mưa ở
  gần đúng chỗ nhưng với cường độ quá thấp, và phần lớn mức tăng P thô của loss có trọng số là hiệu chỉnh cường độ.
- *Loss phổ*: PCPSD không cải thiện; FACL tăng P#sub[QM] (#dci(dPQM("val", "b2_facl", "b1"))) và P#sub[opt]
  (#dci(dPopt("val", "b2_facl", "b1"))).
- *Prior evolution* không thêm kỹ năng định vị ở thang pixel. Hai mô hình chỉ khác nhau ở prior, EvoSimVP-Ctx-FACL và
  SimVP-FACL-Ctx, có hiệu P#sub[QM] #dci(dPQM("val", "b4_ctx_facl", "b1_ctx_facl")) và P#sub[opt]
  #dci(dPopt("val", "b4_ctx_facl", "b1_ctx_facl")). Prior cũng làm mỗi bước train chậm gấp đôi, nên mô hình cuối bỏ
  prior.
- *Ngữ cảnh và FACL cộng dồn*: SimVP-FACL-Ctx hơn EvoSimVP #dci(dPopt("val", "b1_ctx_facl", "b4")) về P#sub[opt].
- *Ensemble ba seed* hơn một seed #dci(dPopt("val", F, "b1_ctx_facl")) về P#sub[opt] trên val. Ba seed của
  SimVP-FACL-Ctx có P#sub[opt] trên val gần như bằng nhau (#POPTe("val", "b1_ctx_facl", nd: 3),
  #POPTe("val", "b1_ctx_facl_s1_lap", nd: 3), #POPTe("val", "b1_ctx_facl_s2", nd: 3)).

== Mô hình đề xuất so với các mô hình khác (val)

#diff-table("val", (("persistence", F), ("lk_b0", F), ("sprog_c6_ar2", F), ("nowcastnet_zs", F),
  ("nowcastnet_zs_2km", F), ("nowcastnet_ft_evo", F), ("nowcastnet_ft_gan", F), ("b0", F), ("b4", F), ("b4_ens", F),
  ("b4_ctx", F), ("b1_ctx_facl", F)),
  caption: [Hiệu của từng mô hình so với SimVP-FACL-Ctx-Ens trên val (âm: mô hình đề xuất tốt hơn).]) <tab-vs-final>

#fig("../../results/thesis/final/delta_vs_final_val.png", [Hiệu P, P#sub[QM] và P#sub[opt] của từng mô hình so với
  SimVP-FACL-Ctx-Ens trên val, kèm CI 95 %.])

So với NowcastNet-FT-GAN, đối chứng mạnh nhất, hiệu P#sub[opt] (GAN − đề xuất) là
#dci(dref("val", "nowcastnet_ft_gan", "P_opt")) và hiệu P#sub[QM] là #dci(dref("val", "nowcastnet_ft_gan", "P_QM")); về
P thô hai mô hình #if excludes0(dref("val", "nowcastnet_ft_gan", "P")) [khác nhau có ý nghĩa] else [không phân biệt
được]. So với EvoSimVP, mô hình đề xuất hơn về P#sub[opt], còn hiệu P#sub[QM] trên val
#if excludes0(dref("val", "b4", "P_QM")) [cũng có ý nghĩa] else [có CI chứa 0], nên trên val tiêu chí "thắng" so với
EvoSimVP #if excludes0(dref("val", "b4", "P_QM")) and excludes0(dref("val", "b4", "P_opt")) [đạt] else [chưa đạt].

Theo các tiêu chí phụ, mô hình đề xuất có hai điểm yếu rõ. Trường mưa thô dự báo thiếu (bias
#val("val", F, "bias10", nd: 2)) và rất mờ ở thang nhỏ: ở bước sóng 4 km, phổ của nó thấp hơn quan sát 23–26 dB, so với
8–14 dB của EvoSimVP (@fig-psd); từng thành viên cũng mờ như ensemble, nên độ mờ không do bước gộp PMM. Ở 20 và 30
mm/h, CSI pooled của nó sụt nhanh nhất, gần 0 ở 30 mm/h từ +60 phút (@fig-pooled). Ưu thế đã chứng minh là ưu thế về vị
trí vùng mưa ≥ 10 mm/h sau khi hiệu chỉnh ngưỡng, không phải về cường độ của trường mưa thô.

#fig("../../results/thesis/final/multi_psd.png", [PSD theo bước sóng sau 1, 2 và 3 giờ trên `val_indep`.]) <fig-psd>
#fig("../../results/thesis/final/multi_csi_pooled.png", [CSI pooled 4 km theo lead ở ba ngưỡng trên val.]) <fig-pooled>

== Hướng ngữ cảnh <sec-kq-ngucanh>

#diff-table("val", (("b4_time", "b4"), ("b4_ctx", "b4"), ("b4_ctx", "b4_time")),
  caption: [Các hàng ngữ cảnh so với EvoSimVP và với nhau (val).]) <tab-ctx>

*EvoSimVP-Time* không đạt tiêu chí chốt trước: hiệu P so với EvoSimVP là #dci(dP("val", "b4_time", "b4")).
*EvoSimVP-Ctx* tăng P rõ (#dci(dP("val", "b4_ctx", "b4"))) nhưng P#sub[QM] thì không
(#dci(dPQM("val", "b4_ctx", "b4"))), nên theo tiêu chí chốt trước cho hướng này nó không thắng EvoSimVP (H1 không đạt).
Brier ≥ 10 mm/h không giảm có ý nghĩa (H2 không đạt), và Brier ≥ 20 mm/h còn tăng khoảng 11 %. H3 đạt: P trên nhóm khởi
phát + phát triển tăng. Mức tăng P chủ yếu đến từ việc giảm dự báo thiếu (bias #val("val", "b4", "bias10", nd: 2) →
#val("val", "b4_ctx", "bias10", nd: 2)), việc mà khớp phân vị cũng làm được. Theo P#sub[opt], ngữ cảnh có đóng góp
#dci(dPopt("val", "b4_ctx", "b4")), và được giữ trong mô hình cuối.

#group-table("val", ("b4", "b4_time", "b4_ctx", F), groups: ("initiation+growth", "steady", "decay"),
  caption: [P theo giai đoạn vòng đời trên val (số ca trong ngoặc).]) <tab-groups>

== Mô hình sinh: FlowHead và STLDM

#main-table("val_indep", ("b4", "a_head", "a_head_w", "a_head_w8", "stldm_s017"),
  caption: [Các mô hình sinh trên `val_indep` (ensemble M = 8, chấm qua PMM); EvoSimVP để tham chiếu.]) <tab-gen>

Với loss flow matching không trọng số (cùng loại loss làm SimVP-MSE thất bại), head học một phép sửa gần như tất định và
xóa mưa to: P #Pe("val_indep", "a_head"), bias #val("val_indep", "a_head", "bias10", nd: 2). Thêm trọng số theo cường độ
thì ngược lại: P thô tăng lên #Pe("val_indep", "a_head_w") (trần 24) và #Pe("val_indep", "a_head_w8") (trần 8), cao hơn
EvoSimVP (#Pe("val_indep", "b4")), nhưng bias là #val("val_indep", "a_head_w", "bias10", nd: 2) và
#val("val_indep", "a_head_w8", "bias10", nd: 2): CSI cao nhờ vẽ dư diện tích mưa to, đúng trường hợp chốt chặn bias được
thiết kế để bắt. Theo quyết định ngày 03/11, hướng này được đóng lại và báo như một kết quả âm. STLDM, kể cả sau khi train
lại denoiser trên latent đã chuẩn hóa, có P dưới persistence.

== Pretrain hay train từ đầu

#diff-table("val", (("b4", "d_random_100"), ("d_mrms_50", "d_random_50"), ("d_mrms_25_lap", "d_random_25_lap"),
  ("d_mrms_10", "d_random_10")),
  caption: [Prior khởi tạo từ NowcastNet (pretrain trên MRMS) so với khởi tạo ngẫu nhiên, ở 100 % (32.000 bước) và 50 /
    25 / 10 % số ngày train (10.000 bước) trên val.]) <tab-axisd>

Pretrain cho P cao hơn train từ đầu ở cả bốn mức (@tab-axisd). Sau khớp phân vị, phần hơn nhỏ hơn và không phải mức nào
cũng có ý nghĩa. Với 10 % dữ liệu, mô hình có pretrain (#Pe("val", "d_mrms_10")) đã gần bằng chính nó ở 50 %
(#Pe("val", "d_mrms_50")), còn mô hình train từ đầu chỉ đạt #Pe("val", "d_random_10"). Prior khởi tạo ngẫu nhiên còn kém
hơn không có prior: P của EvoSimVP-Scratch là #Pe("val", "d_random_100"), thấp hơn SimVP-WL1 (#Pe("val", "b1")).
Pretrain giúp prior, nhưng prior đã pretrain vẫn không hơn mô hình bỏ hẳn prior (mục trên).

== Các hướng không giữ: Doppler, CMAX, vệ tinh, ensemble khác họ

#diff-table("val", (("b4_cmax", "b4"), ("b1_ctx_facl_sat", "b1_ctx_facl"), ("b1_ctx_facl_sat", "b1_ctx_facl_satshuf"),
  ("b4_gan", "b4"), ("b4_gan", "nowcastnet_ft_gan")),
  caption: [Các hướng mở rộng không được giữ (val).]) <tab-neg>

- *Vận tốc Doppler* (so trên 2.343 ca val có vận tốc, tiêu chí trên nhóm khởi phát + phát triển): trên EvoSimVP, Doppler
  tăng P của nhóm này +0,0011 [0,0001; 0,0023], khoảng 3 % tương đối, nhưng P#sub[QM] không tăng có ý nghĩa và trên
  `val_indep` hiệu P chứa 0. Trên EvoSimVP-Ctx, Doppler không thêm gì (−0,0005 [−0,0012; 0,0000]). Đưa vận tốc qua một
  nhánh FiLM riêng (EvoSimVP-DopFiLM) còn kém hơn: −0,0015 [−0,0021; −0,0007] về P trên val. Mô hình cuối không dùng
  Doppler.
- *CMAX* (thông tin chiều đứng): không khác EvoSimVP ở cả ba tầng.
- *Ảnh vệ tinh Himawari* (D-66, đóng lại theo D-70): SimVP-FACL-Ctx-Sat không khác SimVP-FACL-Ctx trên val, và không
  hơn bản đối chứng nhận ảnh của một ngày khác. Mức tăng trên `val_indep` của seed đầu (+0,005 [+0,000; +0,010] về
  P#sub[opt]) không lặp lại ở seed thứ hai, và nằm trong độ dao động giữa các seed (±0,003).
- *Trộn EvoSimVP với NowcastNet-FT-GAN*: P thô tăng nhưng chỉ vì dự báo dư; P#sub[QM] và P#sub[opt] giảm.
- *Xác suất vượt ngưỡng hiệu chỉnh bằng khí hậu theo giờ*: Brier ≥ 10 mm/h giảm 23 % [13 %; 33 %], nhưng chỉ ngang khí
  hậu (Brier skill score gần 0); ở 1–3 giờ, xác suất mưa to tại từng pixel gần như chưa có kỹ năng vượt khí hậu.

== Tốc độ và tài nguyên

#figure(
  table(
    columns: (auto, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    stroke: 0.4pt + gray,
    table.header[*Mô hình*][*Tham số (M)*][*Thành viên*][*VRAM đỉnh (GB)*][*Giây / dự báo*],
    [NowcastNet ZS 1 km], [34,9], [8], [0,74], [1,21],
    [NowcastNet ZS 2 km], [34,9], [8], [0,29], [0,49],
    [NowcastNet-FT-Evo], [34,9], [8], [0,86], [1,29],
    [NowcastNet-FT-GAN], [34,9], [8], [0,89], [1,25],
    [SimVP-MSE], [17,2], [1], [3,77], [0,40],
    [EvoSimVP], [27,1], [1], [5,24], [0,58],
    [EvoSimVP-Ctx], [27,4], [1], [5,45], [0,59],
    [STLDM], [82,2], [8], [2,65], [53,6],
    [*SimVP-FACL-Ctx-Ens*], [3 × 17,8], [3], [4,12], [1,44],
  ),
  caption: [Tốc độ trên RTX 3060, batch 1, lưới 512², 20 khung (trung vị 50 lần đo sau 5 lần khởi động). pysteps trên
    CPU: persistence 0,0005 giây, LK 1,25 giây, S-PROG 2,38 giây, STEPS (8 thành viên) 21,9 giây.],
) <tab-speed>

Mọi mô hình trừ STLDM dự báo 3 giờ trong chưa tới 1,5 giây, nhanh hơn rất nhiều so với chu kỳ 10 phút của radar.

== Kết quả trên tập test <sec-kq-test>

#main-table("test", ("persistence", "lk_b0", "sprog_c6_ar2", "nowcastnet_zs", "nowcastnet_zs_2km",
  "nowcastnet_ft_evo", "nowcastnet_ft_gan", "b0", "b4", "b4_ens", "b4_ctx", "b1_ctx_facl", F),
  caption: [Kết quả trên test (04–06/2023, #int-vi(run("test", F).n_cases) ca). Ánh xạ khớp phân vị và ngưỡng của
    P#sub[opt] fit trên val của chính mô hình đó, nên trên test cả hai là ngoài mẫu.]) <tab-test>

#diff-table("test", (("persistence", F), ("lk_b0", F), ("sprog_c6_ar2", F), ("nowcastnet_zs", F),
  ("nowcastnet_zs_2km", F), ("nowcastnet_ft_evo", F), ("nowcastnet_ft_gan", F), ("b0", F), ("b4", F), ("b4_ens", F),
  ("b4_ctx", F), ("b1_ctx_facl", F)),
  caption: [Hiệu của từng mô hình so với SimVP-FACL-Ctx-Ens trên test (âm: mô hình đề xuất tốt hơn).]) <tab-test-diff>

#fig("../../results/thesis/final/p_tiers_test.png", [Ba tầng P, P#sub[QM], P#sub[opt] trên test.])

Theo tiêu chí đã chốt, mô hình đề xuất hơn một mô hình khi CI của cả ΔP#sub[QM] lẫn ΔP#sub[opt] đều không chứa 0
(@tab-test-diff). So với NowcastNet-FT-GAN, P#sub[opt] là #POPTe("test", F, nd: 3) so với
#POPTe("test", "nowcastnet_ft_gan", nd: 3), hiệu (GAN − đề xuất) #dci(dref("test", "nowcastnet_ft_gan", "P_opt")); về P
thô hai mô hình #if excludes0(dref("test", "nowcastnet_ft_gan", "P")) [khác nhau có ý nghĩa] else [vẫn không phân biệt
được] (bias của GAN trên test là #val("test", "nowcastnet_ft_gan", "bias10", nd: 2)). So với EvoSimVP, mô hình đề xuất
#if excludes0(dref("test", "b4", "P_QM")) and excludes0(dref("test", "b4", "P_opt")) [đạt tiêu chí trên test] else [chưa
đạt tiêu chí trên test]. P#sub[opt] của mô hình đề xuất trên test (#POPTe("test", F, nd: 3)) so với trên val
(#POPTe("val", F, nd: 3)) cho thấy ngưỡng chọn trên val dùng được trên test, dù test thuộc một giai đoạn khác.

#diff-table("test_indep", (("steps_c6_ar1_m8", F), ("stldm_s017", F), ("nowcastnet_ft_gan", F), ("b1_ctx_facl", F)),
  caption: [Trên `test_indep` (#int-vi(run("test_indep", F).n_cases) ca độc lập). STEPS và STLDM chỉ được chấm ở đây và
    không có lần chấm val để fit ánh xạ và ngưỡng, nên chỉ có ΔP.]) <tab-test-indep>
