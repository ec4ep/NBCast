# Tổng quan tài liệu (nháp)

> Nháp chương Tổng quan. Nội dung và số liệu lấy từ `docs/handoff/RESEARCH-nhabe-nowcast-models.md` và bằng chứng
> nguyên văn trong `docs/handoff/research-digest-2026-10-23.txt` (deep-research ngày 23/10/2026: 26 nguồn gốc,
> 30 nhận định được kiểm chứng chéo).
> Quy ước: số có dấu ✓ đã được kiểm chứng chéo. Số có dấu [cvk] (chưa kiểm chứng) lấy thẳng từ bài gốc; trước khi
> đưa vào luận văn phải mở lại bài gốc để kiểm. Số đo trên các bộ dữ liệu khác nhau không so trực tiếp được với
> nhau, xem mục 7.

## 1. Bài toán dự báo mưa ngắn hạn bằng radar

- Dự báo mưa ngắn hạn (short-term precipitation forecasting, thường gọi là nowcasting) dự báo trường mưa trong vài
  giờ tới, chủ yếu từ chuỗi ảnh radar thời tiết gần nhất.
- Theo phân loại của WMO, nowcasting là 0–2 giờ. Luận văn dùng 0–3 giờ (9 khung vào → 20 khung ra, 10 phút/khung),
  nên định nghĩa "short-term" ngay từ đầu và vẫn dùng từ khóa "precipitation nowcasting" để nối với tài liệu. [D-18]
- Ở quy mô này, mô hình số trị (NWP) chưa kịp hấp thụ quan sát mới. Vì vậy các phương pháp dựa trên dữ liệu radar
  chiếm ưu thế ở 0–2 giờ.
- Ba khó khăn chung:
  - mưa to (≥10 mm/h) hiếm và chiếm diện tích nhỏ;
  - mô hình học bằng sai số trung bình có xu hướng làm mờ trường mưa;
  - mưa hình thành mới hoặc đi vào từ ngoài miền không thể suy ra từ ảnh quá khứ.

## 2. Ngoại suy Lagrangian và pysteps

- Nhóm phương pháp cổ điển ước lượng trường chuyển động (motion field) từ vài khung cuối rồi ngoại suy theo chuyển
  động đó bằng sơ đồ bán Lagrange (semi-Lagrangian). Thư viện chuẩn là pysteps (Pulkkinen et al. 2019,
  GMD 12:4185).
  - **Lucas–Kanade (LK):** ước lượng chuyển động theo luồng quang học thưa, sau đó ngoại suy. Kết quả sắc nét, nhưng
    giả định cường độ không đổi theo thời gian.
  - **S-PROG:** phân rã trường mưa thành các thang không gian (cascade) và cho mỗi thang tắt dần theo một mô hình tự
    hồi quy (AR), nhờ vậy các thang nhỏ, khó đoán, mất đi nhanh hơn. Hơn ngoại suy khoảng 20% CSI sau 2 giờ nhưng
    trường mưa mờ hơn [cvk].
  - **STEPS:** S-PROG cộng nhiễu ngẫu nhiên theo từng thang để sinh ensemble.
- Các baseline này rất khó thắng ở ngưỡng mưa to:
  - Trong MAG-Net (2026), SimVP-v2, Earthformer và FlowCast được train lại cùng giao thức, và cả ba đều thua hoặc ngang
    LK ở 40 dBZ (CSI 0,189 / 0,160 / 0,158 so với LK 0,193) [cvk].
  - Trong MambaRain, không mô hình deep learning nào làm baseline thắng S-PROG ở ≥15/20/30 dBZ [cvk].
  - Với RainNet (Ayzel et al. 2020), luồng quang học thắng CNN ở ngưỡng 10–15 mm/h [cvk].

## 3. Học sâu deterministic

- **Mạng hồi quy và tích chập:**
  - ConvLSTM, TrajGRU và bộ dữ liệu HKO-7 (Shi et al. 2017) mở đầu hướng học sâu cho bài toán này.
  - RainNet dùng U-Net.
  - SimVP / SimVP-v2 (OpenSTL) dịch chuyển hoàn toàn bằng tích chập với khối gSTA; mô hình đơn giản nhưng thường dẫn
    đầu về CSI theo pixel. Trên MeteoNet, SimVP còn hơn cả STLDM [cvk].
  - Earthformer (Gao et al. 2022) dùng cuboid attention, đạt CSI-M 0,4419 trên SEVIR [cvk], nhưng tốn bộ nhớ: phải
    dùng gradient checkpointing, và trên V100 16 GB chỉ chạy được batch 2–4 ở 384².
- **Hiện tượng làm mờ:** train bằng MSE/MAE cho ra dự báo là trung bình có điều kiện, nên mất cấu trúc nhỏ và cường
  độ đỉnh.
  - DGMR (Ravuri et al. 2021) chỉ ra rằng U-Net đạt CSI cao chính nhờ làm mờ, và đề xuất đo thêm độ nét bằng phổ công
    suất trung bình theo bán kính (RAPSD).
  - Trên HKO-7, MSE gần như không tương quan với CSI mưa to (Kendall τ ≈ −0,07 ở ≥10 mm/h) [cvk].
- Trong luận văn, SimVP-v2 train bằng MSE là hàng B0 của bảng ablation, đồng thời là đối thủ deterministic hiện đại
  duy nhất. [D-22]

## 4. Kết hợp vật lý: NowcastNet và các hậu duệ

- **NowcastNet** (Zhang et al. 2023, Nature) gồm hai phần:
  - **mạng evolution:** dự đoán trường chuyển động và một thành phần tăng/giảm cường độ, rồi advect trường mưa bằng
    toán tử semi-Lagrangian khả vi; nội suy bilinear dùng cho loss, nearest dùng để truyền sang bước sau;
  - **mạng generative:** train theo kiểu GAN có điều kiện, thêm chi tiết đối lưu lên trường đã advect.
  - Bài báo pretrain trên dữ liệu Mỹ (MRMS), rồi fine-tune sang Trung Quốc với learning rate của mạng evolution bằng
    1/10 mạng generative.
  - Bảng của CasCast trên SEVIR ghi NowcastNet đạt CSI-219 POOL16 0,2700 ✓.
  - Trên MeteoNet, ở ngưỡng ≥30 mm/h tính theo pixel, NowcastNet còn hơn CasCast (0,1236 so với 0,1204) [cvk].
- **Chuyển giao sang vùng khác:** chạy zero-shot không phải so sánh công bằng.
  - Weights học ở pixel khoảng 2 km, còn lưới Nhà Bè là 1 km.
  - Một nghiên cứu tương tự (LightningCast chuyển sang vùng nhiệt đới Brazil) cho thấy fine-tune chỉ với 10% dữ liệu
    đã hơn zero-shot 12,8% CSI và hơn train từ đầu [cvk].
  - Luận văn vì thế có cả hàng NowcastNet zero-shot lẫn NowcastNet fine-tune. [D-21]
- **PG-FMM** (ACCV 2026): giữ ý tưởng của NowcastNet nhưng sinh chi tiết bằng flow-map matching với 4 bước lấy mẫu,
  và prior Lagrangian học được có thêm thành phần nguồn/thoát (source/sink).
  - SEVIR CSI-M 0,3614 so với NowcastNet 0,2791 ✓.
  - Ablation cho thấy một prior kém còn tệ hơn không dùng prior.

## 5. Mô hình sinh: GAN, diffusion và flow matching

- **DGMR** (Ravuri et al. 2021): GAN có điều kiện, được các nhà dự báo của Met Office đánh giá cao; đồng thời đặt ra
  cách lấy mẫu crop ưu tiên mưa (importance sampling) mà luận văn dùng lại. [SPEC §3.5]
- **Diffusion trong không gian latent:**
  - PreDiff và LDCast tốn kém: riêng PreDiff mất 12 ngày train VAE và 32 ngày train denoiser trên 4×A10G ✓.
  - **CasCast** (ICML 2024) nối một mô hình deterministic với latent diffusion: SEVIR CSI-219 POOL16 0,2841 so với
    NowcastNet 0,2700, tức chỉ hơn 5% ✓. Riêng stage diffusion tốn khoảng 72 A100-giờ ✓. Autoencoder làm mất thông
    tin chính ở cường độ cao ✓.
- **DiffCast** (CVPR 2024): một backbone deterministic cộng residual diffusion trên pixel.
  - SEVIR 128²: CSI 0,3077 so với SimVP 0,2662 ✓.
  - Train cần 33,8 GB bộ nhớ ở 128² ✓.
  - Ablation: train chung backbone và diffusion tốt hơn đóng băng backbone; bỏ loss MSE thì CSI tụt xuống dưới SimVP.
  - Trên Shanghai (một radar), CSI theo pixel chỉ tăng 0,5–4,9% ✓.
- **STLDM** (TMLR 2025, HKUST và Đài Thiên văn Hồng Kông) gồm VAE, translator SimVP-v2 và latent denoiser, train end
  to end.
  - HKO-7: CSI-m 0,3191 so với DiffCast 0,3013 và SimVP 0,3020 ✓.
  - Suy luận 2,41 s/mẫu ở 512² trên RTX 3090 ✓; train khoảng 48 GPU-giờ ở 128² ✓.
  - Code MIT. Đây là đối thủ sinh được chọn trong luận văn, vì là radar đơn ở vùng khí hậu cận nhiệt đới. [D-09, D-35]
- **Flow matching:**
  - FlowCast (ICLR 2026): SEVIR CSI-M 0,460 / CRPS 0,0182, so với CasCast 0,442 / 0,0201 cùng ngân sách; CFM 1 bước
    tốt hơn DDIM 100 bước [cvk]. Bản gốc train trên 4×H100 trong 7 ngày, nên luận văn không chạy lại. [D-22]
  - PixelFlowCast và FREUD đưa flow matching lên pixel hoặc lên latent.
  - FREUD chỉ ra rằng classifier-free guidance làm phóng đại cường độ, nên CSI cao kèm bias > 1 có thể là ảo. Ensemble
    của CasCast thì quá tự tin: reliability index 0,312 so với 0,135 của FREUD [cvk].
- **Nhận xét chung:** phần sinh chủ yếu cải thiện CSI pooled, độ nét và CRPS; CSI theo pixel tăng ít, và trên dữ liệu
  một radar còn ít hơn.
  - exPreCast-ENS (2026): một residual diffusion nhỏ (6M tham số) trên backbone 3D Swin. Trên dữ liệu KMA, CSI
    ≥10 mm/h ở +60 phút tăng từ 0,162 lên 0,280 [cvk]; nhưng ở lưới 1 km của MeteoNet, CSI ≥40 dBZ gần như không đổi
    (0,051 → 0,052) [cvk].

## 6. Thiết kế loss và đầu ra

- **Trọng số theo cường độ:** w = min(24, 1 + x), dùng trong DGMR và NowcastNet.
  - Trên HKO-7, ConvGRU train không có balanced loss thua cả luồng quang học ở ≥10 và ≥30 mm/h [cvk].
  - Lưu ý: loss có trọng số tăng CSI phần lớn nhờ dự báo dư (over-predict), nên phải báo kèm bias và FAR. [D-30]
- **Loss trong miền phổ:**
  - PCPSD đưa CSI của SDIR từ 0,4057 lên 0,4497 trên Shanghai [cvk].
  - FACL (NeurIPS 2024) làm CSI pooled 16×16 trên HKO-7 tăng gần gấp đôi, nhưng CSI theo pixel lại giảm ở 4/9 cặp
    backbone–dataset [cvk].
  - SDIR (ICML 2026) hoàn toàn deterministic, tinh chỉnh dần theo dải tần, nhanh hơn diffusion 12 lần [cvk].
- **Đầu ra hai nhánh:** MAG-Net (2026) thêm nhánh phân lớp xác suất vượt ngưỡng cạnh nhánh hồi quy, và CSI ở 40 dBZ
  tăng từ 0,092 lên 0,252 [cvk].
- Các kết quả này dẫn tới thiết kế hướng B: L1 có trọng số, cộng PCPSD, cộng nhánh vượt ngưỡng; mỗi thành phần là một
  hàng ablation. [D-04, ADR-0004]

## 7. Thực hành đánh giá

- **Số liệu giữa các bài không so trực tiếp được.**
  - Cùng tên SEVIR nhưng có ít nhất ba giao thức: 384² với 13→12 khung (Earthformer, CasCast); 128² với 5→20 khung
    (DiffCast, AlphaPre, PG-FMM); 128² với 7→6 khung (PreDiff).
  - Một số bài còn chép hàng baseline từ giao thức khác: PreDiff chép bảng của Earthformer ✓; StormDiT chép bảng của
    AlphaPre.
  - Vì vậy mọi đối thủ trong luận văn đều được chạy lại trên cùng giao thức Nhà Bè, và không số nào chép từ bài báo
    được đặt chung bảng. [D-10, HANDOFF §9]
- **Bộ chỉ số:**
  - CSI, POD, FAR, bias theo ngưỡng;
  - CSI pooled (max-pool 4 và 16 km), để không phạt dự báo lệch vài km;
  - FSS ở nhiều thang;
  - RAPSD, đo độ nét;
  - với ensemble: CRPS, rank histogram, tỉ lệ spread/skill.
- **Ý nghĩa thống kê:** paired bootstrap lấy mẫu theo ngày hoặc theo sự kiện (10.000 lần, khoảng tin cậy 95%), như
  MAG-Net và DGMR. Luận văn dùng bootstrap theo khối ngày, vì các ngày trong một đợt mưa tương quan với nhau. [D-29]

## 8. Dữ liệu nhiều nguồn và khởi phát đối lưu

- Khởi phát đối lưu (convective initiation) là điểm mù chung của mọi mô hình chỉ dùng radar; pysteps, PG-FMM, STLDM
  và StormDiT đều tự thừa nhận [cvk].
- **Doppler velocity:** bài về radar Mumbai (gió mùa) dùng đặc trưng phân kỳ/xoáy từ vận tốc xuyên tâm, nhưng không
  ablate so với chỉ dùng reflectivity [cvk]. Hướng C của luận văn lấp đúng khoảng trống này, với phân tích tách theo
  giai đoạn vòng đời. [D-06, D-39]
- **Vệ tinh:** MAG-Net ghép Himawari qua cross-attention và thu thêm +0,021 CSI ở 40 dBZ (CI 95%: 0,018–0,024) [cvk],
  nhưng không có bằng chứng lợi ích này chuyển được sang vùng khác. Luận văn không dùng vệ tinh. [D-19]

## 9. Khoảng trống và vị trí của luận văn

- **Dữ liệu:** chưa có đánh giá công bằng các phương pháp nowcasting hiện đại trên một radar đơn ở Việt Nam. Luận văn
  làm việc này với tập ca không lọc theo mưa và chia tập theo ngày có ngày đệm. [D-14, D-28]
- **Mô hình:** chưa có công trình nào kết hợp prior vật lý (evolution kiểu NowcastNet) với một head flow matching nhỏ
  có điều kiện, train được trên một GPU 12 GB, cho radar đơn vùng nhiệt đới. [D-05, ADR-0005]
- **Đầu vào:** đóng góp riêng của Doppler velocity cho từng giai đoạn vòng đời chưa được ablate trên radar nhiệt đới.
  [D-06, D-39]
- **Phương pháp đánh giá:** báo kèm bias/FAR và CSI sau khớp phân vị cạnh CSI, để tách "thắng nhờ dự báo dư" khỏi
  thắng thật. [D-30]

## Nguồn chính (đối chiếu trước khi trích)

NowcastNet (Nature 2023, doi:10.1038/s41586-023-06184-4); DGMR (arXiv:2104.00954); Earthformer (arXiv:2207.05833);
PreDiff (arXiv:2307.10422); CasCast (arXiv:2402.04290); DiffCast (arXiv:2312.06734); STLDM (arXiv:2512.21118);
FlowCast (arXiv:2511.09731); FREUD (arXiv:2605.31204); PG-FMM (arXiv:2609.37487); PixelFlowCast (arXiv:2605.10046);
SDIR (arXiv:2606.02661); exPreCast-ENS (arXiv:2608.30205); MAG-Net (arXiv:2604.02818); MambaRain (arXiv:2605.14606);
StormDiT (arXiv:2601.20342); Nowcast3D (arXiv:2511.04659); FACL (NeurIPS 2024); HKO-7 (arXiv:1706.03458);
RainNet (GMD 13:2631, 2020); pysteps (GMD 12:4185, 2019); radar Mumbai (arXiv:2607.16080); LightningCast–Brazil
(doi:10.1002/met.70174).
