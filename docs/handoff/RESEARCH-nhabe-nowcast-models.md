# RESEARCH — Các model nowcasting đối chứng & hướng kiến trúc cho dữ liệu Nhà Bè

> **Nguồn:** deep-research ngày 2026-10-23 (26 nguồn gốc, 30 nhận định kiểm chứng chéo 3 phiếu). Bằng chứng nguyên văn: `research-digest-2026-10-23.txt` cùng thư mục.
> **Cập nhật sau ngày viết (đọc trước):**
> - Toàn bộ dữ liệu MRMS đã bị XÓA khỏi máy GPU (2026-10-23, theo yêu cầu user). Mọi chỗ bên dưới nhắc "tập test MRMS", "test chéo trên MRMS", "máy chỉ còn 60 GB trống" đều KHÔNG còn hiệu lực. Đĩa hiện trống ~316 GB.
> - Từ 2026-10-26 đã có luồng hybrid scan `NHB_CD1_hyb` (14.589 event) và kết quả ablation tiền xử lý (`data/nhabe/ablation_preproc.json`): lấp sector bị chắn giúp ở mọi ngưỡng; cmax dự báo dư diện tích (bias 1,53 so với 1,24 ở 1 mm/h); lưới 2 km cho NowcastNet zero-shot lợi một chút.
> - User đã CHỐT: làm B → A → C, D là trục thí nghiệm; mỗi bước = một hàng ablation (xem `DECISIONS-nhabe-nowcast.md`).

Mình tổng hợp báo cáo từ kết quả đã thu, không chạy tiếp workflow. Đã có 26 nguồn gốc (bài báo, arXiv, repo) và khoảng 140 nhận định. Trong đó 30 nhận định đã qua kiểm chứng chéo 3 phiếu: 25 đứng vững, 5 bị bác. Các nhận định bị bác chủ yếu sai ở chi tiết code/weights và ở cách so bảng; mình đã sửa lại theo bằng chứng phản bác. Số liệu có dấu ✓ là đã kiểm chứng chéo, còn lại lấy thẳng từ bài gốc nhưng chưa kiểm chứng. Bỏ qua khoảng 23 phiếu kiểm chứng còn lại để tiết kiệm token.

Một lưu ý về thuật ngữ: MRMS là bộ dữ liệu radar ghép của NOAA (NowcastNet train và test trên đó), không phải model. "So với MRMS" ở đây nghĩa là chạy các model trên tập test MRMS đang có sẵn trên máy GPU.

## 1. Kết luận chính

1. **Không thể lấy số từ các bài để so trực tiếp.** Cùng tên "SEVIR" nhưng có ít nhất 3 giao thức khác nhau: 384² với 13→12 khung (Earthformer, CasCast), 128² với 5→20 khung (DiffCast, AlphaPre, PG-FMM), và 128² với 7→6 khung (PreDiff). Một số bài còn chép hàng baseline từ giao thức khác: PreDiff chép bảng của Earthformer ✓, StormDiT chép bảng của AlphaPre. Vì vậy mọi đối thủ phải được chạy lại trên giao thức Nhà Bè của bạn.
2. **Phần generative (diffusion, flow matching) chủ yếu làm tăng CSI pooled, độ nét và CRPS.** CSI theo từng pixel tăng ít, và trên dữ liệu một radar thì mức tăng còn nhỏ hơn:
   - DiffCast trên Shanghai (một radar) chỉ tăng 0,5–4,9% CSI pixel ✓.
   - CasCast trên HKO-7 chỉ nhỉnh hơn NowcastNet. Trên MeteoNet, ở ngưỡng ≥30 mm/h tính theo pixel, NowcastNet còn hơn CasCast (0,1236 so với 0,1204).
   - exPreCast-ENS ở lưới 1 km (MeteoNet): CSI ≥40 dBZ gần như không đổi (0,051 → 0,052).
3. **Baseline cổ điển rất khó thắng ở ngưỡng mưa to:**
   - Trong MAG-Net, FlowCast, SimVP-v2 và Earthformer được train lại cùng giao thức và đều thua hoặc bằng pysteps LK ở 40 dBZ (0,189 / 0,160 / 0,158 so với LK 0,193).
   - Trong MambaRain, không model deep learning nào làm baseline thắng S-PROG ở ≥15/20/30 dBZ.
   - Với RainNet, optical flow thắng CNN ở ngưỡng 10–15 mm/h.
   
   Vì vậy việc NowcastNet chỉ ngang LK trên dữ liệu Nhà Bè là bình thường. Tiêu chí thành công thực sự là thắng LK/S-PROG ở ≥10 mm/h với lead time trên 60 phút.
4. **Cách thiết kế loss và đầu ra quan trọng ngang với backbone:**
   - Trên HKO-7, ConvGRU train không có balanced loss thua cả optical flow ở ≥10 và ≥30 mm/h.
   - Thêm spectral loss PCPSD đưa CSI của SDIR từ 0,4057 lên 0,4497 (Shanghai).
   - Đầu ra hai nhánh (regression + phân lớp xác suất vượt ngưỡng) đưa CSI ở 40 dBZ từ 0,092 lên 0,252 (MAG-Net).
   - FACL làm CSI pooled 16×16 trên HKO-7 tăng gần gấp đôi, nhưng CSI pixel lại giảm ở 4/9 cặp backbone–dataset.
   - Balanced/weighted loss tăng CSI chủ yếu nhờ dự báo dư (over-predict), nên phải báo kèm bias và FAR.
5. **Chạy NowcastNet zero-shot không phải là so sánh công bằng.** Chính bài Nature pretrain trên Mỹ rồi mới fine-tune sang Trung Quốc, với learning rate của mạng evolution bằng 1/10 mạng generative. Weights được học ở pixel khoảng 2 km, còn lưới của bạn là 1 km. Một nghiên cứu tương tự (LightningCast chuyển sang vùng nhiệt đới Brazil) cho thấy fine-tune với chỉ 10% dữ liệu đã hơn zero-shot 12,8% CSI và hơn train từ đầu.
6. **Khởi phát đối lưu (convective initiation) là điểm mù chung** của mọi model chỉ dùng radar; pysteps, PG-FMM, STLDM và StormDiT đều tự thừa nhận. Đây là chỗ một luận văn ở vùng nhiệt đới có thể đóng góp thật.
7. **Classifier-free guidance làm cường độ dự báo bị phóng đại** (theo FREUD), nên CSI cao đi kèm bias > 1 có thể là ảo. Ensemble của CasCast thì quá tự tin: reliability index 0,312 so với 0,135 của FREUD.

## 2. Các model đối chứng nên chạy

| Model | Ý tưởng chính | Số liệu nổi bật | Code / weights | Trên RTX 3060 12 GB | Cách dùng |
|---|---|---|---|---|---|
| Persistence, pysteps LK, S-PROG, STEPS | Ngoại suy Lagrangian; S-PROG lọc theo thang đo; STEPS cho ensemble | S-PROG hơn ngoại suy khoảng 20% CSI sau 2 h nhưng mờ hơn; LK sắc nét | pysteps | Chạy trên CPU | **Bắt buộc** |
| NowcastNet | Mạng evolution (motion + residual, semi-Lagrangian) + mạng generative | Bảng CasCast trên SEVIR: CSI-219 POOL16 0,2700 ✓ | Có (bản rewrite của bạn) | Fine-tune trên crop 256 (bài gốc train bằng crop 256, test 512) | **Bắt buộc**: cả zero-shot lẫn bản fine-tune |
| Model cũ U-Net+Transformer | — | — | Của bạn | Nhẹ | Train lại theo giao thức mới (9→20 khung, 1 km) |
| SimVP-v2 / Earthformer | Deterministic: CNN gSTA / cuboid attention | Earthformer SEVIR CSI-M 0,4419; SimVP thường dẫn đầu CSI pixel (MeteoNet: hơn cả STLDM) | Có code | Earthformer cần gradient checkpointing (trên V100 16 GB chỉ chạy batch 2–4 ở 384²) | Một đối thủ deterministic hiện đại |
| **STLDM** (TMLR 2025, HKUST + Đài Thiên văn Hồng Kông) | VAE + SimVP translator + latent denoiser, train end-to-end | HKO-7 CSI-m 0,3191, so với DiffCast 0,3013 và SimVP 0,3020 ✓; 2,41 s/mẫu ở 512² trên RTX 3090 ✓ | Code MIT + weights HKO-7 ✓ | Khoảng 48 GPU-giờ ở 128² trên 3090 ✓ | **Đối thủ generative nên chọn nhất** (khí hậu cận nhiệt đới, một radar) |
| FlowCast (ICLR 2026) | Latent conditional flow matching | SEVIR CSI-M 0,460 / CRPS 0,0182, so với CasCast 0,442 / 0,0201 (cùng budget); CFM 1 bước tốt hơn DDIM 100 bước | Code + weights SEVIR trên Hugging Face ✓ | Bản gốc train 4×H100 trong 7 ngày | Đối thủ generative thứ hai (tùy chọn) |
| CasCast (ICML 2024) | Deterministic + latent diffusion | SEVIR CSI-219 POOL16 0,2841 so với NowcastNet 0,2700 (chỉ +5%) ✓ | Weights chỉ có cho SEVIR ✓ | Riêng stage diffusion tốn khoảng 72 A100-giờ ✓ | Chỉ tham khảo ý tưởng |
| DiffCast (CVPR 2024) | Backbone + residual diffusion trên pixel | SEVIR 128² CSI 0,3077 so với SimVP 0,2662 ✓ | Code chỉ có một phần: nhánh train bị khóa, có 1 checkpoint ✓ | Train cần 33,8 GB ở 128² ✓ — không vừa | Chỉ tham khảo |
| PreDiff, LDCast, DGMR | Latent diffusion / cGAN | PreDiff: train VAE 12 ngày + denoiser 32 ngày trên 4×A10G ✓ | Có | Không khả thi | Bỏ |

**Các model mới 2025–2026, nên lấy ý tưởng chứ không cần chạy lại:**
- **PG-FMM** (ACCV 2026): giống NowcastNet nhưng bước sinh chi tiết dùng flow-map matching chỉ 4 bước lấy mẫu. Bước vật lý dùng prior Lagrangian học được, có thêm thành phần nguồn/thoát (source/sink). SEVIR CSI-M đạt 0,3614, so với NowcastNet 0,2791 ✓. Ablation cho thấy prior kém còn tệ hơn không dùng prior. Đã có code; weights chưa được upload.
- **SDIR** (ICML 2026): hoàn toàn deterministic, tinh chỉnh dần theo dải tần. Trên Shanghai (một radar) CSI đạt 0,4497, so với DiffCast 0,3628; nhanh hơn diffusion 12 lần. Có code.
- **MAG-Net** (2026): đầu ra hai nhánh (regression + phân lớp vượt ngưỡng), ghép thêm ảnh vệ tinh qua cross-attention. Có kiểm định bootstrap đàng hoàng.
- **exPreCast-ENS** (2026): một model residual diffusion nhỏ (6M tham số) gắn lên backbone 3D Swin dùng FACL. Trên dữ liệu Hàn Quốc (KMA), CSI ≥10 mm/h ở +60 phút tăng từ 0,162 lên 0,280.
- **PixelFlowCast, FREUD**: flow matching thực hiện thẳng trên pixel hoặc trên không gian latent.
- **MambaRain, StormDiT, Nowcast3D**: không có code đầy đủ, hoặc quá lớn so với 3060.

## 3. Các hướng kiến trúc và đánh giá

| Hướng | Mưa to ≥10 mm/h | Độ nét | Chi phí trên 3060 | Độ mới cho luận văn | Rủi ro |
|---|---|---|---|---|---|
| **A. Prior vật lý + residual flow matching** | Cao (pooled), trung bình (pixel) | Cao | Trung bình – cao | **Cao** | Trung bình – cao |
| **B. Backbone deterministic + spectral/balanced loss + đầu ra hai nhánh** | Trung bình – cao | Trung bình | **Thấp** | Trung bình | **Thấp** |
| **C. Ghép thêm Doppler velocity (+ Himawari)** | Trung bình (nhắm vào khởi phát đối lưu) | — | Trung bình (chủ yếu tốn công xử lý dữ liệu) | **Cao** | Trung bình |
| D. Pretrain → fine-tune | Trung bình | — | Thấp – trung bình | Trung bình | Thấp |
| E. Latent diffusion/DiT cỡ lớn; Mamba làm điểm mới chính | Chưa rõ | Cao | Không khả thi | Thấp | Cao |

**Thứ tự mình đề xuất: làm B trước, rồi A, rồi C; D dùng như một trục thí nghiệm.** Mỗi bước sinh ra một hàng ablation cho luận văn.

**B — mốc đầu tiên, rủi ro thấp.**
- Thêm prior evolution kiểu NowcastNet: dự đoán motion field + thành phần tăng/giảm cường độ, rồi advect bằng semi-Lagrangian khả vi. Mạng dự đoán motion có thể kế thừa từ U-Net+Transformer cũ.
- Backbone: SimVP-v2 hoặc Earthformer bản nhẹ.
- Loss: weighted L1 theo kiểu NowcastNet với `w = min(24, 1+x)`, cộng thêm FACL hoặc PCPSD.
- Thêm nhánh phân lớp xác suất vượt các ngưỡng 5/10/20 mm/h (Dice + BCE).
- Inference dưới 1 giây. Điểm yếu: không có ensemble, và chi tiết nhỏ vẫn kém generative (SDIR tự thừa nhận).

**A — model chính của luận văn.**
- Lấy B làm stage 1. Thêm một head flow matching nhỏ (5–20M tham số, 4–10 bước lấy mẫu) để sinh phần residual.
- Head này nhận prior và các khung quá khứ làm điều kiện (condition), thay vì chỉ cộng residual vào. PG-FMM và exPreCast cho thấy điều kiện theo khung quá khứ là quan trọng.
- Nên làm trên pixel hoặc patch thay vì latent: autoencoder của CasCast mất thông tin chính ở cường độ cao ✓.
- Fine-tune chung cả hai stage và vẫn giữ loss deterministic. Theo ablation của DiffCast, train chung tốt hơn đóng băng backbone, và bỏ MSE thì CSI tụt xuống dưới SimVP.
- Sinh ensemble 8–16 thành viên, tính CRPS, và gộp các thành viên bằng probability-matched mean.
- Điểm mới: chưa có bài nào làm flow matching có điều kiện vật lý trên radar đơn ở vùng nhiệt đới, lại train được trên GPU 12 GB.
- Rủi ro:
  - Ensemble dễ thiếu độ phân tán (under-dispersive).
  - Lợi ích có thể biến mất ở ngưỡng cao trên lưới 1 km (như exPreCast trên MeteoNet).
  - Train stage 2 tốn kém; nếu cần, train trên L4 cloud như dự án cũ.

**C — đóng góp riêng cho vùng nhiệt đới.**
- Chỉ dùng velocity của CD2 vì CD1 có Nyquist 4 m/s. Tính các đặc trưng xấp xỉ divergence/vorticity từ Vr.
- Bài về radar Mumbai (khí hậu gió mùa) có dùng các đặc trưng này nhưng **chưa bao giờ ablate** so với chỉ dùng reflectivity. Đây là khoảng trống bạn có thể lấp.
- Himawari-8/9 (kênh hơi nước, kênh IR cửa sổ, hiệu split-window): MAG-Net thu được +0,021 CSI ở 40 dBZ (khoảng tin cậy 95%: 0,018–0,024). Mức tăng lớn nhất ở giai đoạn khởi phát đối lưu, nhưng họ nói không có bằng chứng lợi ích này chuyển được sang vùng khác.

**D — trục thí nghiệm:** vẽ đường cong hiệu quả dữ liệu (fine-tune với 10/25/50/100% dữ liệu Nhà Bè), và thử chạy zero-shot model của bạn trên tập test MRMS.

**E — không khuyến nghị:**
- StormDiT có 2 tỷ tham số, train trên 8×A100.
- Với MambaRain, mức tăng lớn nhất trong ablation đến từ spectral loss chứ không phải Mamba. Hơn nữa, công thức loss như họ in ra thì theo định lý Parseval chỉ là MSE nhân hằng số.

## 4. Kế hoạch thí nghiệm

0. **Sửa dữ liệu trước khi train:**
   - Tạo clutter map từ các tháng khô (tháng 01/2022 có 252 khung ≥45 dBZ dù không mưa).
   - Tạo mask che sector bị chắn ở góc 0,5° và vùng ngoài tầm quét; dùng mask này cho cả loss lẫn metric.
   - Lấy mẫu train ưu tiên mưa to (importance sampling như DGMR/NowcastNet), vì vùng ≥35 dBZ chỉ chiếm 0,64% diện tích trong các khung có mưa.
1. **Baseline:**
   - Persistence, LK, S-PROG, STEPS.
   - NowcastNet zero-shot ở lưới 1 km và ở lưới 2 km (256², phủ 512 km, khớp với thang đo lúc train). Đây là thí nghiệm rẻ; ý chạy ở 2 km là suy luận của mình.
   - NowcastNet fine-tune.
   - Model cũ train lại.
   - SimVP-v2 hoặc Earthformer.
   - STLDM.
2. **Hướng B**, kèm ablation loss: MSE / balanced / FACL / PCPSD / thêm nhánh phân lớp.
3. **Hướng A**, kèm ablation: có/không prior, conditioning hay cộng residual, số bước lấy mẫu, pixel hay latent, số thành viên ensemble.
4. **Hướng C**: thêm velocity, rồi thêm vệ tinh. Đánh giá riêng theo các giai đoạn vòng đời cơn mưa (khởi phát / phát triển / tan).
5. **Kiểm tra tổng quát hóa**: đường cong hiệu quả dữ liệu, chạy ≥3 seed, và test chéo trên MRMS.

**Mẹo để vừa 12 GB:** train trên crop 256² (giống NowcastNet) và inference ở 512²; dùng bf16 (RTX 3060 hỗ trợ), gradient checkpointing, batch 2–4 kèm gradient accumulation.

## 5. Giao thức đánh giá

- **Chia dữ liệu:**
  - Giữ tập test của model cũ (tháng 05–06/2023, có thể thêm 04/2023) để so sánh trực tiếp với model cũ.
  - Val nên là các tuần trong mùa mưa, ví dụ ngày đầu mỗi tháng theo kiểu DGMR. Val cũ (12/2022–03/2023) rơi vào mùa khô, gần như không có mưa to.
  - Chừa khoảng đệm 1 ngày giữa các tập. Lý do: 14 nghìn event chồng lấn nhau, thực chất chỉ có khoảng 1,5 nghìn cửa sổ độc lập.
- **Metric** (theo từng lead time 10–180 phút; cộng dồn contingency count trên toàn tập test):
  - CSI, POD, FAR, bias ở các ngưỡng 1/5/10/20/30 mm/h.
  - CSI pooled (max-pool 4 và 16 km).
  - FSS ở các thang 1–20 km.
  - Phổ công suất trung bình theo bán kính (RAPSD) để đo độ nét. DGMR chỉ ra rằng U-Net đạt CSI cao nhờ làm mờ.
  - Với ensemble: CRPS, rank histogram, tỉ lệ spread/skill.
  - MSE chỉ là metric phụ: trên HKO-7, MSE gần như không tương quan với CSI mưa to (Kendall τ ≈ −0,07 ở ≥10 mm/h).
- **Ý nghĩa thống kê:** dùng paired bootstrap, lấy mẫu lại theo cả ngày hoặc cả event (10.000 lần, khoảng tin cậy 95%), như MAG-Net và DGMR.
- **Hiệu năng:** báo số tham số, bộ nhớ GPU, thời gian train và thời gian inference cho mỗi thành viên ensemble trên 3060. Để tham chiếu, NowcastNet chạy khoảng 1,1 s/event trên máy này.
- **Benchmark công khai:**
  - Tập test MRMS có sẵn trên máy (bỏ 500 event hỏng) dùng để kiểm chứng bản NowcastNet rewrite và làm test chéo vùng.
  - Nếu muốn có số liệu trên SEVIR hoặc HKO-7 để so ngoài, cần thêm dung lượng đĩa: máy chỉ còn 60 GB trống.

## Nguồn chính
- NowcastNet: https://www.nature.com/articles/s41586-023-06184-4
- DGMR: https://arxiv.org/abs/2104.00954
- Earthformer: https://arxiv.org/abs/2207.05833
- PreDiff: https://arxiv.org/abs/2307.10422
- CasCast: https://arxiv.org/abs/2402.04290
- DiffCast: https://arxiv.org/abs/2312.06734
- STLDM: https://arxiv.org/abs/2512.21118 (repo: github.com/sqfoo/stldm_official)
- FlowCast: https://arxiv.org/abs/2511.09731 (repo: github.com/b-rbmp/FlowCast)
- FREUD: https://arxiv.org/abs/2605.31204
- PG-FMM: https://arxiv.org/abs/2609.37487
- PixelFlowCast: https://arxiv.org/abs/2605.10046
- SDIR: https://arxiv.org/abs/2606.02661
- exPreCast-ENS: https://arxiv.org/abs/2608.30205
- MAG-Net: https://arxiv.org/abs/2604.02818
- MambaRain: https://arxiv.org/abs/2605.14606
- StormDiT: https://arxiv.org/abs/2601.20342
- Nowcast3D: https://arxiv.org/abs/2511.04659
- FACL (NeurIPS 2024): github.com/argenycw/FACL
- HKO-7: https://arxiv.org/abs/1706.03458
- RainNet: https://gmd.copernicus.org/articles/13/2631/2020/
- pysteps: https://gmd.copernicus.org/articles/12/4185/2019/
- Radar Mumbai (gió mùa): https://arxiv.org/abs/2607.16080
- LightningCast sang Brazil: https://doi.org/10.1002/met.70174

Toàn bộ nhận định đã trích (kèm trích dẫn nguyên văn và kết quả kiểm chứng) nằm trong file `/tmp/claude-1000/-home-tun-ecaep-nowcastnet-rewritten/a0749cfe-ce99-4ba0-bef8-8529a1f60202/scratchpad/digest.txt`. Nếu cần gửi thầy/cô hướng dẫn, mình có thể đăng báo cáo này thành một trang web riêng.
