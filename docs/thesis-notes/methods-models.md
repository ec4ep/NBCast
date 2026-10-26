# Nháp chương Phương pháp — Các model và cách huấn luyện

> Nháp để chép vào luận văn. Nguồn: SPEC §7–§8, §11; ADR-0004, ADR-0005 (kèm phần bổ sung 26/10); DECISIONS D-04…D-07,
> D-20…D-22, D-27, D-32…D-35; code `nhabe/models/`, `nhabe/train/`. Trích dẫn có dấu [kiểm] cần đối chiếu bản gốc.
> Số tham số lấy từ code (đếm thật); số kết quả không có ở đây.

## 1. Bài toán

Từ 9 khung mưa quá khứ (80 phút, mỗi khung 10 phút, lưới 512 × 512 km, 1 km/pixel), dự báo 20 khung tiếp theo (+10 … +200 phút). Mưa tính bằng mm/h; pixel không có dữ liệu được đặt 0 ở đầu vào. Các model học được làm việc trong không gian `T(R) = log(1 + R)`.

## 2. Đối chứng

- **Persistence:** lặp lại khung cuối.
- **pysteps 1.18** (Pulkkinen et al., 2019 [kiểm]): Lucas–Kanade + ngoại suy semi-Lagrangian (LK); S-PROG (Seed, 2003 [kiểm]); STEPS (Bowler et al., 2006 [kiểm]). Cấu hình theo ví dụ chính thức, chọn trên val trong lưới nhỏ (§6 chương đánh giá). STEPS là ensemble, chấm trên `*_indep` vì chi phí CPU. Với ca gần như khô, pysteps không ước lượng được chuyển động; adapter trả dự báo 0, và số ca như vậy được báo.
- **NowcastNet** (Zhang et al., 2023, Nature [kiểm]): weights công bố (huấn luyện trên MRMS, Mỹ), chạy zero-shot ở 1 km và 2 km. Ngoài ra fine-tune trên dữ liệu Nhà Bè theo Methods của bài báo: bước 1 chỉ mạng evolution với `J_evo`; bước 2 GAN với `J_gen = 6·J_adv + 20·J_pool`, discriminator thời gian train từ đầu. Mạng evolution giữ chuẩn hoá (BN/SN) ở chế độ eval khi fine-tune.
- **SimVP-v2** (Tan et al., 2023 [kiểm]), cũng là hàng B0 bên dưới.
- **STLDM** (repo chính thức, ghim commit `49b2348`): latent diffusion. Nếu không vừa 12 GB ở 256² thì train ở crop 128²; mọi sai khác giao thức được ghi trong bảng.

## 3. Model đề xuất B (deterministic)

**Kiến trúc.**
- **Prior vật lý E:** mạng evolution của NowcastNet, khởi tạo từ weights MRMS. Từ 9 khung vào, E sinh 20 trường cường độ và 20 × 2 trường chuyển động. Khung cuối được dịch chuyển từng bước theo các trường đó để được `x_evo`: khi huấn luyện dùng nội suy bilinear (khả vi), khi chấm dùng nearest, đúng như trường "evolved" của NowcastNet.
- **Mạng phần dư R:** SimVP-v2 (gSTA, vendored từ OpenSTL, Apache-2.0) nhận `[T(x), T(x_evo)]` như 29 khung một kênh và dự báo phần dư Δ trong không gian T. Kết quả: `ŷ = max(T⁻¹(T(x_evo) + Δ), 0)`.
- **Các điều chỉnh so với SimVP-v2 gốc:**
  - xuất 20 khung một lần (9 → 20); skip của decoder lấy từ khung vào cuối;
  - một conv 1 × 1 chiếu 29 khung đã mã hoá về 9 trước translator, nên translator giữ đúng kích thước của B0 (16,7 M tham số). Không có lớp chiếu này, translator lên 79,5 M và hàng B3 sẽ vừa thêm prior vừa thêm dung lượng;
  - B3 có 27,1 M tham số: SimVP 17,2 M, E 8,9 M, lớp chiếu 1,1 M.
- **Nhánh vượt ngưỡng H (B4):** một conv 1 × 1 dùng chung cho mọi lead, trên đặc trưng decoder cuối, cho xác suất vượt 5/10/20 mm/h. Trường mưa `ŷ` mới là thứ được chấm; xác suất là sản phẩm phụ, được chấm bằng Brier và reliability (D-34).

**Hàm mất mát** (chỉ trên `loss_mask`):
- **L1 có trọng số:** `Σ w(y)·|ŷ − y|`, với `w(y) = min(24, 1 + y)` (mm/h). Trọng số lấy từ truth, không từ dự báo, nên mưa to được ưu tiên mà model không thể "tự giảm trọng số" cho mình.
- **PCPSD** (SDIR, arXiv 2606.02661 [kiểm tác giả và năm]): khoảng cách log-phổ bán kính có trọng số, cộng thêm với hệ số λ_spec = 0,001 (không phải 0,01 như SDIR: đo trên dữ liệu thật, với dự báo đã mờ gradient của 0,01·PCPSD gấp ~5 lần gradient của L1, tức PCPSD sẽ lấn át). Dùng bản trong code của SDIR, bỏ phần curriculum; phổ tính sau khi nhân mask, bỏ mẫu mà truth khô hoàn toàn.
- **`λ_evo · J_evo`** (λ_evo = 0,1): giữ cho E vẫn là một prior chuyển động hợp lý.
- **`λ_cls · (BCE + Dice)`** cho nhánh vượt ngưỡng (λ_cls = 0,1).

Các λ là điểm khởi đầu; được chọn trên val trong ngân sách tối đa 4 cấu hình (ADR-0004).

**Bảng ablation** (mỗi hàng thêm đúng một thứ so với hàng trên, và được so cặp với chính hàng đó):

| Hàng | Thêm | So với |
|---|---|---|
| B0 | SimVP-v2, MSE trong không gian T | — |
| B1 | L1 có trọng số | B0 |
| B2 | B1 + PCPSD | B1 |
| B3 | hàng tốt hơn trong {B1, B2} theo P trên val + prior E | hàng đó |
| B4 = **B** | + nhánh vượt ngưỡng | B3 |

Ghi chú cho phần kết quả: P của B0 bằng 0 ở mọi checkpoint. Đây là hành vi thật của MSE trong không gian log: dự báo bị làm mờ và không đạt 10 mm/h từ +60 phút. Đã kiểm tra rằng đây không phải lỗi: trên crop huấn luyện, MSE của B0 thấp hơn hẳn cả dự báo 0 lẫn persistence ở mọi lead. B0 được đọc qua CSI ≥ 1 mm/h và bias.

## 4. Model đề xuất A (ensemble)

- **Kiến trúc:** B cộng một head sinh G (U-Net nhỏ trên pixel, khoảng 13 M tham số).
- **Mục tiêu học:** G học phần dư `r = T(y) − T(ŷ_B)` bằng conditional flow matching với đường thẳng: `z_t = (1 − t)·ε + t·r`, đích vận tốc `r − ε` (Lipman et al., 2023 [kiểm]).
- **Điều kiện:** `c = [T(x), T(ŷ_B), T(x_evo)]`.
- **Lấy mẫu:** Euler K = 8 bước, M = 8 thành viên, `ŷ_m = max(T⁻¹(T(ŷ_B) + r_m), 0)`. Nhiễu của thành viên m chỉ phụ thuộc (seed của ca, m), nên tập M = 4 nằm trong M = 8.
- **Huấn luyện:** G với B đóng băng, rồi fine-tune chung `L_B + λ_fm·L_FM`; giữ loss deterministic như ablation của DiffCast [kiểm].
- **Biến thể:** A-noprior (bỏ `T(x_evo)` khỏi c); suy luận với K ∈ {1, 4, 16} và M ∈ {4, 16}.
- **Lý do chọn flow matching trên pixel** thay vì latent: autoencoder làm mất thông tin ở cường độ cao, đúng vùng luận văn quan tâm (ADR-0005).

## 5. Hướng C: thêm vận tốc Doppler

- **Đầu vào thêm:** model chính (A, hoặc B nếu A chưa đạt tiêu chí S5) nhận thêm 13 kênh từ radial velocity CD2 của 3 khung vào cuối:
  - `sin(π·v/Vn)` và `cos(π·v/Vn)`;
  - đạo hàm theo bán kính và theo phương vị (xấp xỉ hội tụ và xoáy);
  - một kênh vùng phủ 120 km.
- **Velocity chưa khử gấp:** Vn = 31,6 m/s (2020) và 15,8 m/s (2021–2023). Cặp sin/cos liên tục qua chỗ gấp và cùng thang cho cả hai giai đoạn.
- **Chỗ đưa vào:** các kênh đặt ở **đầu** input SimVP, vì skip của decoder lấy từ khung cuối. Nếu model chính là A thì cũng đưa vào điều kiện của head.
- **So sánh công bằng:** C và C-base cùng khởi tạo từ model chính đã train (trọng số mới bằng 0, nên lúc bắt đầu C cho đúng output của C-base), train tiếp cùng số bước, cùng lịch lr, trên cùng tập ca có velocity. Hai bên chỉ khác 13 kênh.

## 6. Trục D: pretrain hay train từ đầu

B4 với E khởi tạo từ weights MRMS, so với E khởi tạo ngẫu nhiên. Cả hai train trên cùng 25 % số ngày train (chọn ngẫu nhiên, seed 0), trần 6 GPU-giờ mỗi run. Điểm "100 % dữ liệu + pretrain" chính là B.

## 7. Huấn luyện chung (D-20)

- **Vòng train và tối ưu hoá:** một vòng train dùng chung cho mọi model học được. AdamW (lr 1e-3 cho SimVP, weight decay 0,05; mạng evolution đã pretrain học ở 1/10 lr, không weight decay); bf16; clip gradient 1,0; crop 256² với batch 2 (đo VRAM: B0 đỉnh 9,6 GB trên 12 GB).
- **Lấy mẫu crop:** importance sampling theo DGMR (Ravuri et al., 2021 [kiểm]), tính trước trên mọi cửa sổ train.
- **Lịch lr:** warmup 500 bước rồi cosine về 0, theo tiến độ lớn hơn trong hai tiến độ (số bước, hoặc thời gian đã dùng trên trần giờ). Nhờ vậy run bị trần giờ cắt trước vẫn được anneal, công bằng giữa các model có tốc độ khác nhau.
- **Ngân sách (D-27):** trần 12 GPU-giờ mỗi run chính, 6 giờ mỗi run trục D, như nhau cho mọi model. Trần tính cộng dồn qua các lần chạy lại; trong đó dành sẵn thời gian cho bước chọn checkpoint trên toàn val.
- **Theo dõi:** P trên `val_indep` theo chu kỳ cố định. Checkpoint cuối chọn theo §6 của chương đánh giá.
- **Seed:** 3 seed cho B và A; các hàng ablation khác 1 seed (ghi là hạn chế).
- **Phần cứng:** một RTX 3060 12 GB, chạy liên tục qua một hàng đợi; không dùng cloud (D-26).
