# Phương pháp — Dữ liệu (nháp)

> Nháp cho chương Phương pháp, phần dữ liệu. Mỗi con số ghi nguồn trong ngoặc vuông: mã quyết định (D-xx trong
> `DECISIONS-nhabe-nowcast.md`), mục SPEC (`docs/specs/SPEC-nhabe-nowcast.md`) hoặc file artefact trong `meta/`.
> Phần đánh giá và phần mô hình: `methods-eval.md`, `methods-models.md`.

## 1. Radar Nhà Bè và các sản phẩm

- Nguồn: radar thời tiết Nhà Bè (TP.HCM), hệ thống IRIS, lưu thành 30 tệp nén `.rar`.
  - Tháng 07/2020: dữ liệu khối thô (RAW volume).
  - Từ 02/2021 tới 06/2023: các sản phẩm (product) đã dựng sẵn, gồm PPI, CAPPI và cực đại cột (column maximum, cmax). [memory dữ liệu, `tools/README.md`]
- Hai cấu hình quét được dùng:
  - **CD1**: tầm xa, cho phản hồi vô tuyến (reflectivity). Vận tốc Nyquist 4 m/s nên không dùng được cho vận tốc. [D-06]
  - **CD2**: Doppler, bán kính khoảng 120 km. [D-06, SPEC §0]
- Chuyển đổi bằng `tools/radar_prep.py`:
  - lưới chiếu đẳng cự phương vị (azimuthal equidistant) tâm radar, 512 × 512 ô, mỗi ô 1 km, hàng 0 ở phía bắc [`grid.json`];
  - mỗi khung 10 phút (slot UTC);
  - lọc nhiễu vô tuyến dạng tia (radial interference: RLAN và các nguồn phát khác), nhiều nhất vào 05–06/2021;
  - đổi dBZ sang cường độ mưa theo Marshall–Palmer Z = 200 R^1,6, kẹp trong 15–55 dBZ (≈ 0,32–100 mm/h). [grid.json, SPEC §3.1, D-10]
- **Luồng dùng chung `NHB_CD1_hyb` (hybrid scan)** [D-13]:
  - PPI góc ngẩng 0,5° ở nơi có phủ; khu vực bị che chắn (blocked sector) được lấp bằng cmax.
    Khu vực này là tây nam năm 2020, tây bắc từ 2021, chiếm khoảng 14% diện tích. [ADR-0001, ablation 26/10]
  - Tổng cộng 125.199 khung. Trong đó 120.506 khung có phần lấp bằng cmax, còn 4.693 khung không có cmax nên khu vực che chắn để trống. [D-13]
  - Luồng này dùng làm input và truth cho mọi mô hình, baseline và metric.
  - Chọn hybrid thay cho cmax vì hybrid gần mưa mặt đất hơn. Ablation trên 80 sự kiện: CSI tương đương cmax nhưng bias thấp hơn (1,24 so với 1,53 ở ngưỡng ≥1 mm/h, +60 phút). [D-13]

## 2. Mã hóa khung và đơn vị

- Khung lưu dạng PNG `uint16`: `png = round((R + 3) · 10)`, với `png = 0` nghĩa là không có phủ (no coverage).
  Giải mã: R = max(png/10 − 3, 0) mm/h, và `png = 0` → NaN. [SPEC §3.1, `nhabe/data/codec.py`]
- Mọi giá trị hợp lệ đi qua mã hóa rồi giải mã đều giữ nguyên; sai số giải mã của R tối đa 0,05 mm/h. [CONSTRAINTS C1, `tests/test_codec.py`]
- Truth là bội số của 0,1 mm/h, nên mọi ngưỡng đều so bằng **≥**. [SPEC §5.2]
- Giữa các module, đơn vị luôn là mm/h, NaN là "không có dữ liệu". Mỗi mô hình tự chuẩn hóa trong adapter của nó. [SPEC §6]
  - NowcastNet: mm/h kẹp 0–128.
  - SimVP/B/A/C: T(R) = log1p(R).
  - pysteps: dB.
  - STLDM: log1p(R)/log1p(128) ∈ [0, 1].

## 3. Clutter và mặt nạ (mask)

**Bản đồ clutter tĩnh** [D-33, SPEC §3.4, `meta/clutter/clutter.json`]:
- Tính trên 93.759 khung thuộc ngày train.
- Một pixel là clutter khi tần suất có echo ≥ 20 dBZ:
  - bất thường so với lân cận: ≥ 3 lần trung vị trong cửa sổ 15 km, và ≥ 10%;
  - đồng thời ổn định: độ lệch chuẩn dBZ khi có echo ≤ 5,53 dBZ. Ngưỡng này bằng trung vị của các pixel không bị nghi.
- Có 13 ứng viên; **7 pixel** đạt cả hai điều kiện, đều cách radar 1,6–4,5 km.
- Kiểm tra trên 5.185 cặp khung val khô (t và t+60 phút, cov20 < 0,5%): bản đồ loại 8,5% số "hit" giả của persistence.
- Còn 5 pixel clutter yếu cách radar 5–14 km về phía nam, tỉ lệ hit 5–13%. Ghi vào phần hạn chế.

**Các mask** [SPEC §3.2, ADR-0001, D-33]:

| Mask | Định nghĩa | Dùng cho |
|---|---|---|
| `cover[t]` | `png_hyb > 0` | input, loss, chấm |
| `filled[t]` | `png_ppi == 0 & png_hyb > 0` (khu vực lấp bằng cmax, đọc cao) | loại khỏi loss và chấm; input giữ nguyên |
| `clutter` | 7 pixel tĩnh | NaN ở input và target |
| `region` | 384 × 384 km ở tâm (hàng/cột 64:448) | chỉ khi chấm |
| `eval_mask[t]` | `cover & ~filled & ~clutter & region` | mọi metric |
| `loss_mask[t]` | `cover & ~filled & ~clutter` | loss khi train |

Lý do loại khu vực lấp bằng cmax: giá trị ở đó là cực đại cột nên cao hơn mưa mặt đất. Nếu giữ lại, mô hình học theo độ lệch đó sẽ được thưởng sai. [ADR-0001]

**Kiểm tra theo tháng** (chỉ báo cáo, không hiệu chỉnh) [SPEC §3.4, `meta/monthly/NHB_CD1_hyb.json`]:
- Tỉ lệ diện tích ≥35 dBZ / ≥20 dBZ ở 11/2021 (0,032) và 05/2022 (0,060) thấp hơn một nửa so với cùng tháng các năm khác.
- 01/2023 thấp nhất (0,026) nhưng không có tháng 1 nào khác để so.
- Các tháng test 04–06/2023 không bất thường.

## 4. Tập ca (case set) và chia tập

**Định nghĩa ca** [D-28, SPEC §3.3]:
- Mỗi ca là một cửa sổ 29 khung liên tiếp, cách nhau 10 phút (9 khung vào + 20 khung ra). Khung đầu nằm ở phút :00 hoặc :30, nên thời điểm phát dự báo t0 (khung thứ 9) rơi vào :20/:50.
- Mọi khung phải có `valid_frac ≥ 0,5`, và **không có điều kiện nào theo mưa**.
- Tên ca là slot của khung đầu. Ngày bootstrap là ngày UTC của t0. [`nhabe/data/catalog.py`]

**Vì sao không lọc theo mưa:** tập sự kiện cũ (`events.csv`) đòi ≥ 20/29 khung có mưa, tức ≥ 11/20 khung đích. Như vậy là đã chọn ca dựa trên tương lai:
- loại hầu hết ca mưa tan (303 ca test có mưa ở input nhưng tạnh ở ≥ nửa số khung đích) và gần hết ca khởi phát;
- hệ quả là FAR thấp giả và thưởng cho mô hình "giữ mưa". [D-28]

Tập 1.779 ca cũ chỉ giữ làm tập phụ, để nối với số liệu cũ. [`meta/splits/NHB_CD1_hyb.events.json`]

**Chia theo ngày UTC có ngày đệm** [D-14, ADR-0002]:
- Test: 01/04–30/06/2023.
- Val: ngày 1–3 mỗi tháng, từ 07/2020 tới 03/2023 (99 ngày).
- Đệm: 1 ngày trước và sau mỗi khối val, cộng ngày 31/03/2023.
- Train: các ngày còn lại.
- Một ca chỉ thuộc một tập khi mọi khung của nó nằm trọn trong các ngày của tập đó; ca chạm ngày đệm hoặc vắt qua hai tập thì bị bỏ.
- Lý do: các ca chồng nhau (cách nhau 30 phút, dài 280 phút), nên chia ngẫu nhiên theo ca sẽ rò rỉ cùng một trận mưa sang cả train và test.

| Tập | Số ca | Ca độc lập | Nguồn |
|---|---|---|---|
| train | 30.380 | — | [D-28, `meta/splits/NHB_CD1_hyb.json`] |
| val | 3.373 | `val_indep` 353 | [D-28] |
| test | 4.230 | `test_indep` 427 | [D-28] |
| bị bỏ | 2.908 | — | [manifest] |

- `*_indep`: chọn tham lam từ ca sớm nhất, hai ca cách nhau ≥ 290 phút (không dùng chung khung nào). Các tập này dùng cho metric ensemble, RAPSD và STEPS. [SPEC §3.3, D-32]
- Manifest lưu sha256 của `index/NHB_CD1_hyb.csv`; mọi lần đọc split đều kiểm hash này. [CONSTRAINTS C3]
- Hạn chế: test chỉ phủ đầu mùa mưa (04–06/2023). [ADR-0002]

## 5. Lấy mẫu crop khi train (importance sampling)

[SPEC §3.5, `meta/sampler/weights.json`, theo DGMR (Ravuri et al. 2021, Supplement A.1)]
- Mỗi ứng viên gồm một cửa sổ train và một crop 256² có gốc trên lưới bước 32 px, tức 81 gốc mỗi cửa sổ, tổng 2.460.780 ứng viên. Khi đọc, crop được dịch thêm ngẫu nhiên 0–32 px.
- Trọng số: q = q_min + (m/C)·Σ_c (1 − exp(−x_c/s)), với:
  - tổng lấy trên cả 29 khung và các ô hợp lệ (ô bị mask tính 0);
  - C = 29 · 256², s = 1, m = 0,1, q_min = 2·10⁻⁴.
- Trọng số chỉ dùng để bốc mẫu (WeightedRandomSampler), không nhân vào loss.
- Vì tổng gồm cả khung vào lẫn khung ra, ca mưa tan và ca khởi phát vẫn có trọng số đáng kể.
- Kết quả: 30,4% số ứng viên là ô khô nhưng chỉ nhận 2,6% xác suất; 10% ứng viên lớn nhất chiếm 54,6%.
- Val và test không lấy mẫu lại.
- Trục D (D-27): chọn ngẫu nhiên 25% số ngày train (seed 0, các mức lồng nhau), được 164/658 ngày và 7.569 cửa sổ. Trọng số giữ nguyên, không tính lại.

## 6. Vận tốc Doppler CD2 (hướng C)

[D-06, D-19, SPEC §7.6, `nhabe/data/velocity.py`, `meta/splits/NHB_CD1_hyb.velocity.json`]
- Luồng `NHB_CD2_vel` có 93.581 khung: `v = png/100 − 100` m/s, `png = 0` nghĩa là không có echo. Phủ khoảng 120 km.
- **Chưa khử gấp (dealias).** Vận tốc Nyquist:
  - 31,6 m/s cho RAW 07/2020 (4.231 khung);
  - 15,8 m/s cho sản phẩm 08/2021–06/2023 (89.350 khung).
  - Đã kiểm trên toàn bộ index: không khung nào vượt Nyquist.
- Đặc trưng cho mỗi khung trong 3 khung vào cuối:
  - pha (sin, cos)(π·v/Vn): liên tục qua chỗ gấp, cùng thang cho cả hai Nyquist; không có echo → (0, 0);
  - ∂Vr/∂r (phân kỳ/hội tụ) và (1/r)∂Vr/∂φ (xoáy), tính bằng hiệu đã "quấn" về [−Vn, Vn) nên đúng qua chỗ gấp, làm trơn Gaussian σ = 1,5 km.
  - Tổng cộng 4 × 3 = 12 kênh, cộng 1 kênh đĩa phủ 120 km, thành **13 kênh**.
- Tập con có velocity (3 khung vào cuối đều có khung CD2): train 21.884, val 2.343, test 4.229 ca.
- C và C-base train và chấm trên cùng tập con này. [D-39, SPEC §7.6]

## 7. Phân giai đoạn vòng đời (life cycle)

[D-39, SPEC §7.6, `nhabe/eval/lifecycle.py`]
- Diện tích A = tỉ lệ pixel có phủ, không clutter, trong 240 × 240 km ở tâm, có echo ≥ 35 dBZ (≈ 5,6 mm/h).
  - A_in = trung bình 3 khung vào cuối.
  - A_out = trung bình 12 khung ra đầu (+10…+120 phút).
- Phân loại theo thứ tự:
  1. khởi phát (initiation): A_in < 0,05% và A_out ≥ 0,2%;
  2. phát triển (growth): (A_out+ε)/(A_in+ε) ≥ 1,5;
  3. tan (decay): tỉ số ≤ 2/3;
  4. ổn định (steady): còn lại.
- ε = 0,05% giữ các ca gần khô (vài pixel nhấp nháy) không nhảy vào nhóm phát triển hay tan.
- Giai đoạn dùng khung tương lai quan sát được, nên chỉ để phân tầng kết quả; không mô hình nào nhìn thấy nó.

| Giai đoạn | val | val có velocity | val_indep | Nguồn |
|---|---|---|---|---|
| khởi phát | 58 | 32 | 5 | `runs/lifecycle/val.json`, `val_indep.json` |
| phát triển | 532 | 379 | 51 | |
| tan | 484 | 339 | 53 | |
| ổn định | 2.299 | 1.593 | 244 | |

- Vì nhóm khởi phát nhỏ (32 ca có velocity trong 28 ngày), phép so sánh chính của hướng C chạy trên nhóm gộp **khởi phát + phát triển**. Nhóm khởi phát chỉ báo như một hàng thăm dò, kèm khoảng tin cậy nhưng không dùng để kết luận. [D-39]
- Trên test không đếm trước; việc đó thuộc lần chấm test đóng băng. [D-31]

## Hạn chế cần nêu trong luận văn

- Khu vực che chắn được lấp bằng cmax: ở đây input đọc cao, và vùng này bị loại khỏi chấm.
- Còn sót clutter yếu ở phía nam, cách radar 5–14 km.
- Velocity chưa được khử gấp.
- Hiệu chuẩn có thể lệch ở 11/2021 và 05/2022.
- Test chỉ gồm 04–06/2023, đầu mùa mưa.
- Truth chính là sản phẩm radar (hybrid), không phải trạm đo mưa mặt đất.
