# SPEC — nhabe-nowcast

**Đề tài:** Short-term rainfall forecasting based on radar imagery (radar Nhà Bè) — D-18
**Trạng thái:** Đã duyệt (cổng P1, 2026-10-26; D-13…D-36) · **Hạn cứng 26/11/2026** (D-23), phạm vi "gọn vừa" (D-27)
**Thứ tự ưu tiên khi mâu thuẫn:** `DECISIONS-nhabe-nowcast.md` > SPEC này > `CONSTRAINTS.md` > ADR > HANDOFF > RESEARCH

## 0. Giả định (sửa ngay nếu sai)

1. 26/11/2026 là hạn nộp quyển: mọi số liệu đưa vào luận văn được đóng băng trước 20/11.
2. Cloud chưa xác nhận (D-16). Kế hoạch GPU ở §11 có nhánh "có cloud" và "không cloud".
3. Máy GPU chạy được 24/7 khi không ai dùng GPU (D-16), trừ lúc người dùng desktop cần.
4. Dữ liệu `data/nhabe` hiện có (frames, index, events) là cố định; không chạy lại `radar_prep` trên toàn bộ dữ liệu.
5. Velocity (hướng C) chỉ có ở `NHB_CD2_vel`: 07/2020 (RAW) và 08/2021 → 06/2023, trong bán kính 120 km.

## 1. Mục tiêu, người dùng, tiêu chí thành công

**Mục tiêu.** Xây model dự báo mưa 0–3 giờ từ ảnh radar Nhà Bè, chính xác hơn với mưa to (≥10 mm/h) ở lead 70–180 phút và sắc nét hơn, chạy trên một RTX 3060 12 GB. So sánh **công bằng** với 8 đối chứng theo đúng một giao thức (D-10, D-25). Thứ tự phát triển B → A → C, trục D (D-03…D-07).

**Người dùng.** Tác giả luận văn và hội đồng bảo vệ: mọi con số phải tái lập được từ code đã commit (D-17), có khoảng tin cậy.

**Tiêu chí thành công (kiểm được).**

| Mã | Điều kiện | Cách kiểm |
|---|---|---|
| S1 | Harness chấm chạy hết `test_cases` (4.230 ca) cho mọi model, ra JSON theo §5.6 | `nhabe eval` + test tích hợp |
| S2 | Adapter persistence cho điểm khớp tuyệt đối với persistence tính trực tiếp | test `test_persistence_matches_direct` |
| S3 | Mọi model đã train ≥ persistence ở +10 phút (CSI ≥1 mm/h); bias ở 1 mm/h trong [0,7; 1,5] | bảng sanity trong `docs/results/M*.md` |
| S4 (chính) | B và A: chỉ số chính `P` (CSI ≥10 mm/h, trung bình lead +70…+180, D-15) **và** `P_QM` (sau khớp phân vị) cao hơn từng đối chứng, CI 95% của hiệu (block bootstrap vòng theo ngày, D-29/D-40) không chứa 0 — hoặc ghi rõ đối chứng nào chưa thắng | bảng chính + `bootstrap.json` |
| S5 | A hơn B về pooled CSI / RAPSD / CRPS mà bias ở 1 và 10 mm/h không xa 1 hơn B; rank histogram không lệch nặng | bảng M3 |
| S6 | C: ablation có/không velocity, tách theo giai đoạn khởi phát / phát triển / tan (§7.6) | bảng M4 |
| S7 | D: ở mức 25% dữ liệu train, so pretrain với train từ đầu (D-27) | bảng + JSON |
| S8 | Mỗi model có số tham số, VRAM đỉnh, giây/dự báo (batch 1, RTX 3060) | `speed.json` |

**Ngoài phạm vi (non-goals).** Himawari (D-19); Earthformer, FlowCast (D-22); model cũ của nhóm (D-25); MRMS/SEVIR/HKO-7 (D-01, D-02); Z-R khác Marshall–Palmer (Q-09, để sau); hiệu chỉnh radar bằng vũ lượng kế; sửa `~/Documents/ecaep/datn` (D-12).

## 2. Bản đồ module (capability map)

| Module id | Trách nhiệm | Phụ thuộc |
|---|---|---|
| `data` | Giải mã PNG, mask, clutter map, split manifest, sampler, dataset train/eval | — |
| `eval` | Chấm cộng dồn (contingency, pooled, FSS, RAPSD, CRPS, rank hist), bootstrap, đo tốc độ | `data` |
| `forecasters` | Interface `Forecaster` (§6) + adapter từng model | `data` |
| `classic` | persistence, LK, S-PROG, STEPS (pysteps) | `forecasters` |
| `train` | Vòng train chung, log JSONL, checkpoint, chọn checkpoint trên val | `data` |
| `nowcastnet` | Zero-shot 1 km / 2 km; fine-tune bước 1 (evolution) và bước 2 (GAN) | `forecasters`, `train` |
| `simvp` | SimVP-v2 (= B0) | `train` |
| `model-b` | B = prior evolution + SimVP-v2 + loss + nhánh vượt ngưỡng | `simvp`, `nowcastnet` (evolution) |
| `model-a` | A = B + head residual flow matching | `model-b` |
| `model-c` | C = model chính + velocity CD2 | `model-a` (hoặc `model-b`), `data` |
| `stldm` | STLDM bằng trainer gốc + adapter | `forecasters`, `data` |
| `axis-d` | Đường cong dữ liệu, pretrain → fine-tune | `model-b` |
| `ops` | Script đồng bộ, stamp phiên bản, chạy nền | — |

Thứ tự build: `data` → `eval` + `forecasters` + `classic` + NowcastNet zero-shot (**M0**) → `train` → `simvp` → `model-b` (**M2**) ∥ `nowcastnet` fine-tune (**M1**) ∥ `stldm` (cloud) → `model-a` (**M3**) → `model-c` (**M4**) ∥ `axis-d`.

## 3. Data contract (module `data`)

### 3.1 Nguồn và giải mã
- Luồng duy nhất cho mưa: `NHB_CD1_hyb` (D-13), trên máy GPU tại `~/nowcastnet-rewritten/data/nhabe/` (chỉ đọc, D-17). Lưới 512², 1 km, AEQD tâm radar, hàng 0 = bắc (`grid.json`).
- Giải mã: `R = max(png/10 − 3, 0)` mm/h; `png == 0` → `NaN` (không phủ). Khung đã bị kẹp 15–55 dBZ (≈0,32–100 mm/h, `radar_prep.py` ~L137).
- Khung quan sát và file dự báo dùng **hai codec khác nhau** (§4); không bao giờ giải mã file dự báo bằng codec của khung quan sát.
- Một **ca** = thời điểm phát dự báo t0 (khung vào thứ 9) cùng 29 khung liên tiếp 10 phút (9 vào + 20 ra), dựng từ `index/NHB_CD1_hyb.csv` (§3.3); tên ca = slot của khung đầu, giống `events.csv`. `events/NHB_CD1_hyb/events.csv` chỉ còn là tập phụ.

### 3.2 Mask
| Mask | Định nghĩa | Dùng cho |
|---|---|---|
| `cover[t]` | `png_hyb[t] > 0` | input, loss, chấm |
| `filled[t]` | `png_ppi[t] == 0 & png_hyb[t] > 0` (vùng bị chắn được lấp bằng cmax, đọc cao). Khung hyb chỉ được tạo ở slot có PPI, nên `png_ppi` luôn tồn tại — harness assert điều này | **loại khỏi loss và chấm**; input giữ nguyên cho **mọi** model |
| `clutter` | Mask tĩnh: pixel có tần suất echo ≥20 dBZ trên khung của **tập train** cao bất thường so với lân cận và ổn định theo thời gian (§3.4) | đặt `NaN` ở input và target (pysteps nhận masked array); loại khỏi chấm |
| `region` | 384 × 384 km ở tâm (hàng/cột 64:448) | chỉ khi chấm |
| `eval_mask[t]` | `cover & ~filled & ~clutter & region` | mọi metric |
| `loss_mask[t]` | `cover & ~filled & ~clutter` | loss khi train |

### 3.3 Split (D-14)
- Theo ngày UTC (D-14). Test = 01/04–30/06/2023; val = ngày 1–3 mỗi tháng 07/2020 → 03/2023; đệm 1 ngày quanh mỗi khối val và ngày 31/03/2023; train = phần còn lại. Ca thuộc một tập khi cả 29 khung nằm trọn trong các ngày của tập đó, ngược lại bị bỏ.
- **Tập ca không nhìn tương lai (D-28):** mọi cửa sổ có **khung đầu** theo bước 30 phút (:00/:30, giống `events.csv`, nên t0 rơi vào :20/:50) đủ 29 khung, mỗi khung `valid_frac ≥ 0,5`, **không** có điều kiện theo mưa. Đếm được: `test_cases` 4.230 · `val_cases` 3.373 · cửa sổ train 30.380. Lý do: `events.csv` đòi ≥20/29 khung có mưa (tức ≥11/20 khung đích), nên loại ca mưa tan (303 ca test có mưa ở input nhưng tạnh ở ≥ nửa khung đích) và gần hết ca khởi phát; chấm trên đó làm FAR thấp giả và thưởng model "giữ mưa".
- `test_events` (1.779 ca của `events.csv`) chỉ là tập phụ để nối với số liệu cũ.
- Manifest cố định `meta/splits/NHB_CD1_hyb.json` (commit): danh sách ca mỗi tập, ca bị bỏ, quy tắc, sha256 của `index/NHB_CD1_hyb.csv` và `events.csv`.
- Tập con không chồng nhau `test_indep`, `val_indep`: chọn tham lam từ ca sớm nhất, hai ca cách nhau ≥ 290 phút. Trên tập ca mới: `test_indep` 427 · `val_indep` 353 (theo `events.csv` là 198 và 141). Dùng cho metric ensemble và RAPSD.
- Mỗi ca gán vào **ngày UTC của t0** để bootstrap.

### 3.4 Clutter map và kiểm tra theo tháng (bước 0 của M0)
- Clutter map chỉ từ khung thuộc ngày train. Pixel là clutter khi tần suất echo ≥20 dBZ cao bất thường (≥ 3 lần trung vị trong cửa sổ 15 km quanh nó **và** ≥ 10%) **và** ổn định theo thời gian (độ lệch chuẩn dBZ khi có echo thấp). Ngưỡng cuối chọn theo phân bố, báo cáo kèm hình; lưu `meta/clutter/` (PNG mask, JSON tham số, sha256).
- Chẩn đoán clutter còn sót: số hit của persistence trên các khung khô (cov20 < 0,5%) của val.
- Kiểm tra theo tháng: tỉ lệ cov35/cov20 và phân bố max dBZ (đã thấy bất thường ở 11/2021, 05/2022, 01/2023), kiểm cả 04–06/2023 trước khi chấm test. Chỉ báo cáo, không hiệu chỉnh.

### 3.5 Dữ liệu train
- Cửa sổ train lấy từ **mọi** cửa sổ có phủ trong ngày train (30.380), không chỉ `events.csv`. Importance sampling theo DGMR (Ravuri et al. 2021, Supplement A.1): mỗi ứng viên (cửa sổ, crop 256² trên lưới offset 32 px + dịch ngẫu nhiên 0–32) có trọng số `q = q_min + (m/C)·Σ_c (1 − exp(−x_c/s))`, tổng trên cả 29 khung và các ô hợp lệ (ô bị mask tính 0), `C = 29·256²`, `s = 1`, `m = 0,1`, `q_min = 2e-4`. Dùng `q` làm trọng số cho `WeightedRandomSampler` (không nhân vào loss). Vì tổng gồm cả khung vào lẫn khung ra, ca mưa tan và ca khởi phát vẫn có trọng số đáng kể; `q_min` giữ ca khô. Trọng số tính trước một lần, lưu `meta/sampler/` kèm sha256. Ca val/test không lấy mẫu lại.
- Crop ngẫu nhiên 256² trên toàn khung 512²; suy luận và chấm trên 512².
- Input của mọi model học: `R` với `NaN → 0` (thêm kênh mask nếu model cần); mỗi model tự chuẩn hóa bên trong adapter (mặc định `T(R) = log1p(R)`, nghịch đảo `expm1`, kẹp ≥ 0).
- Kiểm độ nhạy (trên val): pysteps LK với input hyb so với input PPI có vùng chắn = `NaN`, để biết vùng lấp làm lệch đối chứng không học được bao nhiêu.

## 4. Đầu ra dự báo và lưu trữ
- Mọi model dự báo đủ 20 khung trên 512² (D-15). Không lưu toàn bộ dự báo: chấm cộng dồn ngay khi suy luận.
- **Codec dự báo** (khác codec khung quan sát): `u16 = clip(round(R·10), 0, 65535)`, giải mã `R = u16/10`; file `.npz` gồm `rain` (M, 20, 512, 512) và thuộc tính `scale = 0.1`, `offset = 0`; dự báo luôn hữu hạn. Giữ tương thích với định dạng của `tools/nowcast_events.py`. Có test round-trip riêng.
- **Tập trưng bày** (30 ca: 20 ca mưa to nhất theo cov35 + 10 ngẫu nhiên, seed 0): trong lúc phát triển lấy từ **val**; bản trên test chỉ được sinh sau khi đóng băng model (§5.7). Lưu tại `~/nhabe-nowcast/predictions/<model>/<ca>.npz`, dùng cho hình và viewer (P5).

## 5. Evaluation contract (module `eval`, D-15)

### 5.1 Lead, ngưỡng, chỉ số chính
- Lead 1…20 (10…200 phút) đều được tính; bảng chính dùng +10/+30/+60/+120/+180.
- Ngưỡng 1 / 5 / 10 / 20 / 30 mm/h (≈ 23,0 / 34,2 / 39,0 / 43,8 / 46,6 dBZ theo MP); 50 mm/h (≈ 50,2 dBZ) chỉ ở phụ lục.
- **Chỉ số chính:** `P = mean_{l=7..18} CSI_l(≥10 mm/h)` trên `test_cases`, cộng dồn contingency toàn tập rồi mới chia.
- **Chốt chặn bias (D-30):** ở lead dài, dự báo dư làm CSI tăng giả (Baldwin & Kain 2006). Vì vậy "thắng" chỉ được tính khi cả `P` lẫn `P_QM` đều có CI của hiệu không chứa 0. `P_QM` là CSI sau khi khớp phân vị cho từng model và từng lead, với ánh xạ fit trên val. Bias và FAR luôn được báo cạnh CSI.

### 5.2 Metric
| Metric | Định nghĩa | Tập ca |
|---|---|---|
| CSI, POD, FAR, frequency bias | Cộng dồn hits/misses/false alarms trên `eval_mask`; bias = (H+F)/(H+M) | `test_cases` |
| Pooled CSI 4 km, 16 km | Điền 0 ngoài `eval_mask`, max-pool kernel k ∈ {4, 16} với **stride = k** (quy ước CasCast, DiffCast, PreDiff, FACL) cho cả dự báo và quan sát, rồi so ngưỡng ≥; ô pool được tính khi có ít nhất một pixel hợp lệ. Phụ lục: stride k/4 (quy ước STLDM/DGMR) để kiểm độ nhạy | `test_cases` |
| FSS | Ngưỡng × cửa sổ vuông cạnh 1, 5, 9, 17 px (= km; cạnh lẻ để cửa sổ cân giữa); ngoài `eval_mask` đặt 0 cho cả dự báo và quan sát; cộng dồn tổng trên mọi ca rồi mới tính | `test_cases` |
| RAPSD | Cửa sổ 256² ở tâm (phủ đầy đủ), nhân cửa sổ Tukey (α = 0,25) rồi `rapsd(..., fft_method=np.fft)`; lead +30/+60/+120/+180; báo tỉ số phổ dự báo/quan sát theo bước sóng | `test_indep` |
| CRPS (fair) | Dạng đóng, chia `m(m−1)`; mọi model (dự báo điểm thì CRPS = MAE) | `test_indep` |
| Rank histogram, spread/skill | Model ensemble; phá thế hòa ngẫu nhiên (Hamill 2001); spread/skill nhân √((M+1)/M) | `test_indep` |
| Lượng mưa tích lũy 1 giờ (phụ) | Tổng lead 1–6, 7–12, 13–18 (×1/6 h) trên giao của `eval_mask` 6 khung; MAE, CSI ≥10 và ≥20 mm | `test_cases` |
| Brier, reliability (phụ) | Xác suất vượt 5/10/20 mm/h: nhánh phân lớp của B; tỉ lệ thành viên vượt ngưỡng của model ensemble | `test_cases` |

**Sản phẩm được chấm (chốt trước, D-32):**

| Metric | Model deterministic | Model ensemble (A, STEPS, NowcastNet nhiều noise) |
|---|---|---|
| CSI/POD/FAR/bias, pooled CSI, FSS, tích lũy 1 giờ | trường dự báo | probability-matched mean tính trên `eval_mask`; báo thêm CSI trung bình theo thành viên |
| RAPSD | trường dự báo | thành viên 1, và PMM |
| CRPS, rank histogram, spread/skill | CRPS = MAE | **M = 8 cho mọi ensemble ở bảng chính**; STEPS 20 thành viên chỉ ở phụ lục |

**Quy ước tính (đã kiểm với mã nguồn pysteps 1.18.0 và torch 2.8.0, chi tiết trong `docs/specs/notes/api-verification.md`):**
- Mọi ngưỡng là **≥** (bao gồm). pysteps `det_cat_fct` dùng `>` còn FSS dùng `≥`; truth là bội số 0,1 mm/h nên giá trị đúng bằng ngưỡng xảy ra thường xuyên. Vì vậy contingency do ta tự cài; pysteps chỉ làm trọng tài trong test (gọi với `thr − 1e-6`).
- Chỉ đếm pixel trong `eval_mask`. pysteps coi `NaN` là "không mưa" (không bỏ qua như docstring nói) nên không bao giờ đưa `NaN` vào hàm của pysteps.
- Số đếm theo ngày giữ bằng mảng riêng (H, M, F, R; tổng của FSS; tổng CRPS và n; rank) rồi cộng lại khi bootstrap. Không dùng các hàm `*_merge` của pysteps (chúng sửa đối số đầu tiên).
- Không dùng `pysteps.verification.probscores.CRPS`: nó tính thiếu khi quan sát bằng giá trị một thành viên (rất hay gặp với mưa = 0). Dùng dạng đóng `mean|xᵢ−y| − Σ(2i−m−1)x₍ᵢ₎/(m(m−1))` với thành viên đã sắp xếp; test so với tích phân brute-force.
- pysteps tắt `RuntimeWarning` cho cả tiến trình khi import: harness tự kiểm `NaN` ở mọi metric. Bootstrap dùng `np.random.default_rng` riêng (STEPS gọi `np.random.seed`).
- `max_pool2d` coi `NaN` là lớn nhất: điền 0 ngoài `eval_mask` trước khi pool.

### 5.3 Ý nghĩa thống kê
- Lưu contingency theo **ngày lịch** (mảng `[n_ngày, 20 lead, 6 ngưỡng, 4]`, gồm mọi ngày của tập, ngày khô = 0) cho mỗi model.
- **Block bootstrap vòng trên chuỗi ngày (D-29, D-40):** các ngày liên tiếp trong đợt mưa tương quan với nhau, nên lấy lại theo khối 5 ngày thay vì từng ngày độc lập (kiểm độ nhạy với khối 3 và 7 ngày); khối được vòng từ ngày cuối về ngày đầu (Politis & Romano) để mọi ngày có cùng trọng số kỳ vọng. 10.000 lần, seed 0, khoảng phân vị 95%; cùng chỉ số khối cho mọi model trong một lần lấy (paired).
- Báo kèm tự tương quan bậc 1 của hiệu theo ngày, và tỉ phần H+M+F của 5 ngày lớn nhất.
- Báo CI cho chỉ số chính, cho hiệu giữa từng cặp (model mới − đối chứng), và cho các ô của bảng chính.

### 5.4 Tốc độ
Số tham số; VRAM đỉnh (`torch.cuda.max_memory_allocated`); giây/dự báo ở batch 1, 512², trên RTX 3060: 5 lần khởi động + trung vị của 50 lần, gọi `torch.cuda.synchronize()` trước khi bấm giờ, ghi rõ độ chính xác (fp32 hay bf16); model ensemble báo cả giây/thành viên. pysteps đo trên CPU (16 luồng), ghi rõ.

### 5.5 Một script chấm duy nhất
`python -m nhabe eval` là đường duy nhất sinh số cho luận văn. Không có số nào được tính lại bằng tay hay bằng notebook.

### 5.6 Định dạng kết quả
`runs/eval/<model>/<split>/`: `metrics.json` (mọi metric theo lead × ngưỡng), `daily_counts.npz`, `speed.json`, `meta.json`. `docs/results/<Mx>.md` chỉ lấy số từ các file này (CONSTRAINTS C4).
- `meta.json` ghi: `git describe --always --dirty`, config, seed, phiên bản thư viện, GPU, và **sha256** của manifest split/ca, clutter mask, config chấm (lead, ngưỡng, vùng) cùng danh sách ca đã chấm. Harness **từ chối ghép cặp** (bootstrap) hai run khác hash.
- Ghi tỉ lệ `NaN`/`Inf` mỗi adapter trả ra trước khi làm sạch, để thấy model nào cần điền.

### 5.7 Kỷ luật dùng tập test (D-31)
- Mọi bảng trong lúc phát triển (`docs/results/M*.md`, chọn hướng đi giữa B, A, C) chấm trên **val**. Test chỉ được chấm **một lần** cho mỗi model đã đóng băng, ở bước đóng băng (~20/11).
- `nhabe eval --split test` chỉ chạy với config có `frozen = true` (checkpoint, config, commit cố định) và ghi thêm một dòng vào `runs/test_access.log` (chỉ ghi thêm, không sửa).
- Các model được tuyên bố trong luận văn (B, A, C theo §7) phải được nêu tên trước lần chấm test.
- **Ngân sách tuning như nhau, ghi trước:**
  - Mỗi model học được thử tối đa 4 cấu hình trên val, cộng 3 seed cho hàng chính.
  - pysteps có lưới nhỏ chọn trên val: LK `buffer_mask` ∈ {0, 10}; S-PROG/STEPS `n_cascade_levels` ∈ {6, 8} × `ar_order` ∈ {1, 2}.
  - NowcastNet-FT có số bước cố định cho mỗi bước fine-tune.
  - Chọn theo `P` trên toàn bộ `val_cases`.

## 6. Interface `Forecaster` (module `forecasters`)

```python
class Forecaster(Protocol):
    name: str          # tên ổn định, dùng làm tên thư mục kết quả
    n_members: int     # 1 = deterministic

    def predict(self, x: np.ndarray, *, event_id: str, seed: int) -> np.ndarray:
        """x: float32 (9, 512, 512) mm/h, NaN = không có dữ liệu (cover hoặc clutter).
        Trả về float32 (n_members, 20, 512, 512) mm/h, hữu hạn, >= 0."""
```

- **Bất biến:** không đọc khung tương lai; cùng `(x, seed)` → cùng output; mọi chuẩn hóa nằm trong adapter; đơn vị luôn là mm/h.
- **Kiểm tại biên:** harness kiểm shape, dtype, hữu hạn, ≥ 0 của mọi output; sai thì ném `ForecastContractError(model, event_id, lý do)` và dừng — không bỏ qua im lặng.
- **Mở rộng chỉ bằng cách thêm:** `predict_batch` (tùy chọn) cho tốc độ; thuộc tính tùy chọn `exceedance_probs` cho B.
- `seed` của event = `crc32(event_id)` (giống `nowcast_events.py`), dùng cho noise của model sinh.
- Adapter có sẵn: `Persistence`, `PystepsLK`, `PystepsSPROG`, `PystepsSTEPS`, `NowcastNetZS(pool=1|2)`, `NowcastNetFT`, `SimVP`, `ModelB`, `ModelA`, `ModelC`, `STLDM`.

## 7. Model (mức module)

### 7.1 Đối chứng cổ điển (pysteps 1.18)
- Persistence: lặp khung cuối, `NaN → 0`.
- LK: `dense_lucaskanade` trên 3 khung cuối đã `dB_transform(threshold=0.1, zerovalue=−15)`, mask no-data dạng masked array + `buffer_mask=10` như ablation 26/10; ngoại suy semi-Lagrangian 20 bước.
- S-PROG, STEPS: theo ví dụ chính thức của pysteps 1.18 — `dB_transform(threshold=0.1, zerovalue=−15)`, `precip_thr=−10`, `n_cascade_levels=6`, `ar_order=2`, 3 khung vào cuối, nghịch đảo với `threshold=−10`; `kmperpixel=1.0`, `timestep=10`, `timesteps=20`. STEPS: 20 thành viên, `noise_method="nonparametric"`, `vel_pert_method="bps"`, `mask_method="incremental"`, `probmatching_method="cdf"`, seed theo event; chỉ chạy trên `test_indep` (chi phí CPU).
- pysteps trả `NaN` ở pixel đi vào từ ngoài miền và ở vùng mask di chuyển theo; adapter đổi `NaN → 0` để đúng contract (giống mọi model khác không có thông tin ở đó). Motion phải hữu hạn trước khi đưa vào S-PROG/STEPS.

### 7.2 NowcastNet (D-21)
- Zero-shot: weights `data/weights/nowcastnet.pt` (sha256 `cc2fe0f5…`), 1 km (512²) và 2 km (pool trung bình 2×2 → 256² → lặp về 512²). Noise seed theo event; ensemble 8 noise cho CRPS trên `test_indep`.
- Fine-tune bước 1 (evolution network), theo Methods của bài Nature (`docs/specs/notes/model-research.md`):
  - `J_evo = Σ_t [L_wdis(x_t, x′_t,bilinear) + L_wdis(x_t, x″_t)] + λ·Σ_t (‖∇v¹_t ⊙ √w(x_t)‖² + ‖∇v²_t ⊙ √w(x_t)‖²)`, với `L_wdis = ‖(x − x̂) ⊙ w(x)‖₁`, `w(x) = min(24, 1 + x)` (mm/h, kẹp 128), ∇ là lọc Sobel, λ = 1e-2.
  - Warp `bilinear` cho loss, `nearest` để truyền trường sang bước sau, tách gradient giữa các bước.
  - Adam, batch 16 (tích lũy gradient), crop 256², 9 → 20 khung. lr khởi đầu 1e-4 (bài báo không công bố lr fine-tune; chọn trong ngân sách tuning trên val).
- Fine-tune bước 2 (GAN):
  - `J_gen = 6·J_adv + 20·J_pool`, trong đó `J_adv = BCE(D(x̂), 1)`, `J_disc = BCE(D(x), 1) + BCE(D(x̂), 0)`, và `J_pool = L_wdis(Q(x), mean_i Q(x̂_i))` với k = 4 mẫu, Q = max-pool kernel 5 stride 2.
  - Temporal discriminator theo Extended Data Fig. 1c (nhận 9 khung quá khứ + 20 khung tương lai), spectral norm, train từ đầu.
  - lr generative 3e-5, evolution 3e-6 (bằng 1/10, như khi chuyển từ Mỹ sang Trung Quốc). Mỗi mạng tối ưu theo mục tiêu riêng, tách gradient giữa hai mạng. Số bước cố định theo ngân sách GPU của M1.
- Kiểm bắt buộc: lr = 0, cùng noise → output trùng zero-shot.
- Không sửa repo `nowcastnet-rewritten`: lưới tọa độ của `EvolutionOperator` không nằm trong `state_dict`, nên dựng model theo kích thước crop/batch khi train và theo 512²/batch 1 khi chấm, rồi nạp cùng weights.

### 7.3 SimVP-v2 = B0 (D-22)
- Kiến trúc gSTA (SimVP-v2) lấy từ OpenSTL (Apache-2.0, ghi nguồn). Cấu hình SEVIR của OpenSTL dùng IncepU (SimVP v1); ta dùng gSTA theo D-22.
- SimVP xuất số khung bằng số khung vào. Để chạy 9 → 20 trong một lần, sửa phần translator/readout để xuất 20 khung, và ghi rõ đây là điều chỉnh giao thức.
- Siêu tham số khởi đầu: hid_S 64, hid_T 256, N_S 4, N_T 8, kernel 3/3, mlp_ratio 8; AdamW lr 1e-3, cosine; bf16; crop 256²; input `T(R)`, loss MSE trong không gian `T`.
- Đo VRAM đỉnh ở lần chạy đầu. Ước tính khoảng 2,9 GiB/mẫu ở 256² với fp32; chỉ bật gradient checkpointing nếu đo thấy cần.

### 7.4 B (D-04)
```
x (9×H×W, mm/h, NaN→0)
├─ E: EvolutionNetwork của NowcastNet (9 → 20 cường độ + 20×2 motion), khởi tạo từ weights MRMS
│     → warp từng bước → x_evo (20×H×W, mm/h): giá trị nearest (đúng trường evolved của NowcastNet) cả khi train
│       lẫn khi chấm; khi train gradient đi qua bản bilinear (straight-through)
├─ R: SimVP-v2, input [T(x_evo), T(x)] (29 kênh; T(x) cuối nên skip của decoder là khung quan sát cuối, như B0–B2) → Δ
│     ŷ = max(T⁻¹(T(x_evo) + Δ), 0)
└─ H: nhánh vượt ngưỡng (conv 1×1 trên đặc trưng decoder của R) → p_k, k ∈ {5, 10, 20} mm/h
Loss (trên loss_mask) = L1 có trọng số w = min(24, 1 + y) (mm/h)
                       + λ_spec · L_PCPSD  (nếu B2 thắng B1 trên val, ADR-0004)
                       + λ_evo · L_evo(x_evo, y)
                       + λ_cls · Σ_k [BCE + Dice](p_k, 1[y ≥ k])
```
Kích thước (lựa chọn kỹ thuật 26/10): 29 khung vào làm translator gSTA tăng từ 16,7 M lên 79,5 M tham số; một conv 1×1 chiếu 29·hid_S → 9·hid_S trước translator giữ nguyên translator của B0 (B3 = 27,1 M: SimVP 17,2 + E 8,9 + chiếu 1,1), để hàng B3 chỉ thêm prior chứ không thêm dung lượng. Train dùng activation checkpointing của encoder/decoder khi cần cho vừa VRAM. Soát code 26/10: bản trước train trên một chuỗi warp bilinear riêng (mờ hơn, đỉnh thấp hơn) mà chấm trên nearest, và đặt T(x_evo) cuối nên skip là khung prior lead 20; cả hai đã sửa trước khi B3 chạy.

Trường mưa `ŷ` là output được chấm; `p_k` là sản phẩm xác suất phụ (Brier/reliability). Bảng ablation B (mỗi hàng thêm đúng một thứ so với hàng trên):

| Hàng | Thêm gì | So với |
|---|---|---|
| B0 | SimVP-v2, MSE trong không gian T | — |
| B1 | L1 có trọng số `w = min(24, 1 + y)` ("balanced") | B0 |
| B2 | B1 + λ·PCPSD (log-phổ có trọng số, cộng thêm) | B1 |
| B3 | hàng tốt hơn trong {B1, B2} theo `P` trên val, + prior evolution E (residual trên x_evo) | hàng đó |
| B4 = **B** | + nhánh vượt ngưỡng | B3 |

### 7.5 A (D-05)
- Stage 1 = B. Stage 2 = head G nhỏ (5–20 M tham số, U-Net trên pixel, ADR-0005) học phần dư `r = T(y) − T(ŷ_B)` bằng conditional flow matching (đường thẳng, `z_t = (1−t)ε + t·r`, đích vận tốc `r − ε`), điều kiện `c = [T(x), T(ŷ_B), T(x_evo)]`.
- Lấy mẫu Euler K bước (mặc định 8); ensemble M thành viên (mặc định 8); `ŷ_m = max(T⁻¹(T(ŷ_B) + r_m), 0)`; CSI chấm trên probability-matched mean.
- Train: G với B đóng băng, rồi fine-tune chung `L = L_B + λ_fm · L_FM` (giữ loss deterministic, theo ablation DiffCast).

| Hàng | Biến thể | So với |
|---|---|---|
| A | mặc định (pixel, có prior, conditioning, K = 8, M = 8) | B |
| A-noprior | bỏ `T(x_evo)` khỏi `c` | A |
| A-K | K ∈ {1, 4, 16} (chỉ suy luận) | A |
| A-M | M ∈ {4, 16} (chỉ suy luận) | A |

### 7.6 C (D-06, D-19)
- Model chính (A, hoặc B nếu A chưa đạt S5) + kênh velocity CD2 cho 3 khung vào cuối (13 kênh): `sin(π·v/Vn)`, `cos(π·v/Vn)`, đạo hàm theo bán kính `∂Vr/∂r` và theo phương vị `(1/r)∂Vr/∂φ` (m/s/km; xấp xỉ hội tụ/xoáy, làm trơn Gauss σ = 1,5 km), cộng một kênh mask phủ 120 km; ngoài vùng phủ = 0.
- Chỗ đưa velocity vào (lựa chọn kỹ thuật 26/10): C dựa trên B → 13 kênh thêm vào input SimVP (như 13 "khung" 1 kênh); C dựa trên A → cả input SimVP của B lẫn điều kiện `c` của head flow matching. C-base là cùng model, cùng tập ca, không có các kênh đó.
- Velocity **chưa khử gấp**: vận tốc Nyquist là 31,6 m/s cho RAW 07/2020 và 15,8 m/s cho sản phẩm 08/2021–06/2023, nên gió mạnh bị gấp. Cặp (sin, cos) liên tục qua chỗ gấp và cùng thang cho mọi giai đoạn; đạo hàm tính trên hiệu đã quấn về [−Vn, Vn) nên đúng khi chênh lệch thật giữa hai pixel kề nhau < Vn. Khử gấp thật (pyart) không làm: cần gói mới và tốn công kiểm chứng (lựa chọn kỹ thuật 26/10, ghi trong phần hạn chế).
- Tập ca có velocity ở file riêng `meta/splits/NHB_CD1_hyb.velocity.json` (train 21.884 · val 2.343 · test 4.229 · `val_indep` 245 · `test_indep` 427), để hash của manifest chính không đổi.
- Train và chấm **trên cùng tập con event có velocity** cho cả C và model gốc (07/2020 và 08/2021 →).
- Giai đoạn vòng đời theo event (tính trên vùng 240 km tâm): khởi phát nếu diện tích ≥35 dBZ ở 3 khung vào cuối < 0,05% và ở 12 khung ra đầu ≥ 0,2%; phát triển nếu tỉ số `(A_out+ε)/(A_in+ε)` ≥ 1,5; tan nếu ≤ 2/3; còn lại là ổn định (ε = 0,05%; A_in, A_out là trung bình diện tích của 3 khung vào cuối và 12 khung ra đầu; `nhabe/eval/lifecycle.py`).
- Báo cáo (D-39, chốt trước kết quả): so sánh chính C vs C-base trên nhóm gộp "khởi phát + phát triển"; "khởi phát" riêng là hàng thăm dò (có CI, không kết luận); "tan" và "ổn định" báo như thường.

### 7.7 STLDM
- Repo chính thức (MIT) **ghim commit `49b2348`**, vì HEAD đang import một file không tồn tại. Trainer gốc train end-to-end (VAE + translator SimVP-v2 + latent denoiser): 200k bước, batch 4, AdamW 1e-4, pred_v, 50 bước diffusion; suy luận DDIM 20 bước, CFG 1,0.
- Đổi `shape_in = (9,1,H,W)`, `shape_out = (20,1,H,W)` (H chia hết cho 64); dữ liệu qua dataset chung, chuẩn hóa [0, 1]; xuất qua adapter chung, ensemble M = 8 cho metric ensemble.
- Train trên crop 1 km: 256² nếu vừa (bf16, checkpointing, batch 1, hoặc đóng băng VAE/translator — trên cloud L4 dễ hơn), không thì 128²; suy luận 512² vừa 12 GB. Ước 100–140 GPU-giờ ở 128² trên 3060.
- Repo cần torch 1.12/Python 3.9: thử chạy trên `.venv` hiện có (torch 2.8) trước; nếu không được, tạo venv riêng — cài package là cổng "hỏi trước".
- Mọi sai khác giao thức (kích thước crop, chuẩn hóa) ghi rõ trong bảng kết quả.

### 7.8 Trục D (D-07)
B với E khởi tạo từ weights MRMS ("pretrain → fine-tune") so với E khởi tạo ngẫu nhiên ("từ đầu"); train trên 25% số **ngày** train (chọn ngẫu nhiên, seed 0), trần 6 GPU-giờ/run (D-27). Hai run; điểm 100% + pretrain chính là B để tham chiếu.

### 7.9 Seed
3 seed cho B và A (D-27). SimVP-v2 (B0) và các hàng ablation còn lại 1 seed (ghi là hạn chế).

## 8. Vòng train chung (module `train`, D-20)
PyTorch thuần; bf16 autocast; gradient checkpointing và accumulation khi cần; AdamW + cosine; batch theo VRAM đo được; theo dõi chỉ số chính trên `val_indep` mỗi N bước; chọn checkpoint cuối theo `P` trên toàn bộ `val_cases`. Log JSONL mỗi N bước: `step, loss.* , lr, vram_peak_gb, s_per_iter`; `meta.json` khi bắt đầu. Checkpoint `runs/<run>/ckpt_{best,last}.pt`. Mọi hyperparameter chọn trên val; **không bao giờ** trên test.

## 9. Cấu trúc, lệnh, đồng bộ (D-17)

```
nhabe-nowcast/
  nhabe/            data/ eval/ forecasters/ train/ models/ cli.py
  configs/          eval/*.toml  train/*.toml
  meta/             splits/ clutter/ sampler/   (commit; sinh trên máy GPU bằng lệnh của `nhabe.data`, bản local là bản gốc)
  tests/            unit (không cần GPU) + integration (cần dữ liệu thật/GPU, đánh dấu @gpu)
  tools/            radar_prep, viewer, … (giữ nguyên)
  scripts/          sync_gpu.sh  sync_allowlist.txt  run_bg.sh
  docs/             specs/ adr/ results/ handoff/
```

| Việc | Lệnh |
|---|---|
| Unit test | máy local chưa có môi trường Python (không có numpy, pytest, uv — kiểm 26/10) nên chạy trên máy GPU: `ssh gpu 'cd ~/nhabe-nowcast && $PY -m pytest -q -m "not gpu"'` |
| Đồng bộ | `bash scripts/sync_gpu.sh --dry-run` rồi `bash scripts/sync_gpu.sh` |
| Chấm | `ssh gpu 'cd ~/nhabe-nowcast && $PY -m nhabe eval --config configs/eval/<model>.toml'` |
| Train (nền) | `ssh gpu 'cd ~/nhabe-nowcast && bash scripts/run_bg.sh train configs/train/<run>.toml'` |
| Báo cáo | `$PY -m nhabe report --milestone M0` → `docs/results/M0.md` + JSON |

`$PY = ~/nowcastnet-rewritten/.venv/bin/python` (đã có torch 2.8, pysteps 1.18, OpenCV; `import nowcastnet` được). `sync_gpu.sh`: rsync theo allowlist (`nhabe/ configs/ meta/ tests/ tools/ scripts/ pyproject.toml`) vào `~/nhabe-nowcast/`, `--exclude='*'` để không bao giờ xóa `runs/`, `predictions/`; `meta/` trên máy GPU bị bản local ghi đè (bản local là gốc); ghi `DEPLOYED` = `git describe --always --dirty` + giờ UTC. Không bao giờ ghi vào `~/nowcastnet-rewritten`.

## 10. Code style và test

```python
@dataclass(frozen=True)
class EventWindow:
    event_id: str
    slots: tuple[str, ...]  # 29 slot YYYYMMDDHHMM, 10 phút một

def decode_png(png: np.ndarray) -> np.ndarray:
    """uint16 PNG -> mm/h float32, NaN where there is no coverage."""
    rain = np.maximum(png.astype(np.float32) / 10 - 3, 0)
    rain[png == 0] = np.nan
    return rain
```
- Python 3.10, type hint đầy đủ, `dataclass` cho config, hàm nhỏ, không trạng thái toàn cục; config TOML.
- Test bắt buộc (P3, TDD): round-trip giải mã/mã hóa PNG và `T`/`T⁻¹`; adapter persistence khớp tính trực tiếp; warp với motion 0 giữ nguyên ảnh và motion nguyên dịch đúng ảnh; contingency/FSS khớp pysteps trên ví dụ nhỏ, CRPS khớp brute-force; không ca nào thuộc hai tập và mọi khung của ca nằm trong ngày của tập; codec dự báo round-trip; bootstrap tái lập với cùng seed; NowcastNet-FT với lr = 0 trùng zero-shot (@gpu).

## 11. Ngân sách GPU (giờ RTX 3060, thô — đo lại ở M0) và lịch

| Mốc | Việc chính | GPU-giờ | Xong trước |
|---|---|---|---|
| P1–P2 | spec, constraints, ADR, tasks | 0 | 27/10 |
| M0 | data, eval, classic, NowcastNet zero-shot (test + val) | ~5 | 01/11 |
| M1 | SimVP-v2 (B0); NowcastNet-FT bước 1 và 2; STLDM — 4 run | ~48 | 06/11 |
| M2 | B1, B2, B3, B ×3 seed — 6 run | ~72 | 07/11 |
| M3 | A ×3 seed, A-noprior — 4 run (K, M chỉ suy luận) | ~48 | 10/11 |
| M4 | C và model gốc train lại trên tập có velocity — 2 run | ~24 | 11/11 |
| D | pretrain và từ đầu ở 25% dữ liệu — 2 run × 6 giờ | ~12 | 12/11 |
| Chấm | chọn trên val trong suốt quá trình; chấm test một lần lúc đóng băng, xuất `docs/results/thesis/` | ~30 | 13/11 |

18 run, trần **12 GPU-giờ/run chính, 6 giờ/run trục D**, như nhau cho mọi model (D-27). Tổng ≈ 235 giờ; RTX 3060 chạy 24/7 từ ~30/10, dùng được ~19 giờ/ngày → thí nghiệm xong ~12/11, khoảng dư ~35%; còn ~2 tuần để viết. Không có cloud (D-26). Các mốc chồng nhau vì GPU luôn có run xếp hàng; mốc kiểm: 03/11 (đo s/iter thật, chỉnh trần) và 07/11 (tiến độ M2).
VRAM: train crop 256², bf16, batch 2–4; đo đỉnh thật ở lần chạy đầu mỗi model, giữ ≤ 10,5 GB (desktop chiếm ~1,3 GB).

## 12. Ranh giới

- **Luôn:** chạy unit test sau mỗi lần đồng bộ, trước khi chạy thật; kiểm `nvidia-smi` trước mỗi lần train; ghi `git describe`, config, seed vào mọi run; chỉ dùng `nhabe eval` để sinh số; chọn mọi thứ trên val.
- **Hỏi trước:** vượt ngân sách GPU của mốc hoặc GPU đang có tiến trình khác (D-16); dùng cloud; tạo dữ liệu mới > 20 GB; chạy lại `radar_prep` toàn bộ; đổi luồng, split, chỉ số chính sau khi chốt; commit/push; sửa Makefile hoặc `make remote-sync`; cài package mới lên máy GPU (trừ pytest, D-20).
- **Không bao giờ:** ghi đè/xóa `data/weights/nowcastnet.pt`, `~/Desktop/nhabe/*.rar`, `data/nhabe/frames|index|events`; ghi vào `~/nowcastnet-rewritten`; đụng `~/Documents/ecaep/datn`; tải lại MRMS; chọn hyperparameter trên test; chấm hoặc xem dự báo trên test trước khi đóng băng model (§5.7); đặt số chép từ bài báo chung bảng với số tự chạy; `pkill -f` qua SSH; giải nén `.rar` ra Desktop.

## 13. Rủi ro chính

| Rủi ro | Dấu hiệu | Ứng phó |
|---|---|---|
| GPU-giờ không đủ | tiến độ M2 trễ quá 2 ngày | báo user ngay, đề xuất thứ tự hy sinh (D-24: user quyết) |
| GAN của NowcastNet-FT không ổn định | loss D sụp, ảnh vỡ | giữ kết quả bước 1 (D-21) |
| STLDM không vừa 12 GB hoặc không chạy được với torch 2.8 | OOM ở 256²; lỗi import | crop 128² hoặc cloud; venv riêng (hỏi trước); ghi rõ sai khác |
| A ensemble thiếu phân tán | rank histogram hình chữ U | báo kèm; thử tăng noise/K trên val |
| Lệch hiệu chuẩn theo tháng | §3.4 xác nhận | báo trong hạn chế, không sửa |

## 14. Câu hỏi mở

Không còn câu hỏi mở. Cổng P1 (2026-10-26) đã chốt: tập ca (D-28), bootstrap (D-29), chốt chặn bias (D-30), kỷ luật test (D-31), chấm ensemble (D-32), vùng chấm và mask (D-33), nhánh vượt ngưỡng (D-34), STLDM (D-35), gói cài đặt (D-36), không cloud (D-26), phạm vi gọn vừa (D-27). Soát chéo bằng Codex CLI chưa chạy (chưa có lệnh cho phép).
