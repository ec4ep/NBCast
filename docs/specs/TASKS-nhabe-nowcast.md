# TASKS — nhabe-nowcast (P2)

**Nguồn:** `SPEC-nhabe-nowcast.md`, `CONSTRAINTS.md`, DECISIONS D-13…D-36 · **Ngày:** 2026-10-26 · **Trạng thái:** đã duyệt (D-37)
**Phạm vi:** "gọn vừa" (D-27): 18 run train, trần 12 GPU-giờ/run chính, 6 giờ/run trục D; RTX 3060 24/7 từ ~30/10; thí nghiệm xong ~12/11; hạn nộp 26/11.

## Quy ước

- `gpu` = `ssh -i ~/.ssh/id_ed25519_cpfs_ubuntu -o BatchMode=yes binh1@172.30.41.27`; script dài chạy bằng `gpu 'bash -s' < script.sh` (shell đăng nhập là zsh).
- `$PY` = `~/nowcastnet-rewritten/.venv/bin/python`. Mọi lệnh kiểm chạy trong `~/nhabe-nowcast` trên máy GPU, sau `bash scripts/sync_gpu.sh` (máy local chưa có môi trường Python).
- `UT(files)` = `gpu 'cd ~/nhabe-nowcast && $PY -m pytest -q <files>'`.
- **Người làm:** `H` = phiên handoff (phiên này); `D` = phiên data / NowcastNet ("nowcastnet-rewritten-66", trước là "-bf"; user gọi là "NowcastNet: bản rewritten và CodeOcean 3935105"). Hai phiên không sửa file của nhau (data: `nhabe/data/`, `meta/`, test của data; H: phần còn lại).
- **Cỡ:** S = 1–2 file, M = 3–5 file (theo skill planning; không task nào > 5 file).
- **GPU:** giờ RTX 3060; mọi run train ≤ 12 giờ (trục D ≤ 6 giờ). VRAM đỉnh khi train ≤ 10,5 GB.
- **⚑ = cần user duyệt trước** khi làm.
- Mọi task phải qua Definition of Done (`definition-of-done.md`) và CONSTRAINTS; kết quả mốc chỉ trên **val** (D-31).

## M0 — Dữ liệu, harness chấm, baseline (27/10 → 01/11)

#### M0-01 · Manifest theo tập ca (D-28) · D · S · ✅ xong 26/10 (19 test pass; thêm tập phụ `meta/splits/NHB_CD1_hyb.events.json`)
- **Làm:** sinh lại `meta/splits/NHB_CD1_hyb.json` với `source=cases`; cập nhật test số đếm.
- **Xong khi:** train 30.380 · val 3.373 · test 4.230 · `test_indep` 427 · `val_indep` 353; không ca nào thuộc hai tập; mọi khung của ca nằm trong ngày của tập; manifest ghi sha256 của `index` và `events.csv`.
- **Kiểm:** `UT(tests/test_splits.py)`; `$PY -m nhabe.data split <root> --check`.
- **Phụ thuộc:** — · **GPU:** 0.

#### M0-02 · Clutter map (D-33) · D · M · ✅ xong 26/10 (7 pixel cách radar 1,6–4,5 km; 48 test pass)
- **Làm:** tính clutter map từ khung train theo SPEC §3.4; chọn ngưỡng cuối theo phân bố; chẩn đoán `persistence_dry_hits` trên khung khô của val.
- **Xong khi:** `meta/clutter/` có mask PNG + JSON tham số + sha256; test tổng hợp: echo tĩnh bị bắt, mưa di chuyển không bị bắt; gửi H số pixel clutter, ngưỡng, đường dẫn hình, số hit khô.
- **Kiểm:** `UT(tests/test_masks.py)`; `$PY -m nhabe.data clutter-stats <root>` rồi `$PY -m nhabe.data clutter <root>` (luôn ghi hình báo cáo).
- **Kết quả:** 13 ứng viên → 7 pixel sau điều kiện ổn định (std ≤ 5,53 dBZ); mask bỏ 8,5% hit khô của persistence trên val. Hạn chế: 5 pixel phía nam cách radar 5,5–13,6 km có tỉ lệ hit khô 5–13%, có thể là clutter yếu mà luật ≥10% bỏ sót (ghi vào phần hạn chế, không đổi luật đã duyệt).
- **Phụ thuộc:** M0-01 · **GPU:** 0 (CPU ~1 giờ).

#### M0-03 · Trọng số importance sampling + lọc theo ngày (D-27, DGMR) · D · S · ✅ xong 26/10 (2.460.780 ứng viên; 10% lớn nhất nhận 54,6% xác suất; 25% = 164/658 ngày, 7.569 cửa sổ)
- **Làm:** chạy `python -m nhabe.data sampler` trên cửa sổ train; thêm lọc tập con 25% số ngày train (seed 0) cho trục D.
- **Xong khi:** `meta/sampler/` có trọng số 30.380 cửa sổ × 81 offset kèm sha256; ô clutter tính 0; test so brute force trên fixture; tập con 25% tái lập được.
- **Kiểm:** `UT(tests/test_sampler.py)`.
- **Phụ thuộc:** M0-01, M0-02 · **GPU:** 0 (CPU ~20 phút).

#### M0-04 · Báo cáo phản xạ theo tháng (SPEC §3.4) · D · S · ✅ xong 26/10 (cờ: 11/2021, 05/2022; 04–06/2023 bình thường)
- **Làm:** bảng theo tháng: trung vị cov35/cov20, max dBZ p50/p90, số khung; gồm 04–06/2023 (chỉ thống kê dữ liệu, không chấm model).
- **Xong khi:** JSON + bảng; đánh dấu tháng lệch xa trung vị cùng tháng các năm khác; gửi H.
- **Kiểm:** `$PY -m nhabe.data monthly <root>` ra file; số khớp `index` (test nhỏ).
- **Phụ thuộc:** M0-01 · **GPU:** 0.

#### M0-05 · Vận hành: đồng bộ, chạy nền, ruff · H · M · ✅ xong 26/10 (selftest ok; ruff 0.17.2; 50 test pass)
- **Làm:** `scripts/sync_gpu.sh` (allowlist, `--dry-run`, `--exclude='*'`, stamp `DEPLOYED`); `scripts/run_bg.sh` (kiểm `nvidia-smi` không có tiến trình compute khác, sha256 weights trước/sau, `setsid nohup`, log `runs/<run>/stdout.log`); cài ruff vào `.venv` (D-36).
- **Xong khi:** dry-run không liệt kê xóa ngoài allowlist; `DEPLOYED` có `git describe --always --dirty`; `run_bg.sh --selftest` từ chối khi có tiến trình GPU giả lập và khi sha256 weights sai; `$PY -m ruff --version` chạy.
- **Kiểm:** `bash scripts/sync_gpu.sh --dry-run`; `gpu 'cd ~/nhabe-nowcast && bash scripts/run_bg.sh --selftest'`.
- **Phụ thuộc:** — · **GPU:** 0.

#### M0-06 · Lõi chấm: contingency theo ngày (lát dọc 1/2) · H · M · ✅ xong 26/10 (21 test; 3 lỗi cài thử đều bị bắt; C5 chuyển sang M0-07)
- **Làm:** `nhabe/eval/contingency.py` (H, M, F, R với ngưỡng ≥, chỉ trên `eval_mask`; mảng `[ngày lịch, 20 lead, 6 ngưỡng, 4]`); `metrics.json`.
- **Xong khi:** C8 (khớp pysteps `det_cat_fct` gọi với `thr − 1e-6`), C5 (chấm hai lần → JSON giống hệt), ngưỡng bằng đúng giá trị truth được tính là hit, NaN không bao giờ được đếm.
- **Kiểm:** `UT(tests/test_contingency.py tests/test_eval_determinism.py)`.
- **Phụ thuộc:** M0-01 · **GPU:** 0.

#### M0-07 · Harness + Forecaster + persistence (lát dọc 2/2) · H · M · ✅ xong 26/10 (harness + CLI `nhabe eval` + chặn test + provenance + C2/C5/C6/C7/C10/C13; persistence val P = 0,0149)
- **Làm:** `Forecaster` (SPEC §6), `ForecastContractError`, `Persistence`, `nhabe eval` (CLI), `meta.json` có provenance (C13), `assert_writable` (C6), từ chối `--split test` khi config chưa `frozen` + ghi `runs/test_access.log` (C7).
- **Xong khi:** C2 (persistence qua harness = tính trực tiếp, trùng tuyệt đối), C6, C7, C10 (output NaN/âm/sai shape bị chặn), C13 (hai run khác hash bị từ chối ghép); `nhabe eval --model persistence --split val` sinh `metrics.json` + `daily_counts.npz`.
- **Kiểm:** `UT(tests/test_persistence_baseline.py tests/test_paths.py tests/test_contract.py tests/test_provenance.py tests/test_no_test_selection.py)`.
- **Phụ thuộc:** M0-06 · **GPU:** 0.

#### M0-08 · Metric không gian, phổ, khớp phân vị · H · M · ✅ 26/10: module (80 test, 32/32 lỗi cài thử bị bắt; FSS nhanh ~10× bằng đếm cửa sổ chính xác) + tích hợp harness (`daily_sums.npz`, khối `full` trong metrics.json). P_QM không cần chạy lại model: lưu histogram dự báo + histogram dự báo tại pixel obs ≥ 10 theo ngày, ánh xạ nào cũng suy ra H/M/F (test: trùng tuyệt đối đường áp ánh xạ trực tiếp)
- **Làm:** pooled CSI (k = 4, 16, stride = k; phụ lục stride k/4), FSS (cửa sổ 1/5/9/17, cộng dồn tổng), RAPSD (256² tâm, Tukey α = 0,25), tích lũy 1 giờ (giao mask 6 khung), `P_QM` (ánh xạ phân vị fit trên val, lưu cùng run val).
- **Xong khi:** FSS khớp pysteps; pooled khớp ví dụ tính tay; RAPSD khớp pysteps trên trường đầy đủ; QM là đồng nhất khi hai phân bố trùng và đơn điệu.
- **Kiểm:** `UT(tests/test_spatial.py tests/test_spectral.py tests/test_qm.py)`.
- **Phụ thuộc:** M0-06 · **GPU:** 0.

#### M0-09 · Metric ensemble · H · S · ✅ xong 26/10 (PMM, CRPS chuẩn/fair, rank hist, spread/skill, Brier/reliability; 4 lỗi cài thử đều bị bắt; chỉ tính trên `*_indep` theo D-32)
- **Làm:** PMM trên `eval_mask`; CRPS fair dạng đóng; rank histogram phá thế hòa ngẫu nhiên; spread/skill × √((M+1)/M); Brier/reliability.
- **Xong khi:** CRPS khớp tích phân brute-force (kể cả có giá trị trùng 0); PMM giữ đúng phân bố giá trị của ensemble; tổng rank histogram = số pixel hợp lệ.
- **Kiểm:** `UT(tests/test_ensemble_metrics.py)`.
- **Phụ thuộc:** M0-06 · **GPU:** 0.

#### M0-10 · Bootstrap khối, báo cáo, check-results · H · M · ✅ 26/10: `nhabe report` → runs/reports, `scripts/fetch_results.sh` → docs/results, `nhabe check-results` (10 test; 6 lỗi cài thử bị bắt, gồm đổi chỗ 2 ô, bỏ ghép cặp, trung bình tỉ số theo ngày). P_QM bootstrap trên H/M/F/R sau ánh xạ theo ngày (chính xác, nhẹ ~300×). Soát code 26/10 (code-reviewer qua phiên D): 9 phát hiện, 8 đã sửa có test; bootstrap đổi sang khối vòng (D-40)
- **Làm:** moving-block bootstrap (khối 5; độ nhạy 3, 7; paired; `default_rng` riêng); tự tương quan bậc 1 của hiệu và tỉ phần 5 ngày lớn nhất; `nhabe report` → `docs/results/<Mx>.md` + JSON; `nhabe check-results` (C4).
- **Xong khi:** bootstrap tái lập với seed; CI co về 0 khi hai model giống hệt; `check-results` bắt được một số bị sửa tay trong `.md`.
- **Kiểm:** `UT(tests/test_bootstrap.py tests/test_report.py)`.
- **Phụ thuộc:** M0-07, M0-08 · **GPU:** 0.

#### M0-11 · Adapter pysteps + lưới tuning trên val · D (giao 26/10 theo yêu cầu user) · M · ◐ adapter xong (12 test); lưới đang chạy CPU. STEPS chọn trên `val_indep` (SPEC §7.1: STEPS chỉ chấm trên `*_indep`)
- **Làm:** `PystepsLK` (masked + buffer), `PystepsSPROG`, `PystepsSTEPS` (M = 8 bảng chính, 20 phụ lục); làm sạch NaN → 0 và log tỉ lệ NaN; lưới D-31 (LK buffer {0, 10}; S-PROG/STEPS `n_cascade_levels` {6, 8} × `ar_order` {1, 2}) chọn theo `P` trên `val_cases`; chạy song song 8 tiến trình CPU.
- **Xong khi:** contract C10; LK trùng `tools/ablation_preproc.py` trên 2 ca (hồi quy); cấu hình chọn được ghi vào config đóng băng; `metrics.json` val của persistence/LK/S-PROG/STEPS.
- **Kiểm:** `UT(tests/test_pysteps_adapters.py)`; `$PY -m nhabe eval --model sprog --split val`.
- **Phụ thuộc:** M0-07 · **GPU:** 0 (CPU ~4–6 giờ nền).

#### M0-12 · Adapter NowcastNet zero-shot (1 km, 2 km) · H · S · ✅ code xong 26/10 (batch 1 khớp tuyệt đối `nowcast_events.py`; batch 4 lệch tới ~38 mm/h do warp nearest). Chấm val dừng 14:20 (chỉ có contingency, 4,6 s/ca vì CPU tranh); chấm lại đủ metric sau B0
- **Làm:** `NowcastNetZS(pool=1|2)`, noise seed `crc32(ca)`, M = 8 theo lô; đo tốc độ (C, §5.4).
- **Xong khi:** 1 thành viên trùng output `tools/nowcast_events.py` trên 2 ca (cùng seed); contract; `speed.json`.
- **Kiểm:** `UT(tests/test_nowcastnet_zs.py)` (@gpu); `$PY -m nhabe eval --model nowcastnet_zs --split val`.
- **Phụ thuộc:** M0-07 · **GPU:** ~4 giờ (val, PMM M = 8, theo lô).

#### M0-13 · Độ nhạy vùng lấp + báo cáo M0 · H · S
- **Làm:** LK với input hyb so với input PPI có vùng chắn = NaN, trên `val_indep`; `docs/results/M0.md` (val): bảng baseline có CI, clutter, theo tháng.
- **Xong khi:** `M0.md` sinh bằng `nhabe report`; `check-results` qua.
- **Kiểm:** `$PY -m nhabe report --milestone M0 && $PY -m nhabe check-results docs/results/`.
- **Phụ thuộc:** M0-02, M0-04, M0-10, M0-11, M0-12 · **GPU:** 0.

**Checkpoint M0 (01/11):** unit test ≤ 90 giây và pass; `ruff` sạch; coverage `nhabe/data`, `nhabe/eval` ≥ 80%; góp ý test-engineer đã xử lý; P4 (review) ngắn → ⚑ user cho commit.

## Test bắt buộc thêm cho M0 và M2 (góp ý persona test-engineer, 26/10)

Mỗi tiêu chí "xong khi" ở trên phải có test có thể **trượt** khi code sai. Các test dưới đây là bắt buộc, thuộc task ghi ở đầu dòng.

- **M0-06**
  - `test_contingency_matches_pysteps_raw_counts`: mảng 1-D **float64** trên lưới 0,1 mm/h, có giá trị bằng đúng mọi ngưỡng ở cả dự báo và truth; H, M, F, R trùng bảng `det_cat_fct_accum` (gọi với `thr − 1e-6`; float32 làm `50 − 1e-6 == 50`). File: `tests/test_metrics_vs_pysteps.py` (tên C8).
  - `test_forecast_at_threshold_is_event` (pred = thr, obs = 0 → F = 1); `test_counts_conserve_mask` (H+M+F+R = `eval_mask.sum()` mỗi ca, lead, ngưỡng); `test_nan_inside_mask_raises`; `test_uint8_mask_rejected`; `test_member_axis_not_broadcast`.
  - `test_case_counted_on_t0_day` (ca `202108012330` → ngày 2021-08-02); `test_daily_axis_has_every_split_day` (val → 99 hàng); `test_p_is_mean_of_pooled_csi_leads_7_18`; `test_counts_are_int64`.
  - C5 phải trượt được: chấm với số worker khác, thứ tự ca khác, seed toàn cục khác → JSON giống hệt.
  - `tests/test_locked_constants.py` (C11): lead, ngưỡng, `P`, quy tắc split, số đếm D-28.
- **M0-07**
  - C2 không vòng lặp: phép đếm "trực tiếp" trong test là vòng lặp thô, không gọi `nhabe.eval`.
  - `test_truth_replay_scores_one` (forecaster trả truth → CSI = POD = 1, FAR = 0); `test_replay_shifted_one_lead_fails`.
  - C7 chặn cả `test_indep` và `test_events`; C10 chặn float64, thiếu trục thành viên, `n_members` lệch, +inf, đường `predict_batch`, `exceedance_probs` ngoài [0, 1]; C13 tham số hóa cả 4 hash, thiếu khóa không được coi là khớp.
- **M0-08**
  - `test_qm_recovers_scaled_forecast` (dự báo = 2y → bias ≈ 1 mọi ngưỡng sau QM); `test_qm_per_lead`; `test_qm_fit_refuses_test`. `P_QM` trên val là in-sample, phải ghi rõ trong báo cáo.
  - `test_fss_pooled_two_fields`; `test_fss_all_dry_nan`; `test_pooled_nan_outside_mask_not_propagated`; `test_pooled_masked_forecast_no_false_alarm`.
  - RAPSD: 7 pixel clutter đều trong cửa sổ 256² tâm, nên truth luôn có NaN ở đó → `test_rapsd_fills_masked_identically` (điền như nhau cho dự báo và truth), `test_rapsd_tukey_applied`.
  - Tích lũy 1 giờ: `test_accum_uses_intersection_mask`.
- **M0-09**
  - CRPS: `test_crps_standard_equals_integral` (tích phân brute-force là CRPS **chuẩn**); `test_crps_fair_hand_value` ([0,0,2,2,4], y = 0 → chuẩn 0,8, fair 0,6); `test_crps_m1_equals_mae`.
  - PMM: `test_pmm_ranks_follow_ensemble_mean`; `test_pmm_ignores_outside_mask`; `test_pmm_m1_identity`.
  - Rank histogram: `test_rankhist_all_ties_uniform` (χ² p > 0,01); `test_rankhist_case_order_invariant` (RNG riêng mỗi ca).
  - `test_spread_skill_calibrated_is_one` (trượt nếu thiếu √((M+1)/M) hoặc lấy trung bình độ lệch chuẩn).
  - Brier/reliability: `test_brier_perfect_zero`, `test_reliability_bins_sum`.
- **M0-10**
  - `test_indices_are_runs_of_block`; `test_point_estimate_is_ratio_of_sums`; `test_seed_changes_draws`; `test_global_np_seed_no_effect`; `test_nan_resamples_reported` (đếm, không bỏ bằng `nanpercentile`); `test_fewer_days_than_block_raises`; `test_refuses_mismatched_provenance` (C13 cần bootstrap).
  - Bootstrap dùng ma trận trọng số lấy mẫu (không gather thô ~3,8 GB); test dùng 500 lần lặp.
  - `check-results` phải trượt khi hai ô bị đổi chỗ: sinh lại báo cáo rồi so khác biệt, không chỉ tìm số trong JSON.
- **M0-11, M0-12:** bản unit 64², M = 2, 3 lead; bản trên dữ liệu thật đánh dấu @gpu.
- **M2-01**
  - `test_weighted_l1_known_value` (y = 5, sai 1 → 6; y = 100 → trọng số 24; trọng số lấy từ y, không từ ŷ); `test_l1_all_masked_not_nan`.
  - `test_pcpsd_all_dry_finite_grad` (log 0 ở crop khô); `test_pcpsd_phase_blind` (tắt Hann, cuộn vòng → 0); `test_pcpsd_monotone_in_sigma`.
  - PCPSD theo **code SDIR** (`log1p(50x)`, chuẩn hóa tổng phổ, 64 bin), so với bản numpy tham chiếu 32².
- **M2-04**
  - `test_frozen_E_state_dict_unchanged_after_train_steps` (BatchNorm và spectral norm của `DoubleConv` vẫn cập nhật buffer khi `model.train()` dù `requires_grad=False` → E đóng băng phải ở `eval()`).
  - `test_delta_const_shifts_output`; `test_predict_nan_input_finite`; "Δ = 0 → x_evo" so với dung sai (float32: `T⁻¹(T(30)) = 29.999998`).
- **M2-05:** `test_exceedance_targets_ge` (y = [4,9; 5; 10; 20]); `test_dice_all_negative_finite`; `test_cls_loss_under_cuda_bf16` (dùng bản logits; `binary_cross_entropy` lỗi dưới autocast CUDA); `test_head_does_not_change_rain`.
- **Run M1-03, M2-02…M2-06:** cổng tự động trong log: không NaN, VRAM ≤ 10,5 GB, S3 (≥ persistence ở +10 phút trên val). **M2-07** ghi kết luận D-30 vào JSON báo cáo.
- **Tốc độ (≤ 90 giây):** `nhabe eval` trên val thật, LK hồi quy trên ca thật, STEPS M = 8 ở 512², model với weights thật → @gpu; `gradcheck` ≤ 16²; CLI có test trên `synthetic_root` để coverage đo được.

## M1 — Vòng train, SimVP-v2, NowcastNet-FT, STLDM (28/10 → 06/11)

#### M1-01 · Vòng train chung · H · M · ✅ xong 26/10 (vòng train + `nhabe train`; 6 test: loss giảm, resume, trần giờ, NaN, chặn test)
- **Làm:** config TOML, AdamW + cosine, bf16, tích lũy gradient, checkpointing tùy chọn, log JSONL + `meta.json`, `ckpt_{best,last}`, theo dõi `val_indep`, chọn cuối theo `P` trên `val_cases`, resume, dừng khi hết trần giờ.
- **Xong khi:** smoke 50 bước trên model tí hon: loss giảm, JSONL đủ trường, resume cho cùng loss; dataset train từ chối split test (C7); dừng đúng trần giờ.
- **Kiểm:** `UT(tests/test_train_loop.py)` (@gpu phần smoke).
- **Phụ thuộc:** M0-03, M0-07 · **GPU:** ~0,2 giờ.

#### M1-02 · SimVP-v2 (gSTA, 9 → 20 một lần) + adapter · H · M · ✅ 26/10: smoke batch 4 OOM ở crop 256²; batch 2 đỉnh 9,6 GB, 0,44 s/iter (CPU tranh), chấm ~1,2 s/ca → `final_reserve_h` 2,5. Run B0 (M1-03) chạy từ 14:33 26/10
- **Làm:** code gSTA từ OpenSTL (ghi nguồn, Apache-2.0), sửa readout xuất 20 khung; adapter không gian `T`; đo VRAM và s/iter thật ở 256² (số đầu vào cho mốc kiểm 03/11).
- **Xong khi:** test shape 9 → 20; VRAM đỉnh đo được ≤ 10,5 GB; contract.
- **Kiểm:** `UT(tests/test_simvp.py)`.
- **Phụ thuộc:** M1-01 · **GPU:** ~0,3 giờ.

#### M1-03 · Run B0 (SimVP-v2) · H · ◐ chạy từ 14:33 26/10 (`runs/b0`, configs/train/b0.toml: batch 2, 60k bước, trần 12 h)
- **Xong khi:** run kết thúc trong trần; `P` trên val; checkpoint ứng viên. · **Phụ thuộc:** M1-02 · **GPU:** 12 giờ.

#### M1-04 · Module evolution dùng chung · D (giao 26/10 theo yêu cầu user) · M · ✅ xong 26/10 (14 test; `evolve` nearest trùng tuyệt đối EvolutionOperator; J_evo lấy trung bình thay vì tổng để λ không phụ thuộc cỡ crop)
- **Làm:** warp `grid_sample` bilinear (align_corners=True) theo công thức đã kiểm; `J_evo` (Sobel, λ = 1e-2, `w = min(24, 1 + x)`), nearest khi truyền, tách gradient giữa các bước.
- **Xong khi:** C9 (motion 0 giữ nguyên; motion nguyên dịch đúng; khớp `pysteps.extrapolation.semilagrangian.extrapolate` ≤ 1e-6); `J_evo = 0` khi dự báo trùng truth và motion hằng.
- **Kiểm:** `UT(tests/test_warp.py tests/test_evolution_loss.py)`.
- **Phụ thuộc:** — · **GPU:** 0.

#### M1-05 · NowcastNet-FT bước 1 + run · D (giao 26/10 theo yêu cầu user) · M
- **Làm:** fine-tune evolution network (lr khởi đầu 1e-4, batch 16 qua tích lũy); dựng model theo crop khi train, 512²/batch 1 khi chấm.
- **Xong khi:** C12 (lr = 0 → trùng zero-shot); run trong trần; `P` trên val (PMM M = 8).
- **Kiểm:** `UT(tests/test_nowcastnet_ft.py)` (@gpu).
- **Phụ thuộc:** M1-01, M1-04, M0-12 · **GPU:** 12 giờ + ~3 giờ chấm val.

#### M1-06 · NowcastNet-FT bước 2 (GAN) + run · D (giao 26/10 theo yêu cầu user) · M
- **Làm:** temporal discriminator (Ext. Data Fig. 1c, spectral norm), `J_gen = 6·J_adv + 20·J_pool` (k = 4, Q = max-pool 5 / stride 2), lr 3e-5 / 3e-6.
- **Xong khi:** loss D và G được log, không NaN; `P` trên val; nếu không ổn định thì giữ bước 1 (D-21) và ghi lý do.
- **Kiểm:** `UT(tests/test_discriminator.py)`.
- **Phụ thuộc:** M1-05 · **GPU:** 12 giờ + ~3 giờ chấm val.

#### M1-07 · Tích hợp STLDM · D (giao 26/10 theo yêu cầu user) · M
- **Làm:** clone commit `49b2348` (qua proxy); thử `.venv` torch 2.8, không được thì venv riêng (D-35); `shape_in (9,1,H,W)`, `shape_out (20,1,H,W)`, chuẩn hóa [0, 1]; chọn crop 256² hay 128² theo VRAM đo được; adapter.
- **Xong khi:** forward/backward chạy ở crop đã chọn; smoke 100 bước; adapter đúng contract trên 2 ca val; đo s/thành viên ở 512².
- **Kiểm:** `UT(tests/test_stldm_adapter.py)` (@gpu).
- **Phụ thuộc:** M1-01 · **GPU:** ~0,5 giờ.

#### M1-08 · Run STLDM + ~~chọn số bước DDIM ⚑~~ · H · ◐ ⚑ đóng 27/10 (D-42: 20 bước như bài gốc); run `stldm` trong hàng đợi sau b2
- **Làm:** train 12 giờ (`configs/train/stldm.toml`: crop 128², batch 2 × accum 2, chọn checkpoint trên `val_indep`); chấm M = 8, 20 bước DDIM trên `val_indep` (≈ 5 GPU-giờ) và lúc đóng băng trên `test_indep` (≈ 6 GPU-giờ) (D-41, D-42).
- **Vì sao từng ⚑:** với 20 bước, M = 8 trên test đủ 4.230 ca tốn ~50–60 GPU-giờ. Sau D-41 (chỉ `*_indep`), 20 bước vừa trần ≤ 15 GPU-giờ, nên không dò số bước.
- **Phụ thuộc:** M1-07 · **GPU:** 12 giờ train + ≈ 11 giờ eval.

**Checkpoint M1 (06/11):** mọi model M1 có `P` trên val, số tham số, VRAM, s/dự báo; ⚑ commit.

## M2 — Hướng B (30/10 → 07/11)

#### M2-01 · Loss L1 có trọng số + PCPSD · H · S
- **Xong khi:** L1 có trọng số = 0 khi trùng truth và chỉ tính trên `loss_mask`; PCPSD = 0 khi phổ trùng, tăng khi làm mờ (test bằng ảnh tổng hợp + lọc Gauss); khớp công thức SDIR (`docs/specs/notes/model-research.md`).
- **Kiểm:** `UT(tests/test_losses.py)` · **Phụ thuộc:** M1-01 · **GPU:** 0.

#### M2-02 · Run B1 · H — **GPU:** 12 giờ · **Phụ thuộc:** M1-03, M2-01
#### M2-03 · Run B2 (B1 + PCPSD); chọn B1 hay B2 theo `P` val · H — **GPU:** 12 giờ · **Phụ thuộc:** M2-02
- **Ghi chú 26/10:** hệ số PCPSD 0,001 (cấu hình 1/4), không phải 0,01 của SDIR: đo trên crop thật, với dự báo mờ cỡ B0 gradient của 0,01·PCPSD gấp 5,3 lần (trung vị) gradient của L1. Đo lại trên checkpoint giữa chừng của B1 trước khi B2 chạy.

#### M2-04 · B3: prior evolution + phần dư · D (thành phần `nhabe/models/b_parts.py`, giao 26/10) + H (nối vào ModelB, run) · M · ◐ code xong 26/10 (ModelB `prior`, chiếu 1×1 29→9 khung giữ translator của B0: 27,1 M tham số; checkpointing); smoke `b3_smoke` trong hàng đợi; run chờ chọn B1/B2
- **Làm:** E = `EvolutionNetwork` (khởi tạo MRMS), `ŷ = max(T⁻¹(T(x_evo) + Δ), 0)`, `λ_evo·J_evo`.
- **Xong khi:** với Δ = 0 output = `x_evo`; với E đóng băng và weights MRMS, `x_evo` trùng evolution của NowcastNet zero-shot; run 12 giờ, `P` val.
- **Kiểm:** `UT(tests/test_model_b.py)` · **Phụ thuộc:** M1-04, M2-03 · **GPU:** 12 giờ.

#### M2-05 · B4 = B: nhánh vượt ngưỡng + run seed 1 · D (`ExceedanceHead`, loss, giao 26/10) + H (nối, run) · S · ◐ code xong 26/10 (ModelB `exceedance`; harness chấm Brier/reliability của `exceedance_probs`); smoke `b4_smoke` trong hàng đợi
- **Xong khi:** BCE + Dice giảm trên smoke; `exceedance_probs` xuất cùng trường mưa (D-34); Brier/reliability trên val. · **Phụ thuộc:** M2-04 · **GPU:** 12 giờ.

#### M2-06 · B seed 2, 3 · H — **GPU:** 24 giờ · **Phụ thuộc:** M2-05

#### M2-07 · Báo cáo M2 (val) · H · S · ◐ công cụ xong 26/10: report có bảng ensemble/CRPS ghép cặp (D-32), Brier/reliability (D-34), RAPSD theo bước sóng (cả member 1), tốc độ (S8), ca suy biến; chờ run
- **Ghi chú 26/10:** P(B0) = 0 ở mọi checkpoint là hành vi thật của MSE trong không gian T (dự báo không đạt 10 mm/h từ +60 phút; đã kiểm trên crop train và ca val, không phải lỗi). Bảng M2 ghi rõ điều này, kèm CSI ≥1 mm/h và bias. Checkpoint B0 chọn lại bằng luật (P, CSI≥1, muộn hơn) qua `configs/train/b0_reselect.toml`.
- **Xong khi:** bảng ablation B0 → B4 có `P`, `P_QM`, bias, FAR, RAPSD, CI khối; kiểm tiêu chí M2 (B so với LK/S-PROG ở ≥10 mm/h, lead > 60 phút) trên val; `check-results` qua.
- **Phụ thuộc:** M2-06, M0-13 · **GPU:** ~1 giờ.

**Checkpoint M2 (07/11):** ⚑ commit; mốc kiểm tiến độ — trễ thì báo user ngay (D-24/D-27).

## M3 — Hướng A (03/11 → 10/11)

#### M3-01 · Head flow matching + lấy mẫu + PMM · D (giao 26/10 theo yêu cầu user) · M
- **Xong khi:** vận tốc oracle `(r − z)/(1 − t)` cho đúng `r` sau K bước Euler (vận tốc 0 cho mẫu = nhiễu, không phải `ŷ_B`); cùng seed → cùng ensemble; số tham số trong 5–20 M; VRAM đo ở crop 256².
- **Kiểm:** `UT(tests/test_model_a.py)` · **Phụ thuộc:** M2-05 · **GPU:** ~0,3 giờ.

#### M3-02 · Run A seed 1 (stage 2 rồi train chung) · H — **GPU:** 12 giờ + ~2 giờ chấm val
#### M3-03 · Run A-noprior · H — **GPU:** 12 giờ
#### M3-04 · A seed 2, 3 · H — **GPU:** 24 giờ
#### M3-05 · Ablation suy luận K ∈ {1, 4, 8, 16}, M ∈ {4, 8, 16} trên `val_indep` · H — **GPU:** ~3 giờ

#### M3-06 · Báo cáo M3 (val) · H · S
- **Xong khi:** A so với B: pooled CSI, RAPSD, CRPS, rank histogram, spread/skill, `P`/`P_QM`, bias (tiêu chí S5); `check-results` qua. · **Phụ thuộc:** M3-02…M3-05.

**Checkpoint M3 (10/11):** ⚑ commit; chốt "model chính" cho C (A nếu đạt S5, không thì B).

## M4 — Hướng C (05/11 → 11/11)

#### M4-01 · Đọc velocity CD2 + đặc trưng · D · M · ✅ xong 26/10 (13 kênh: sin, cos, dr, daz × 3 + đĩa phủ; tập ca có velocity ở file riêng)
- **Làm:** giải mã `v = png/100 − 100`, căn theo slot của ca, NaN ngoài vùng phủ; đạo hàm theo bán kính và theo phương vị; tập con ca có velocity cho cả ba tập.
- **Xong khi:** trường tổng hợp hội tụ/xoáy cho đúng dấu; số ca có velocity ghi vào manifest.
- **Kiểm:** `UT(tests/test_velocity.py)` · **Phụ thuộc:** M0-01.

#### M4-02 · Model C + run C-base và C · H (model, loop) + D (dữ liệu velocity: `VelocityCrops`, `velocity_windows`, `velocity_input`, xong 26/10) · S · ◐ code xong 26/10: ModelB `velocity` (13 khung đặt đầu input), `velocity`/`velocity_subset` trong TrainConfig, `init` + `load_init` (C khởi tạo từ model chính, kênh mới = 0, D: `c_init.py`); C và C-base train tiếp cùng số bước (lựa chọn (b))
- **Xong khi:** C-base (model chính train lại trên tập có velocity) và C cùng tập ca, cùng trần giờ; `P` val. · **Phụ thuộc:** M4-01, checkpoint M3 · **GPU:** 24 giờ.

#### M4-03 · Phân giai đoạn vòng đời + báo cáo M4 (val) · D (phân loại, xong 26/10: `nhabe/eval/lifecycle.py`, 12 test) + H (tách metric, báo cáo) · S · H phần tách metric xong 26/10: eval TOML `groups`, `daily_counts_by_group.npz`, report `combine`/`exploratory` (D-39), ghép cặp theo nhóm chỉ khi cùng phân nhóm
- **Xong khi:** phân loại khởi phát / phát triển / tan / ổn định theo SPEC §7.6 có test tổng hợp; metric tách theo giai đoạn, so sánh chính trên nhóm gộp khởi phát + phát triển (D-39); `check-results` qua. · **Phụ thuộc:** M4-02.

## D — Trục pretrain → fine-tune (08/11 → 11/11)

#### D-01 · Run pretrain và từ đầu ở 25% số ngày train · H
- **Xong khi:** hai run ≤ 6 giờ, cùng tập ngày (M0-03); bảng so với B (100%, pretrain). · **Phụ thuộc:** M0-03, M2-05 · **GPU:** 12 giờ.

## F — Đóng băng và chấm test (11/11 → 13/11)

#### F-01 · Đóng băng ⚑ · H · ◐ công cụ xong 26/10: `nhabe freeze` (config test + test_indep, checkpoint ghim theo sha256, eval đóng băng từ chối checkpoint đổi); còn chờ user chọn model
- **Làm:** config `frozen = true` cho mọi model (checkpoint, config, commit); user xác nhận tên các model được tuyên bố (B, A, C).
- **Vì sao ⚑:** test chỉ được chấm một lần (D-31).

#### F-02 · Chấm test một lần + xuất cho luận văn · H · ◐ công cụ xong 26/10: `nhabe export-thesis` (CSV + PNG từ JSON của report); P_QM test fit từ run val cùng model_id, không limit
- **Xong khi:** mọi model trong `test_access.log` đúng một lần; `metrics.json`, `speed.json`, `bootstrap.json`; `docs/results/thesis/` (CSV + PNG); `check-results` qua. · **Phụ thuộc:** F-01 · **GPU:** ~30 giờ.

## Bảng mốc

| Mốc | Task | Run train | GPU-giờ | Xong | Người làm |
|---|---|---|---|---|---|
| M0 | 13 | 0 | ~4 | 01/11 | D (4), H (9) |
| M1 | 8 | 4 | ~62 | 06/11 | H |
| M2 | 7 | 6 | ~73 | 07/11 | H |
| M3 | 6 | 4 | ~53 | 10/11 | H |
| M4 | 3 | 2 | ~24 | 11/11 | D (1), H (2) |
| D | 1 | 2 | ~12 | 11/11 | H |
| F | 2 | 0 | ~30 | 13/11 | H |
| **Tổng** | **40** | **18** | **~258** | | |

Số run: 18 (B0, NN-FT1, NN-FT2, STLDM, B1, B2, B3, B ×3, A ×3, A-noprior, C-base, C, D ×2). GPU 24/7 từ 30/10 với ~19 giờ dùng được/ngày → ~13,5 ngày → xong ~12–13/11; khoảng dư ~28% tới hạn đóng băng.

## Hàng đợi GPU dự kiến (không để GPU rảnh)

**Thực tế (D-38):** B0 chạy từ 14:33 26/10; `scripts/gpu_queue.sh` trên máy GPU nối tiếp: NN-FT1 ∥ chấm lại ZS → B1 → B2. Xem `bash scripts/gpu_queue.sh status`; dừng sau job hiện tại: `touch runs/queue/STOP`.

`30/10` B0 → `31/10` B1 → `01/11` NN-FT1 → `01–02/11` B2 → `02/11` B3 → `03/11` B (seed 1) → `03–04/11` NN-FT2 → `04/11` STLDM → `05–06/11` B seed 2, 3 → `06/11` A seed 1 → `07/11` A-noprior → `08–09/11` A seed 2, 3 → `09–10/11` C-base, C → `10/11` D ×2 → `11–13/11` chấm cuối. Thứ tự có thể đổi theo task code xong trước; quy tắc: luôn có run kế tiếp sẵn sàng trước khi run hiện tại kết thúc.

## Đường găng

Code là đường găng, không phải GPU: `M0-01 → M0-06 → M0-07 → M1-01 → M1-02 → (B0 chạy) → M2-01 → M1-04 → M2-04 → M2-05 → M3-01 → (A chạy) → M4-02 → F-01 → F-02`. Mỗi task code trên đường găng phải xong trước khi run đang chạy kết thúc. Việc song song: phiên D làm M0-02…M0-04, M4-01; phiên H làm pysteps (M0-11) và STLDM (M1-07) khi GPU đang bận.

## Rủi ro theo kế hoạch

| Rủi ro | Dấu hiệu | Ứng phó |
|---|---|---|
| s/iter thật chậm hơn ước | đo ở M1-02 (≤ 03/11) | chỉnh crop/batch trong trần 12 giờ; báo user nếu cần đổi D-27 |
| Code trễ làm GPU rảnh | hàng đợi trống > 4 giờ | kéo run khác lên (seed, D) |
| STLDM không chạy với torch 2.8 | lỗi import ở M1-07 | venv riêng (D-35) |
| GAN không ổn định | loss D sụp | giữ bước 1 (D-21) |
| Hai phiên sửa trùng file | git status lạ | ranh giới file ở mục Quy ước; nhắn trước khi chạm file của phiên kia |
