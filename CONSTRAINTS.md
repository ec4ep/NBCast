# Constraints — nhabe-nowcast

Last reviewed: 2026-10-26 — user duyệt cùng gói P1 (D-28…D-36)

Đọc file này trước khi viết code. **Không nới lỏng file này để một thay đổi qua được.** Siết chặt thì ghi bình thường; nới lỏng phải có dòng D-xx mới trong `DECISIONS-nhabe-nowcast.md`.

Mặc định đã chọn (constraint-driven, không phỏng vấn riêng): chặn ở floor và bất biến khoa học, chỉ cảnh báo ở ratchet; đo rồi giữ mức thay vì đặt số tự nghĩ; check nhanh ≤ 90 giây ở cuối task.

## Floor (luôn áp dụng)

- Không thêm comment tắt kiểm tra (`# noqa`, `# type: ignore`, `pytest.mark.skip`) nếu không ghi lý do ngay cạnh.
- Không để stub chưa làm trong đường chạy thật: `raise NotImplementedError`, `except: pass`, `TODO` thay cho phần cài đặt.
- Không xóa hay bỏ qua test mà không ghi lý do trong commit message.
- Không có secret, token, mật khẩu trong mã nguồn hay config.
- File này không bị nới lỏng trong cùng thay đổi với code đang trượt check.

Kiểm bằng: `bash scripts/floor_guard.sh` (chuyển thể từ `agent-skills` `constraint-driven-development/references/floor-guard.md`, chỉ quét diff), chạy cuối task.

## Bất biến khoa học (chặn — trượt là dừng)

| Mã | Quy tắc | Kiểm bằng | Chạy khi |
|---|---|---|---|
| C1 | Round-trip chuẩn hóa: `encode(decode(png)) == png` với mọi giá trị hợp lệ; `|decode(encode(R)) − R| ≤ 0,05` mm/h; `T⁻¹(T(R)) ≈ R` (rtol 1e-6); codec dự báo (`round(R·10)`, khác codec khung) round-trip riêng và kẹp `[0, 65535]` | `tests/test_codec.py` | cuối task |
| C2 | Adapter persistence cho contingency **trùng tuyệt đối** với persistence tính trực tiếp | `tests/test_persistence_baseline.py` | cuối task |
| C3 | Không event nào thuộc hai tập; mọi khung của event nằm trong ngày của tập; không event nào chạm ngày đệm; sha256 `events.csv` khớp manifest | `tests/test_splits.py` | cuối task + trước mỗi lần chấm |
| C4 | Một script chấm duy nhất: mọi số trong `docs/results/*.md` khớp `runs/eval/**/metrics.json` | `python -m nhabe check-results docs/results/` | trước khi báo mốc |
| C5 | Seed cố định và ghi lại: chấm hai lần cùng config → JSON giống hệt | `tests/test_eval_determinism.py` | cuối task |
| C6 | Không ghi đè weights hay dữ liệu gốc: mọi đường ghi phải nằm dưới `~/nhabe-nowcast/{runs,predictions,meta}` (hàm `assert_writable`; `meta/` chỉ do lệnh của `nhabe.data` ghi, bản local là gốc); sha256 `data/weights/nowcastnet.pt` = `cc2fe0f5d5769e370659ae09bec07fca232ddda3249f546868a324b347ed329e` trước và sau mỗi lần chạy | `tests/test_paths.py` + `scripts/run_bg.sh` (kiểm trước/sau) | mỗi lần chạy trên máy GPU |
| C7 | Không chọn gì trên test: dataset train/chọn checkpoint ném lỗi nếu được đưa split `test`; `nhabe eval --split test` chỉ chạy với config `frozen = true` và ghi thêm một dòng vào `runs/test_access.log` (D-31) | `tests/test_no_test_selection.py` | cuối task |
| C8 | Metric khớp trọng tài bên ngoài trên ví dụ nhỏ: H, M, F, R khớp bảng của pysteps `det_cat_fct_accum` (mảng **float64**, gọi với `thr − 1e-6` vì pysteps dùng `>`); FSS khớp pysteps `fss_*`; CRPS chuẩn khớp tích phân brute-force của CDF thực nghiệm, CRPS fair khớp giá trị tính tay (không dùng pysteps CRPS — tính thiếu khi có giá trị trùng) | `tests/test_metrics_vs_pysteps.py` | cuối task |
| C9 | Warp: motion 0 giữ nguyên ảnh (align_corners=True); motion nguyên dịch đúng ảnh ở vùng trong; khớp `pysteps.extrapolation.semilagrangian.extrapolate` trong 1e-6 trên ví dụ nhỏ | `tests/test_warp.py` | cuối task |
| C10 | Output mọi `Forecaster` đúng contract (shape, float32, hữu hạn, ≥ 0); sai thì `ForecastContractError` | `tests/test_contract.py` + kiểm tại biên harness | luôn |
| C11 | Hằng số của D-15 (lead, ngưỡng, chỉ số chính) và D-14 (split) bị ghim bằng test; đổi phải có D-xx mới | `tests/test_locked_constants.py` | cuối task |
| C12 | NowcastNet-FT với lr = 0, cùng noise → trùng output zero-shot | `tests/test_nowcastnet_ft.py` (@gpu) | trước khi báo M1 |
| C13 | Không ghép cặp hai run khác nguồn: bootstrap từ chối nếu sha256 của manifest ca, clutter mask, config chấm hoặc danh sách ca khác nhau | `tests/test_provenance.py` | luôn |

## Có số

| Chiều | Quy tắc | Kiểm bằng | Chạy khi |
|---|---|---|---|
| Lint | 0 lỗi | `$PY -m ruff check nhabe tests` trên máy GPU (ruff cài vào `.venv`, D-36) | cuối task, khi đã cài |
| Test nhanh | toàn bộ unit test ≤ 90 giây | `ssh gpu 'cd ~/nhabe-nowcast && $PY -m pytest -q -m "not gpu"'` (máy local chưa có numpy/pytest/uv) | cuối task |
| Coverage | `nhabe/data` và `nhabe/eval` ≥ 80% dòng | thêm `--cov=nhabe/data --cov=nhabe/eval` vào lệnh trên (pytest-cov trên máy GPU, D-36) | cuối task |
| VRAM | đỉnh khi train ≤ 10,5 GB (desktop chiếm ~1,3 GB) | `vram_peak_gb` trong log JSONL | mỗi run |

## Đo, chưa chặn (ratchet)

| Chỉ số | Hiện tại | Hướng |
|---|---|---|
| Thời gian chạy unit test | chưa có code | không tăng quá 90 giây |
| Coverage toàn `nhabe/` | chưa có code | không giảm |

## Exceptions

| ID | Quy tắc | Đường dẫn | Lý do | Người chịu trách nhiệm | Hết hạn |
|---|---|---|---|---|---|
| — | — | — | — | — | — |
