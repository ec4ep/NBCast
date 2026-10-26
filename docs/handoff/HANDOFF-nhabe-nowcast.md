# HANDOFF — nhabe-nowcast: xây model nowcasting mới cho radar Nhà Bè (B → A → C, trục D)

> **Ngày:** 2026-10-26 · **Người soạn:** phiên nghiên cứu (deep-research + dọn MRMS + chốt kế hoạch).
> **Trạng thái:** đã nghiên cứu và chốt hướng. **CHƯA có spec, CHƯA có code train.**
> **Việc của phiên nhận:** chạy lần lượt các prompt P0 → P5 ở §7. Mỗi phase dừng ở gate để user duyệt.
> **Nguồn chân lý:** `DECISIONS-nhabe-nowcast.md` (gốc repo) > file này > `RESEARCH-nhabe-nowcast-models.md`.

## 0. Cách dùng

1. Mở một phiên Claude Code mới ở `/home/tun/ecaep/nhabe-nowcast` (repo mới từ 26/10, D-17; trước đó là `/home/tun/ecaep/nowcastnet-rewritten`), rồi dán **P0** (§7). P0 và P1 đã xong ngày 26/10; phiên mới bắt đầu từ prompt của phase kế tiếp.
2. Sau mỗi phase, agent dừng và báo các artifact đã tạo. User duyệt xong thì dán prompt của phase kế tiếp.
3. Câu hỏi nào cần user quyết thì agent hỏi qua `/interview-me`, mỗi lần một câu, và ghi kết quả vào `DECISIONS-nhabe-nowcast.md` theo mẫu cuối file đó.
4. Skills, personas và checklists dùng bản **agent-skills 0.6.12** đã cài sẵn (plugin `agent-skills@addy-agent-skills`). Danh mục: `/home/tun/binhpt50/docs/backup/profilling/docs/skills/agent-skills.md`; đường dẫn cũ `/root/aidb-healthcheck/binhpt50/...` đã chuyển về đây. Checklists nằm tại `/home/tun/.claude/plugins/cache/addy-agent-skills/agent-skills/0.6.12/references/`.

## 1. Nhiệm vụ trong một đoạn

Luận văn thạc sĩ: thiết kế model nowcasting radar mới cho dữ liệu radar Nhà Bè (TP.HCM, một radar Vaisala IRIS, 07/2020 → 06/2023, 10 phút/khung). Model mới phải chính xác hơn với mưa to (≥10 mm/h) ở lead 10–180 phút, cho ảnh sắc nét hơn, và chạy được trên một RTX 3060 12 GB. Sau đó so sánh **công bằng** với NowcastNet (zero-shot và fine-tune), model cũ U-Net+Transformer của nhóm, pysteps (LK/S-PROG/STEPS), SimVP-v2/Earthformer và STLDM theo cùng một quy ước. Thứ tự đã chốt: **B** (deterministic + prior vật lý + loss spectral/balanced + nhánh xác suất vượt ngưỡng) → **A** (B + head residual flow matching, là model chính) → **C** (thêm Doppler velocity, tùy chọn Himawari). **D** là trục thí nghiệm pretrain → fine-tune và hiệu quả dữ liệu. Mỗi bước là một hàng ablation trong luận văn.

## 2. Bản đồ hệ thống & quy ước (đọc kỹ, có nhiều bẫy)

| Thứ | Ở đâu | Ghi chú |
|---|---|---|
| Repo local (CPU-only) | **`/home/tun/ecaep/nhabe-nowcast`** (git mới, nhánh `main`, D-17): code luận văn, DECISIONS, docs, `tools/` (chưa commit). `/home/tun/ecaep/nowcastnet-rewritten` giữ nguyên làm thư viện | Package `nowcastnet/` (trong repo thư viện) là bản rewrite NowcastNet, **chỉ có inference, không có code train**. |
| Máy GPU | `binh1@172.30.41.27`, SSH key `~/.ssh/id_ed25519_cpfs_ubuntu` (không PTY, không sudo) | RTX 3060 12 GB, RAM 15 GB, **máy dùng chung**: kiểm `nvidia-smi` trước khi train (26/10 có tiến trình khác dùng GPU 69%). Shell đăng nhập là **zsh**: chạy script bằng `ssh ... 'bash -s' < script.sh`. |
| Project trên máy GPU | `~/nowcastnet-rewritten` (**không phải git**, là bản rsync) | `Makefile` chỉ có trên máy GPU; target `remote-sync` chạy `rsync --delete` từ local nên sẽ **xóa file chỉ có trên máy GPU**. |
| Python env | `.venv` của project (Py 3.10, torch 2.8 + cu128) cho model; `~/radar-tools/.venv` cho wradlib/xradar/viewer | Internet chỉ qua proxy `http://proxy.hcm.fpt.vn:80`. |
| Dữ liệu đã xử lý | `~/nowcastnet-rewritten/data/nhabe/` | `frames/<luồng>/YYYYMMDD/<slot>.png`: uint16, giá trị = round((mm/h + 3) × 10), **0 = không có vùng phủ**; lưới 512², 1 km, chiếu azimuthal equidistant, hàng 0 là phía bắc (`grid.json`). `index/<luồng>.csv` có thống kê từng khung (cov20, cov35, max_dbz…). `events/<luồng>/<event>/` là 29 symlink (9 vào + 20 ra). `predictions/<luồng>/<event>.npz` là dự báo NowcastNet. |
| Các luồng | `NHB_CD1_hyb` (hybrid scan, **14.589 event**), `NHB_CD1_cmax` (13.993), `NHB_CD1_ppi` (15.432), `NHB_CD2_vel` (velocity, 93,6k khung), CD2_* (tầm 120 km, không đủ cho lưới 512) | Luồng dùng làm input/truth còn mở (**Q-01**). |
| Dữ liệu thô | `~/Desktop/nhabe/*.rar` (30 file) | Đọc thẳng bằng `radar_prep.py`; RAR cần `~/radar-tools/bin/7zz`. **Không giải nén ra Desktop.** |
| Weights NowcastNet | `data/weights/nowcastnet.pt`, sha256 bắt đầu bằng `cc2fe0f5d5769e37` | Không ghi đè. Bản capsule-layout: `~/nowcastnet-compare/capsule_layout.ckpt`. |
| Viewer | Service `systemctl --user ... radar-viewer`, http://172.30.41.27:5006/radar_viewer | Sửa `radar_viewer.py` xong phải restart service; các bẫy Bokeh/Panel ghi trong memory `radar-viewer-app`. |
| Model cũ | https://github.com/DATN-HCMUT-2026-NhaBeNowcast/NhaBeNowcast | U-Net + Transformer bottleneck (15×15 token), FiLM theo lead, 6→6 khung ở 360² dBZ chuẩn hóa, Charbonnier có trọng số + gradient loss; train trên Vertex AI/GCS. |

## 3. Fact đã verify (23–26/10) — dùng luôn, không cần kiểm lại

- 120.522 khung CD1 cmax: 40% có mưa (≥1% diện tích ≥20 dBZ), 17% có đối lưu (≥0,5% diện tích ≥35 dBZ). Trong khung mưa, vùng ≥35 dBZ chỉ chiếm **0,64% diện tích**, nên cần importance sampling và loss có trọng số.
- Thiếu dữ liệu 08/2020 → 01/2021, toàn bộ 07/2022, một phần 08–09/2022. Mùa mưa khoảng tháng 4/5 → 11.
- Các event chồng lấn nhau (bước 30 phút, dài 280 phút): ~14k event nhưng chỉ khoảng **1,5k cửa sổ độc lập**, nên phải chia split theo khối thời gian, có đệm.
- Còn clutter tĩnh sót lại: tháng 01/2022 không có khung mưa nào nhưng có 252 khung ≥45 dBZ, nên cần clutter map.
- NowcastNet zero-shot trên Nhà Bè chỉ ngang Lucas–Kanade (CSI ≥1 mm/h khoảng 0,6 ở +10 phút, 0,4 ở +60 phút); ở +10 phút ngưỡng ≥8 mm/h, persistence còn thắng.
- Ablation tiền xử lý 26/10 (`tools/ablation_preproc.py`, kết quả `data/nhabe/ablation_preproc.json`):
  - Lấp sector bị chắn giúp ở mọi ngưỡng.
  - Input hybrid và cmax cho CSI như nhau, nhưng cmax dự báo dư diện tích (bias 1,53 so với 1,24).
  - Pool lên 2 km giúp NowcastNet zero-shot một chút.
  - Mask no-data không ảnh hưởng tới pysteps.
- Velocity: CD1 có Nyquist 4 m/s (không dùng được); chỉ dùng CD2 (`index/no_vel_tasks.json`).
- Đĩa máy GPU: trống khoảng **316 GB** (26/10). MRMS đã bị xóa hoàn toàn (D-02).

## 4. Đọc trước khi làm (theo thứ tự)

1. `DECISIONS-nhabe-nowcast.md`: quyết định đã chốt và câu hỏi còn mở.
2. `docs/handoff/RESEARCH-nhabe-nowcast-models.md`: model đối chứng, hướng A/B/C/D, kế hoạch thí nghiệm §4, giao thức đánh giá §5. Đọc kỹ phần "Cập nhật sau ngày viết" ở đầu file.
3. `docs/handoff/research-digest-2026-10-23.txt`: bằng chứng nguyên văn kèm kết quả kiểm chứng. Chỉ tra khi cần trích dẫn hoặc nghi ngờ một con số.
4. `tools/README.md`, `tools/radar_prep.py` (hàm `events`, cách mã hóa PNG), `tools/nowcast_events.py` (cách nạp model và dataset), package `nowcastnet/` (kiến trúc, `InferenceConfig`, RadarDataset).
5. Memory của project (tự nạp): `gpu-host-172-30-41-27`, `nha-be-radar-data`, `thesis-nhabe-scope`, `preprocessing-research`, `nowcastnet-capsule-vs-rewritten`, `radar-viewer-app`.

## 5. Quyết định

Xem `DECISIONS-nhabe-nowcast.md`. Đã chốt D-01 → D-12; **không mở lại**. Còn mở Q-01 → Q-12. Phase 1 phải chốt ít nhất Q-01 → Q-08 và Q-10, Q-11 trước khi viết spec. Q-09 và Q-12 có thể để đến lúc cần.

## 6. Skills / Personas / Checklists theo phase

| Phase | Skills (gọi bằng Skill tool hoặc slash command) | Personas (Agent tool) | Reference checklists |
|---|---|---|---|
| P0 Khởi động | `agent-skills:using-agent-skills`, `agent-skills:context-engineering` | — | `definition-of-done.md` |
| P1 Discovery, Requirements & Design | `agent-skills:interview-me`, `agent-skills:idea-refine` (khi cần mở rộng phương án), `agent-skills:spec-driven-development` (`/agent-skills:spec`), `agent-skills:constraint-driven-development` (`/agent-skills:constraints`), `agent-skills:api-and-interface-design`, `agent-skills:documentation-and-adrs`, `agent-skills:source-driven-development`, `agent-skills:doubt-driven-development` | — (thiết kế chưa cần reviewer) | `definition-of-done.md` |
| P2 Task Breakdown | `agent-skills:planning-and-task-breakdown` (`/agent-skills:plan`) | `agent-skills:test-engineer` (soát chiến lược test và acceptance) | `definition-of-done.md`, `testing-patterns.md` (chỉ lấy nguyên tắc; ví dụ trong đó là JS) |
| P3 Implementation & Testing | `agent-skills:incremental-implementation` (`/agent-skills:build`), `agent-skills:test-driven-development` (`/agent-skills:test`), `agent-skills:debugging-and-error-recovery`, `agent-skills:performance-optimization` (đo trước khi tối ưu VRAM/throughput), `agent-skills:observability-and-instrumentation` (log train/eval), `agent-skills:git-workflow-and-versioning`, `agent-skills:context-engineering` (phiên dài) | `agent-skills:test-engineer` | `testing-patterns.md`, `performance-checklist.md` (phần đo đạc), `observability-checklist.md` |
| P4 Code Review & Thẩm định | `agent-skills:code-review-and-quality` (`/agent-skills:review`), `agent-skills:code-simplification` (`/agent-skills:code-simplify`), `agent-skills:doubt-driven-development` (soi kết luận khoa học), `agent-skills:security-and-hardening` (chỉ phần thao tác xóa/ghi đè đường dẫn và SSH/rsync) | `agent-skills:code-reviewer`, `agent-skills:test-engineer`, `agent-skills:security-auditor` (phạm vi hẹp, xem P4) | `definition-of-done.md`, `security-checklist.md` (mục destructive path operations), `orchestration-patterns.md` |
| P5 Deploy & Post-release | `agent-skills:shipping-and-launch` (`/agent-skills:ship`), `agent-skills:documentation-and-adrs`, `agent-skills:observability-and-instrumentation`, `agent-skills:git-workflow-and-versioning`, `agent-skills:deprecation-and-migration` (khi bỏ luồng/code cũ), `agent-skills:ci-cd-and-automation` (tùy chọn: test CPU trong `.github/`) | `agent-skills:code-reviewer` (soát lần cuối) | `definition-of-done.md`, `observability-checklist.md` |
| Chỉ khi sửa viewer | `agent-skills:frontend-ui-engineering`, `agent-skills:browser-testing-with-devtools` (nếu có Chrome DevTools MCP; không có thì dùng Playwright như memory `radar-viewer-app`) | — | `accessibility-checklist.md` (mức tối thiểu) |

Không dùng: `web-performance-auditor`, `/agent-skills:webperf` (không có web app production).
Quy tắc từ `orchestration-patterns.md`: **persona không gọi persona khác**; phiên chính điều phối và tổng hợp.

## 7. Quy trình prompt (dán lần lượt; mỗi prompt kết thúc ở gate)

### P0 — Khởi động phiên

```text
Bạn nhận handoff dự án nhabe-nowcast. Đọc theo thứ tự: DECISIONS-nhabe-nowcast.md,
docs/handoff/HANDOFF-nhabe-nowcast.md (toàn bộ), docs/handoff/RESEARCH-nhabe-nowcast-models.md.
Dùng skill agent-skills:using-agent-skills để xác nhận quy trình 5 phase ở §7, và
agent-skills:context-engineering để lập "context pack" ngắn: file nào cần đọc ở phase nào.
Kiểm tra (chỉ đọc) trạng thái máy GPU theo §2: df, nvidia-smi, số event mỗi luồng, sha256 weights.
Fact nào khác với §3 thì báo ra. KHÔNG sửa code, KHÔNG train.
Kết thúc bằng: tóm tắt 10 dòng, danh sách fact lệch (nếu có), và câu hỏi đầu tiên dự định hỏi ở P1.
DỪNG, chờ tôi duyệt.
```

### P1 — Discovery, Requirements & Design

```text
Phase 1. (1) Dùng /interview-me (agent-skills:interview-me) hỏi tôi các câu Q-01..Q-08, Q-10,
Q-11 trong DECISIONS-nhabe-nowcast.md: MỖI LẦN MỘT CÂU, kèm khuyến nghị và lý do. Mỗi câu tôi
trả lời, ghi ngay thành dòng D-xx mới. Không hỏi lại D-01..D-12.
(2) Sau khi đủ câu trả lời, dùng agent-skills:spec-driven-development viết
docs/specs/SPEC-nhabe-nowcast.md, gồm:
  - mục tiêu, phạm vi, non-goals;
  - data contract: luồng, mask no-data, clutter map, split có đệm, importance sampling;
  - evaluation contract theo D-10: metric, ngưỡng, lead, pooled CSI, FSS, RAPSD, CRPS, bootstrap,
    đo tốc độ;
  - interface adapter chung predict(x[9,H,W] mm/h) -> y[M,20,H,W] mm/h, định dạng lưu dự báo,
    và việc tính metric cộng dồn để không tràn đĩa;
  - kiến trúc B, A, C ở mức module, kèm bảng ablation dự kiến (mỗi hàng: thêm gì, so với hàng nào);
  - cây thư mục code mới, lệnh chạy, cách đồng bộ lên máy GPU an toàn;
  - ngân sách VRAM/GPU-giờ trên RTX 3060.
(3) Dùng agent-skills:api-and-interface-design cho interface adapter, dataset và eval;
agent-skills:source-driven-development để kiểm chứng API pysteps.verification
(det_cat_fct_*, fss_*, CRPS, rapsd) và PyTorch (grid_sample cho semi-Lagrangian) theo tài liệu
chính thức, có trích nguồn.
(4) Dùng agent-skills:constraint-driven-development viết CONSTRAINTS.md. Các bất biến bắt buộc:
round-trip chuẩn hóa; adapter persistence cho điểm trùng baseline; không có event nào thuộc
nhiều split; một script chấm duy nhất; seed cố định; không ghi đè weights hay dữ liệu gốc.
(5) Mỗi quyết định kiến trúc lớn (luồng dữ liệu, split, loss, pixel hay latent cho head A) ghi
thành ADR ở trạng thái Proposed trong docs/adr/ (agent-skills:documentation-and-adrs). Dùng
agent-skills:doubt-driven-development soi lại evaluation contract và split, tìm rò rỉ hoặc lỗi
metric trước khi chốt.
Không viết code model. Kết thúc: liệt kê artifact, các điểm cần tôi duyệt. DỪNG.
```

### P2 — Task Breakdown

```text
Phase 2. Dùng agent-skills:planning-and-task-breakdown, từ SPEC-nhabe-nowcast.md và
CONSTRAINTS.md, viết docs/specs/TASKS-nhabe-nowcast.md, chia theo mốc (milestone):
  M0 sửa dữ liệu (clutter map, mask, split, sampler) + benchmark harness (adapter, eval cộng dồn)
     + baseline: persistence, LK, S-PROG, STEPS, NowcastNet zero-shot ở 1 km và pool 2 km;
  M1 NowcastNet fine-tune (theo Q-07) + model cũ train lại + SimVP-v2/Earthformer + STLDM;
  M2 hướng B và ablation loss (MSE / balanced / FACL / PCPSD / nhánh phân lớp);
  M3 hướng A và ablation (có/không prior, conditioning hay cộng, số bước lấy mẫu, pixel hay
     latent, số thành viên ensemble);
  M4 hướng C (velocity CD2, sau đó Himawari nếu được duyệt);
  trục D (pretrain → fine-tune, đường cong 10/25/50/100%), ≥3 seed, bootstrap.
Mỗi task: dưới khoảng 1 ngày công, có acceptance criteria đo được, lệnh verify cụ thể (chạy được
trên CPU local hoặc trên máy GPU), phụ thuộc, ước lượng GPU-giờ và VRAM. Cho
agent-skills:test-engineer soát chiến lược test và acceptance của M0, M2; tổng hợp góp ý.
Đánh dấu task nào cần tôi duyệt trước (đụng dữ liệu gốc, chạy GPU dài hơn 4 giờ, dùng cloud).
Kết thúc: bảng mốc, đường găng. DỪNG.
```

### P3 — Implementation & Testing (lặp lại cho từng mốc M0 → M4)

```text
Phase 3, mốc <Mx>. Làm từng task trong TASKS-nhabe-nowcast.md theo
agent-skills:incremental-implementation: lát mỏng → test → verify → commit (theo
agent-skills:git-workflow-and-versioning, commit nhỏ, chỉ commit khi tôi cho phép push/commit).
Logic thuần (chuẩn hóa, mask, split, metric, warp semi-Lagrangian, adapter) làm theo
agent-skills:test-driven-development: test đỏ trước. Test bắt buộc:
  - round-trip encode/decode PNG ↔ mm/h;
  - adapter persistence cho điểm khớp baseline;
  - warp với motion bằng 0 giữ nguyên ảnh;
  - metric khớp pysteps trên ví dụ nhỏ;
  - không có event giao nhau giữa các split.
Train trên máy GPU:
  - kiểm nvidia-smi trước khi chạy; chạy nền bằng nohup/setsid, log vào logs/<run>.log;
  - log có cấu trúc (agent-skills:observability-and-instrumentation): loss, lr, VRAM đỉnh,
    s/iter, metric val;
  - đo trước rồi mới tối ưu VRAM (agent-skills:performance-optimization): crop 256², bf16,
    gradient checkpointing, gradient accumulation.
Gặp lỗi thì dùng agent-skills:debugging-and-error-recovery (reproduce → localize → reduce → fix
→ guard). Phiên dài thì dùng agent-skills:context-engineering để tóm tắt và cắt bớt ngữ cảnh.
Kết quả ablation của mốc ghi vào docs/results/<Mx>.md (bảng + lệnh tái lập + commit hash).
Gặp quyết định mới: /interview-me → thêm D-xx. DỪNG khi xong mốc, báo bảng kết quả.
```

### P4 — Code Review & Thẩm định (sau mỗi mốc, bắt buộc trước khi sang mốc tiếp)

```text
Phase 4, mốc <Mx>. (1) Chạy /agent-skills:review (agent-skills:code-review-and-quality) trên
diff của mốc. Song song, giao cho các persona (persona không gọi persona khác):
  - agent-skills:code-reviewer: review 5 trục;
  - agent-skills:test-engineer: độ phủ test, đảo một điều kiện để xem test có bắt được không;
  - agent-skills:security-auditor: chỉ soát lệnh xóa/ghi đè đường dẫn, SSH/rsync (--delete),
    và việc không đụng ~/Desktop/nhabe, data/weights, ~/Documents/ecaep/datn.
(2) Thẩm định khoa học bằng agent-skills:doubt-driven-development:
  - kiểm rò rỉ: thời gian event không giao nhau giữa các split; không chọn hyperparameter
    trên tập test;
  - sanity: ở +10 phút mọi model đã train ≥ persistence; bias tần suất ở 1 mm/h gần 1;
  - tách bạch: chênh lệch có khoảng tin cậy bootstrap không chứa 0; độ lệch giữa ≥3 seed;
  - so độ nét bằng RAPSD; với CSI cao, kiểm xem có phải do dự báo dư (bias/FAR) không;
  - mọi con số trong docs/results khớp với file JSON gốc.
(3) Nếu cần, dùng agent-skills:code-simplification (/agent-skills:code-simplify), giữ nguyên
hành vi. Đối chiếu definition-of-done.md và CONSTRAINTS.md.
Kết thúc: danh sách vấn đề theo mức độ (Critical/Important/Nit), đã sửa gì, kết luận
"đạt / chưa đạt" cho mốc. DỪNG.
```

### P5 — Deploy & Post-release (sau mỗi mốc đạt; lần chính là sau M3)

```text
Phase 5, mốc <Mx>. Dùng /agent-skills:ship (agent-skills:shipping-and-launch), hiểu
"release" là:
  - checkpoint đã đóng băng + config + commit hash + metric JSON + model card ngắn
    (data/models/<tên>/<phiên bản>/);
  - script inference cho model mới cùng định dạng predictions/<luồng>/<event>.npz như
    nowcast_events.py;
  - thêm model vào tab so sánh của viewer (restart service; kiểm bằng Playwright theo memory
    radar-viewer-app).
Rollback đã kiểm chứng: giữ checkpoint trước và một lệnh quay về (viewer trỏ lại model cũ).
Không xóa predictions cũ khi chưa được duyệt.
Sau release:
  - chạy lại toàn bộ benchmark bằng đúng script chấm, so với lần trước (regression);
  - theo dõi đĩa và GPU (observability-checklist);
  - cập nhật tools/README.md, docs/results, ADR từ Proposed sang Accepted
    (agent-skills:documentation-and-adrs);
  - xuất bảng và hình cho luận văn vào docs/results/thesis/ (CSV + PNG). KHÔNG sửa
    ~/Documents/ecaep/datn.
Nếu bỏ luồng/code cũ (ví dụ cmax → hyb) thì theo agent-skills:deprecation-and-migration.
Commit/push chỉ khi tôi đồng ý. Kết thúc: checklist ship đã tick, lệnh rollback, việc còn lại.
DỪNG.
```

## 8. Mốc và tiêu chí xong (khung; chi tiết do P2 viết)

| Mốc | Xong khi |
|---|---|
| M0 | Harness chấm chạy được trên toàn tập test; adapter persistence khớp baseline; bảng baseline (persistence, LK, S-PROG, STEPS, NowcastNet zero-shot 1 km và 2 km) có khoảng tin cậy bootstrap |
| M1 | NowcastNet fine-tune, model cũ, SimVP-v2/Earthformer, STLDM đều được chấm cùng harness; có số tham số, VRAM, s/forecast |
| M2 | B thắng LK/S-PROG ở ≥10 mm/h với lead >60 phút (CI không chứa 0), hoặc ghi rõ là không thắng; có bảng ablation loss |
| M3 | A thắng B về pooled CSI / RAPSD / CRPS mà không làm bias xấu đi; ensemble được hiệu chuẩn (rank histogram) |
| M4 | Ablation có/không velocity, tách theo giai đoạn khởi phát / phát triển / tan |
| D | Đường cong hiệu quả dữ liệu và so sánh train từ đầu với pretrain → fine-tune |

## 9. Gates

**Hỏi trước (Ask first):**
- Chạy GPU dài hơn 4 giờ, hoặc khi GPU đang có tiến trình khác.
- Dùng cloud.
- Tạo dữ liệu mới lớn hơn 20 GB.
- Chạy lại `radar_prep` trên toàn bộ dữ liệu.
- Đổi luồng dữ liệu hoặc split sau khi đã chốt.
- Commit hoặc push.
- Sửa Makefile hay dùng `make remote-sync` (có `rsync --delete`).
- Cài package mới vào `.venv` (qua proxy).

**Không bao giờ (Never):**
- Ghi đè hoặc xóa `data/weights/nowcastnet.pt`, `~/Desktop/nhabe/*.rar`, `data/nhabe/frames|index|events`.
- Đụng `~/Documents/ecaep/datn/`.
- Tải lại MRMS.
- Chọn hyperparameter trên tập test.
- So số liệu chép từ bài báo với số tự chạy trong cùng một bảng.
- Dùng `pkill -f` qua SSH (sẽ giết luôn shell của chính nó).
- Giải nén `.rar` ra Desktop.

## 10. Artifact sẽ sinh ra

`DECISIONS-nhabe-nowcast.md` (cập nhật liên tục) · `docs/specs/SPEC-nhabe-nowcast.md` · `CONSTRAINTS.md` · `docs/adr/*.md` · `docs/specs/TASKS-nhabe-nowcast.md` · code mới (vị trí theo Q-05) + `tests/` · `docs/results/M*.md` + JSON · `data/models/...` trên máy GPU · `docs/results/thesis/`.
