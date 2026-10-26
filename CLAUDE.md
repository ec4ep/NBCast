# nhabe-nowcast — quy tắc cho agent

Đề tài: **Short-term rainfall forecasting based on radar imagery** (radar Nhà Bè). Hạn cứng 26/11/2026.

## Đọc trước khi làm
1. `DECISIONS-nhabe-nowcast.md` — nguồn chân lý cao nhất; không mở lại quyết định đã chốt.
2. `docs/specs/SPEC-nhabe-nowcast.md` — chỉ đọc mục của module đang làm.
3. `CONSTRAINTS.md` — đọc trước khi viết code. Không nới lỏng file này để một thay đổi qua được.
4. `docs/adr/` — lý do của các quyết định kiến trúc.
5. `docs/handoff/HANDOFF-nhabe-nowcast.md` — quy trình P0–P5 và các cổng duyệt.
6. `docs/specs/TASKS-nhabe-nowcast.md` — **task list duy nhất** của dự án (thay cho `tasks/todo.md` mặc định của agent-skills); đánh dấu ✅ khi xong.

## Môi trường
- Máy local chỉ có CPU và chưa có môi trường Python cho dự án (không numpy/pytest/uv): unit test chạy trên máy GPU, `ssh … 'cd ~/nhabe-nowcast && ~/nowcastnet-rewritten/.venv/bin/python -m pytest -q -m "not gpu"'`.
- Máy GPU `binh1@172.30.41.27`, key `~/.ssh/id_ed25519_cpfs_ubuntu`, không PTY, shell đăng nhập là zsh → chạy script bằng `ssh … 'bash -s' < script.sh`. RTX 3060 12 GB **dùng chung**: kiểm `nvidia-smi` trước khi train. Internet chỉ qua proxy `http://proxy.hcm.fpt.vn:80`.
- Code trên máy GPU ở `~/nhabe-nowcast/`, chỉ đồng bộ bằng `scripts/sync_gpu.sh`. Dữ liệu **chỉ đọc** ở `~/nowcastnet-rewritten/data/nhabe/`. Python: `~/nowcastnet-rewritten/.venv/bin/python`.
- `/home/tun/ecaep/nowcastnet-rewritten` là thư viện (`import nowcastnet`): không sửa.

## Quy ước
- Python 3.10, PyTorch thuần, config TOML, log JSONL + `meta.json`, test bằng pytest.
- Giữa các module, đơn vị luôn là mm/h; `NaN` = không có dữ liệu.
- Mọi con số cho luận văn chỉ sinh từ `python -m nhabe eval`.

## Không bao giờ
Ghi đè/xóa `data/weights/nowcastnet.pt`, `~/Desktop/nhabe/*.rar`, `data/nhabe/frames|index|events`; ghi vào `~/nowcastnet-rewritten`; đụng `~/Documents/ecaep/datn`; tải lại MRMS; chọn hyperparameter trên test; `pkill -f` qua SSH; commit/push khi user chưa đồng ý.
