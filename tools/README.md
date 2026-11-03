# Công cụ radar Nhà Bè

Các script trong thư mục này chạy trên máy GPU `172.30.41.27`, trong thư mục `~/nowcastnet-rewritten`.
Thư viện radar được cài trong môi trường riêng `~/radar-tools/.venv`; NowcastNet dùng `.venv` của project.

| File | Việc làm |
|---|---|
| `radar_prep.py` | Đọc dữ liệu IRIS (RAW, PPI, MAX, CAPPI, vận tốc) từ thư mục hoặc thẳng từ file `.rar`/`.zip`, lọc nhiễu dạng tia, chuyển thành ảnh PNG 512×512 (1 km/ô) mỗi 10 phút và ghép event 29 khung cho NowcastNet |
| `run_radar_prep.sh` | Chạy `radar_prep.py` cho mọi nguồn trong một file danh sách, rồi tạo lại event |
| `nowcast_events.py` | Chạy NowcastNet trên các event, lưu dự báo theo tên event |
| `radar_viewer.py` | Web app xem dữ liệu và dự báo trên bản đồ |
| `run_radar_viewer.sh`, `radar-viewer.service`, `radar-viewer.desktop` | Chạy web app thành dịch vụ và tạo biểu tượng trong menu |
| `plot_iris.py` | Vẽ đúng ý nghĩa từng loại sản phẩm IRIS: `raw` (các sweep trên bản đồ, vận tốc, độ rộng phổ, hình học quét), `ppi`, `max` (mặt bằng + 2 panel chiếu theo độ cao), `rhi` (mặt cắt cự ly–độ cao, echo top), `vad` (khớp hình sin + mặt cắt gió thời gian–độ cao), `track`. Nhận loại tệp bằng header, không bằng đuôi (`NHB...RAWJTRA` là RAW, `NHB...MAXJVAD` là MAX). Chạy bằng `~/radar-tools/.venv`; phần đầu file mô tả cấu trúc byte của từng loại |

## Xử lý dữ liệu

```bash
cd ~/nowcastnet-rewritten
ls -1 ~/Desktop/nhabe/*.rar > logs/radar_prep.sources      # mỗi dòng một thư mục hoặc file nén
nohup nice -n 19 bash tools/run_radar_prep.sh logs/radar_prep.sources > logs/radar_prep.log 2>&1 &
tail -f logs/radar_prep.log
```

- Chạy lại thì những gì đã làm sẽ được bỏ qua; muốn thêm dữ liệu chỉ cần thêm dòng vào file danh sách.
- Kết quả ở `data/nhabe/`: `frames/<luồng>/...png`, `index/<luồng>.csv` (thống kê từng khung), `events/<luồng>/`,
  `index/errors.log` (file hỏng), `index/ignored.csv` (loại sản phẩm không phải bản đồ).
- Đổi tham số (công thức Z-R, kích thước lưới, tắt lọc nhiễu `--no-qc`, …) thì phải ghi ra thư mục đầu ra khác.
- `.rar` cần bản `7zz` chính thức ở `~/radar-tools/bin/7zz` (bản `7z` của Ubuntu không đọc được RAR).

## Chạy dự báo NowcastNet

```bash
.venv/bin/python tools/nowcast_events.py data/nhabe --stream NHB_CD1_cmax --top 300          # 300 event mưa nhiều nhất
.venv/bin/python tools/nowcast_events.py data/nhabe --stream NHB_CD1_cmax --start 2022-09-01 --end 2022-09-30
```

Khoảng 1,1 giây và 1,3 MB mỗi event. Dự báo đã có thì bỏ qua.

## Web app

Mở `http://localhost:5006/radar_viewer` trên máy GPU (hoặc biểu tượng "Radar Nhà Bè" trong menu ứng dụng),
hoặc `http://172.30.41.27:5006/radar_viewer` từ máy khác trong mạng.

```bash
systemctl --user status radar-viewer      # trạng thái
systemctl --user restart radar-viewer     # sau khi sửa radar_viewer.py
journalctl --user -u radar-viewer -f      # log
```

Cài lại dịch vụ trên máy khác: xem phần đầu `radar-viewer.service`.
