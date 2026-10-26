# Nháp chương Phương pháp — Giao thức đánh giá

> Nháp để chép vào luận văn (không phải file luận văn). Nguồn: SPEC §5, DECISIONS D-15, D-28…D-33, D-39, D-40,
> ADR-0003, code `nhabe/eval/`. Trích dẫn có dấu [kiểm] cần đối chiếu lại tài liệu gốc trước khi nộp.
> Số liệu kết quả không có ở đây: mọi con số kết quả lấy từ `docs/results/` (CONSTRAINTS C4).

## 1. Nguyên tắc chung

Mọi model, kể cả các đối chứng, được chấm bởi **một chương trình duy nhất** (`python -m nhabe eval`). Chương trình nhận một dự báo 20 khung (10…200 phút) cho mỗi ca, so với khung radar quan sát, và cộng dồn số đếm theo từng ngày lịch. Không có con số nào trong luận văn được tính lại bằng tay hay bằng notebook. Các bảng được sinh tự động từ thư mục kết quả, và một lệnh kiểm tra (`check-results`) sinh lại từng bảng để phát hiện mọi chỉnh sửa tay.

Giao thức được chốt **trước** khi có kết quả nào của model đề xuất: chỉ số chính, ngưỡng, lead, tập ca, cách tính khoảng tin cậy và cách xử lý trường hợp hoà đều được ghi lại kèm ngày (DECISIONS) trước khi chạy.

## 2. Tập ca chấm

- **Tập ca không nhìn tương lai (D-28).** Một ca là một cửa sổ 29 khung (9 khung vào, 20 khung ra) bắt đầu ở phút :00 hoặc :30, có đủ 29 khung với tỉ lệ pixel hợp lệ ≥ 0,5. Tập ca **không** được lọc theo lượng mưa. Lọc theo mưa, như danh sách event cũ đòi ≥ 20/29 khung có mưa, sẽ loại các ca mưa tan và gần như mọi ca khởi phát; khi đó FAR thấp giả tạo và model "giữ mưa" được thưởng. Số ca: `test_cases` 4.230, `val_cases` 3.373.
- **Tập con độc lập** `test_indep` (427 ca) và `val_indep` (353 ca): chọn tham lam từ ca sớm nhất sao cho hai ca cách nhau ≥ 290 phút, tức không có khung nào dùng chung. Dùng cho các metric tốn kém hoặc cần mẫu độc lập: CRPS, rank histogram, spread/skill, RAPSD.
- **Vùng chấm và mask (D-33).** Chỉ chấm trên ô 384 × 384 km ở tâm radar, tại pixel có phủ radar, không thuộc vùng được lấp bằng CMAX, và không thuộc 7 pixel clutter cố định (`eval_mask`).

## 3. Ngưỡng, lead và chỉ số chính

- Ngưỡng 1 / 5 / 10 / 20 / 30 mm/h (≈ 23,0 / 34,2 / 39,0 / 43,8 / 46,6 dBZ theo Marshall–Palmer); 50 mm/h chỉ ở phụ lục. Mọi ngưỡng là **≥**: truth là bội số 0,1 mm/h nên giá trị đúng bằng ngưỡng xảy ra thường xuyên.
- **Chỉ số chính (D-15):** `P = (1/12) Σ_{l=7..18} CSI_l(≥10 mm/h)`, tức CSI ở mưa to, trung bình trên các lead +70…+180 phút. Contingency (hit, miss, false alarm) được cộng dồn trên toàn tập ca rồi mới chia, không lấy trung bình CSI của từng ca.
- **Chốt chặn bias (D-30).** Ở lead dài, một dự báo vẽ dư mưa có thể tăng CSI một cách giả tạo (Baldwin & Kain, 2006 [kiểm]). Vì vậy một model chỉ được tính là "thắng" khi cả `P` lẫn `P_QM` đều có khoảng tin cậy của hiệu không chứa 0. `P_QM` là `P` tính lại sau khi khớp phân vị (quantile mapping) phân phối dự báo của từng model, từng lead, về phân phối quan sát. Ánh xạ được fit trên val, trên lưới 0,1 mm/h; trên val, `P_QM` là in-sample và được ghi rõ như vậy. Vì ánh xạ phân vị đơn điệu, số hit/miss/false alarm sau ánh xạ suy ra được trực tiếp từ hai histogram lưu theo ngày (histogram dự báo, và histogram dự báo tại các pixel quan sát ≥ 10 mm/h), nên không phải chạy lại model.

## 4. Các metric phụ

| Metric | Cách tính | Tập ca |
|---|---|---|
| CSI, POD, FAR, frequency bias | cộng dồn H/M/F trên `eval_mask` | `test_cases` |
| Pooled CSI 4 km, 16 km | max-pool k × k, stride k (theo CasCast, DiffCast, PreDiff [kiểm]), ngoài mask đặt 0; phụ lục stride k/4 | `test_cases` |
| FSS | cửa sổ 1, 5, 9, 17 km, tổng cộng dồn rồi mới chia | `test_cases` |
| Lượng mưa 1 giờ | tổng lead 1–6, 7–12, 13–18; MAE, CSI ≥ 10 và ≥ 20 mm | `test_cases` |
| RAPSD | cửa sổ 256 km ở tâm, Tukey α = 0,25; tỉ số phổ dự báo/quan sát theo bước sóng 4–64 km | `test_indep` |
| CRPS (fair) | dạng đóng, chia m(m − 1); dự báo điểm thì CRPS = MAE | `test_indep` |
| Rank histogram, spread/skill | phá thế hoà ngẫu nhiên (Hamill, 2001 [kiểm]); spread/skill nhân √((M+1)/M) | `test_indep` |
| Brier, reliability | xác suất vượt 5/10/20 mm/h: nhánh phân lớp của B, tỉ lệ thành viên của ensemble | `test_cases` |

**Model ensemble (D-32).** Các metric phân loại được tính trên probability-matched mean (PMM) tính trong `eval_mask`, kèm CSI trung bình theo thành viên. Mọi ensemble trong bảng chính dùng M = 8 thành viên. RAPSD được báo cho cả PMM lẫn thành viên 1, vì phép lấy trung bình tự nó làm mờ phổ.

**Kiểm tra cài đặt.** Contingency, FSS và RAPSD được viết lại thay vì gọi pysteps, vì pysteps dùng `>` cho contingency và coi NaN là "không mưa". Mỗi metric được đối chiếu với pysteps 1.18 trong test tự động; pysteps được dùng làm "trọng tài" với ngưỡng trừ 1e-6. CRPS của pysteps tính thiếu khi quan sát trùng giá trị một thành viên (rất hay gặp với mưa = 0), nên dùng dạng đóng và kiểm bằng tích phân số.

## 5. Ý nghĩa thống kê

- Số đếm được lưu theo **ngày lịch**: mảng [số ngày × 20 lead × 6 ngưỡng × 4], kể cả ngày khô (toàn 0).
- **Block bootstrap vòng (D-29, D-40).** Các ngày trong cùng đợt mưa tương quan với nhau, nên lấy mẫu lại theo khối 5 ngày liên tiếp, khối được phép vòng từ ngày cuối về ngày đầu (Politis & Romano, 1992 [kiểm]) để mọi ngày có cùng trọng số kỳ vọng. 10.000 lần lặp, seed 0, khoảng phân vị 95 %; kiểm độ nhạy với khối 3 và 7 ngày. Mỗi thống kê là tỉ số của tổng trên mẫu lặp, không phải trung bình các tỉ số theo ngày. Mẫu lặp nào có thống kê không xác định (ví dụ 0/0 khi không có sự kiện) được đếm và làm CI thành không xác định, không bị lặng lẽ bỏ qua.
- **Ghép cặp.** Hiệu giữa hai model dùng cùng trọng số ngày trong mỗi mẫu lặp. Hai run chỉ được ghép khi đã chấm cùng tập ca, cùng mask và cùng cấu hình chấm (so bằng sha256); ngược lại chương trình từ chối.
- Kèm theo mỗi hiệu: tự tương quan bậc 1 của hiệu theo ngày (chỉ các cặp cách đúng 1 ngày), và tỉ phần H + M + F nằm ở 5 ngày lớn nhất, để thấy kết quả phụ thuộc vào vài đợt mưa đến mức nào.

## 6. Kỷ luật dùng tập test (D-31)

- Mọi lựa chọn trong quá trình phát triển (siêu tham số, hướng B/A/C, checkpoint) chỉ dựa trên **val**.
- **Chọn checkpoint:** giữa checkpoint tốt nhất khi theo dõi trên `val_indep` và checkpoint cuối, chọn theo `P` trên toàn `val_cases`; hoà thì theo CSI ≥ 1 mm/h trên cùng các lead, hoà nữa thì lấy checkpoint muộn hơn.
- **Ngân sách tuning như nhau:** tối đa 4 cấu hình mỗi model học được, 3 seed cho hàng chính (B, A); lưới nhỏ cố định cho pysteps (LK `buffer_mask` ∈ {0, 10}; S-PROG/STEPS số tầng cascade ∈ {6, 8} × bậc AR ∈ {1, 2}).
- **Đóng băng:** mỗi model được tuyên bố trong luận văn được đóng băng bằng một config ghim checkpoint theo sha256, trên code đã commit. Test chỉ được chấm **một lần** cho mỗi model đóng băng; mọi lần truy cập test được ghi vào một log chỉ-ghi-thêm. Với test, `P_QM` dùng ánh xạ phân vị fit trên run val của đúng model và đúng checkpoint đó.

## 7. Phân tích theo giai đoạn vòng đời (cho hướng C, D-39)

Mỗi ca được gán một giai đoạn từ diện tích echo ≥ 35 dBZ trong ô 240 km ở tâm: khởi phát, phát triển, tan hoặc ổn định. Giai đoạn dùng tương lai quan sát, nên chỉ để phân tầng kết quả, không model nào được thấy. So sánh chính của hướng C (có và không có velocity) được chốt trước trên nhóm gộp "khởi phát + phát triển". Nhóm "khởi phát" riêng chỉ là hàng thăm dò: có CI nhưng không dùng để kết luận, vì val chỉ có 58 ca khởi phát trên 28 ngày.

## 8. Tốc độ và tài nguyên

Số tham số; VRAM đỉnh; giây/dự báo ở batch 1, lưới 512², trên RTX 3060 (5 lần khởi động, trung vị của 50 lần, đồng bộ CUDA trước khi bấm giờ); model ensemble báo thêm giây/thành viên. pysteps đo trên CPU, ghi số luồng và tải máy lúc đo.
