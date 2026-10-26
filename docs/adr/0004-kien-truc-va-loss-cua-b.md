# ADR-0004: Kiến trúc và loss của B

## Status
Proposed

## Date
2026-10-26

## Context
- B = backbone deterministic có prior evolution kiểu NowcastNet, loss weighted L1 + spectral, nhánh xác suất vượt ngưỡng (D-04). Backbone là SimVP-v2 và SimVP-v2 + MSE là hàng B0 (D-22). Code evolution dùng chung với NowcastNet-FT bước 1 (D-21). Model cũ không được port (D-25).
- Weights MRMS chỉ công bố cho generator; trong đó có `EvolutionNetwork` (9 → 20 cường độ + 20×2 motion), dùng làm khởi tạo được.
- PG-FMM: prior kém còn tệ hơn không có prior → phải có hàng ablation tách riêng phần prior.
- FACL (NeurIPS 2024) **thay** loss pixel, cần output sigmoid trên [0, 1], và làm CSI pixel giảm ở 4/9 cặp backbone–dataset; PCPSD (SDIR) là số hạng **cộng thêm** dựa trên log-phổ có trọng số. Chi tiết: `docs/specs/notes/model-research.md`.
- Loss có trọng số tăng CSI chủ yếu nhờ dự báo dư; chốt chặn bias ở SPEC §5.1.

## Decision
- **E (prior):** `EvolutionNetwork` của NowcastNet, khởi tạo từ weights MRMS (trục D so với khởi tạo ngẫu nhiên). Warp `grid_sample` bilinear khi train. Loss `J_evo` đúng như bài Nature (λ = 1e-2, Sobel, `w = min(24, 1 + x)`), nhân trọng số `λ_evo` trong loss tổng.
- **R (backbone):** SimVP-v2 gSTA, xuất 20 khung một lần, nhận `[T(x), T(x_evo)]` (29 kênh) và xuất phần dư Δ trong không gian `T`: `ŷ = max(T⁻¹(T(x_evo) + Δ), 0)`.
- **H (nhánh vượt ngưỡng):** conv 1×1 trên đặc trưng decoder của R → `p_k`, k ∈ {5, 10, 20} mm/h, loss BCE + Dice. Đây là loss phụ và sản phẩm xác suất (Brier/reliability). **Trường được chấm luôn là `ŷ`**, không bao giờ là ngưỡng hóa của `p_k`.
- **Loss pixel:** L1 có trọng số `w = min(24, 1 + y)` trên mm/h, chỉ trên `loss_mask`.
- **Spectral:** PCPSD cộng thêm vào L1 có trọng số (hàng B2); B3 dùng hàng tốt hơn trong {B1, B2} theo `P` trên val. FACL không chạy (D-27): nó thay loss pixel, cần output sigmoid và làm CSI pixel giảm ở 4/9 trường hợp đã báo cáo.
- Hệ số λ và lr chọn trên val trong ngân sách tối đa 4 cấu hình (SPEC §5.7).

## Alternatives Considered

### Earthformer làm backbone
- Bác: D-22 (không hơn SimVP-v2 trong MAG-Net, nặng hơn nhiều).

### Mạng motion từ model cũ
- Bác: D-25 (model cũ chỉ để tham khảo).

### Prior chỉ làm điều kiện, không cộng phần dư
- Ưu: backbone tự do hơn khi prior sai.
- Nhược: mất cấu trúc vật lý của prior; khó tách đóng góp của prior.
- Giữ làm cấu hình dự phòng trong ngân sách 4 cấu hình nếu B3 thua B2 trên val.

### Dùng ngưỡng hóa `p_k` làm dự báo cho CSI
- Bác: cho B một quy tắc quyết định tối ưu riêng cho CSI mà đối chứng không có (reviewer phản biện #6).

## Consequences
- B phụ thuộc code evolution của module `nowcastnet`; lỗi ở đó ảnh hưởng cả NowcastNet-FT lẫn B (test C9, C12 che chắn).
- E học ở lưới ~2 km của MRMS, còn ta dùng 1 km; fine-tune chung trên Nhà Bè là cách thích nghi, trục D đo lợi ích của khởi tạo này.
- Bảng ablation B có 5 hàng (B0, B1, B2, B3, B4); 3 seed chỉ cho B4 (D-27).

## Bổ sung (26/10, trước mọi kết quả)
- Translator gSTA của SimVP lớn lên theo số khung vào (29 khung: 79,5 M tham số thay vì 16,7 M). Một conv 1×1 chiếu 29·hid_S (42·hid_S với velocity) về 9·hid_S trước translator, nên B3/B4/C giữ đúng translator của B0–B2 (B3 = 27,1 M: SimVP 17,2 + E 8,9 + chiếu 1,1). Hàng B3 vì vậy chỉ thêm prior, không thêm dung lượng.
- Batch 2 ở crop 256² (batch 4 tràn VRAM ở B0); B3/B4 dùng activation checkpointing cho encoder và decoder.
- Kênh velocity của C (13 "khung") đặt ở ĐẦU input SimVP, vì skip của decoder lấy từ khung input cuối, phải giữ là `T(x)`/`T(x_evo)`. C khởi tạo từ model chính, trọng số mới bằng 0 (`nhabe/models/c_init.py`), nên C bắt đầu đúng bằng C-base.
- Prior khi train dùng đúng giá trị nearest như khi chấm; gradient tới chuyển động đi qua bản bilinear (straight-through). Thứ tự khung vào của R là [T(x_evo), T(x)], để skip của decoder vẫn là khung quan sát cuối như B0–B2; hàng B3 vì vậy chỉ thêm prior.
- Lịch lr: cosine theo tiến độ lớn hơn trong hai tiến độ, bước hoặc thời gian, để run bị trần giờ cắt vẫn anneal; trần giờ cộng dồn qua các lần resume.
