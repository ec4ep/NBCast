# ADR-0005: Head generative của A là conditional flow matching trên pixel

## Status
Proposed

## Date
2026-10-26

## Context
- A = B + head residual flow matching nhỏ, ít bước lấy mẫu, điều kiện theo prior và khung quá khứ (D-05). Đây là model chính.
- Autoencoder của CasCast làm mất thông tin chính ở cường độ cao — đúng vùng luận văn quan tâm.
- PG-FMM và exPreCast cho thấy điều kiện theo khung quá khứ là quan trọng; ablation của DiffCast cho thấy train chung tốt hơn đóng băng backbone, và bỏ MSE làm CSI tụt dưới SimVP.
- Chỉ có một RTX 3060 12 GB; DiffCast cần 33,8 GB ở 128² nên không áp dụng nguyên được.

## Decision
- Head G là U-Net nhỏ (5–20 M tham số) trên **pixel**, học phần dư `r = T(y) − T(ŷ_B)` bằng conditional flow matching đường thẳng (`z_t = (1−t)ε + t·r`, đích vận tốc `r − ε`), điều kiện `c = [T(x), T(ŷ_B), T(x_evo)]`.
- Train trên crop 256²: G với B đóng băng, sau đó fine-tune chung `L_B + λ_fm·L_FM`.
- Suy luận: Euler K = 8 bước, M = 8 thành viên; CSI chấm trên probability-matched mean.
- Không chạy biến thể latent (D-27); lý do chọn pixel nêu ở Context được ghi trong luận văn thay cho hàng ablation.

## Alternatives Considered

### Latent diffusion/flow (kiểu CasCast, STLDM, FlowCast)
- Ưu: rẻ hơn ở độ phân giải cao.
- Nhược: autoencoder mất cường độ cao; phải train thêm một autoencoder.
- Bác; không chạy làm ablation (D-27).

### Diffusion nhiều bước (DDPM/DDIM)
- Nhược: chậm khi suy luận; FlowCast cho thấy CFM 1 bước tốt hơn DDIM 100 bước.
- Bác.

### GAN như NowcastNet
- Nhược: train kém ổn định; trùng hướng với đối chứng NowcastNet-FT.
- Bác: flow matching tách biệt rõ với NowcastNet về mặt phương pháp.

## Consequences
- Có ensemble → phải báo CRPS, rank histogram, spread/skill; rủi ro thiếu phân tán.
- Chi phí suy luận ≈ M × K lần gọi G; đo và báo theo từng thành viên.
- Kích thước G chốt theo VRAM đo được ở lần chạy đầu (≤ 10,5 GB, CONSTRAINTS).
