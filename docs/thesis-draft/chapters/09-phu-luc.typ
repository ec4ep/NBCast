#import "../lib.typ": *

= Phụ lục: tái lập kết quả

- Mã nguồn, config và quyết định: kho `nhabe-nowcast` (mọi quyết định thiết kế ghi trong `DECISIONS-nhabe-nowcast.md`,
  mã D-xx, kèm ngày và lý do).
- Mỗi run train ghi `meta.json` (config, phiên bản code, seed, GPU) và log JSONL; mỗi lần chấm ghi sha256 của tập ca,
  mask và checkpoint.
- Các bảng của chương 6 sinh từ `configs/report/thesis_prelim.toml` bằng `python -m nhabe report`, và được kiểm lại bằng
  `python -m nhabe check-results`.

= Phụ lục: CSI đầy đủ theo ngưỡng

#for (k, t) in ((0, "1"), (1, "5"), (3, "20")) {
  csi-table("val", ("persistence", "lk_b0", "nowcastnet_zs_2km", "nowcastnet_ft_gan", "b1", "b3", "b4", "b4_ctx"),
    k: k, caption: [CSI ≥ #t mm/h theo lead (phút) trên val.])
}
