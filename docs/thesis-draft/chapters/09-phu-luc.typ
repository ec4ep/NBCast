#import "../lib.typ": *

= Phụ lục: tái lập kết quả

- Mã nguồn, config và quyết định: kho `nhabe-nowcast` (mọi quyết định thiết kế ghi trong `DECISIONS-nhabe-nowcast.md`,
  mã D-xx, kèm ngày và lý do).
- Mỗi run train ghi `meta.json` (config, phiên bản code, seed, GPU) và log JSONL; mỗi lần chấm ghi sha256 của tập ca,
  mask và checkpoint.
- Các bảng của chương 6 sinh từ `configs/report/thesis_final.toml` (val) và `configs/report/thesis_test.toml` (test)
  bằng `python -m nhabe report`, và được kiểm lại bằng `python -m nhabe check-results`. Các config đóng băng nằm trong
  `configs/eval/test/`; mọi lần truy cập test được ghi vào log chỉ-ghi-thêm.

= Phụ lục: CSI đầy đủ theo ngưỡng

#for (k, t) in ((0, "1"), (1, "5"), (3, "20")) {
  csi-table("val", ("persistence", "lk_b0", "nowcastnet_zs_2km", "nowcastnet_ft_gan", "b1", "b4", "b4_ctx",
    "b1_ctx_facl", "b1_ctx_facl_ens"),
    k: k, caption: [CSI ≥ #t mm/h theo lead (phút) trên val.])
}
