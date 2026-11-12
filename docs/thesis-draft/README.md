# Bản nháp luận văn (gửi giảng viên hướng dẫn)

Bản nháp Typst của toàn bộ luận văn, viết ngày 03/11/2026. Đây **không** phải thư mục luận văn chính thức
(`~/Documents/ecaep/datn` vẫn khóa theo D-12): học viên tự chép các chương sang template chính thức.

- `main.typ`: trang bìa, tóm tắt, mục lục, các chương, tài liệu tham khảo.
- `lib.typ`: hàm đọc số và dựng bảng. **Mọi số kết quả** đọc từ `docs/results/thesis_final.json` (val) và `docs/results/thesis_test.json` (test), báo cáo do
  harness sinh từ thư mục chấm điểm (CONSTRAINTS C4). Không gõ số kết quả bằng tay vào các chương.
- `chapters/`: nội dung. Khung xanh `#prelim[...]` là kết quả sơ bộ trên val; khung vàng `#pending[ngày][...]` là phần
  đang chạy, ghi giả thuyết chốt trước. Dấu † (`#cvk`) là số trích từ bài báo chưa đối chiếu bản gốc.
- `refs.bib`: các mục có note "cần bổ sung" mới chỉ có mã arXiv/DOI.

## Biên dịch

```
typst compile --root docs docs/thesis-draft/main.typ
```

`--root docs` là bắt buộc: bản nháp đọc JSON và hình trong `docs/results/`. Trình soạn thảo có thể báo
"path would escape the package root" ở từng chương nếu mở chương như file gốc; biên dịch từ `main.typ` thì không lỗi.

## Cập nhật khi các run kết thúc

1. Thêm run mới vào `configs/report/thesis_prelim.toml` (ví dụ `runs/eval/b4/val_indep`, các seed B4, trục D, C).
2. Trên máy GPU: `python -m nhabe report configs/report/thesis_prelim.toml` rồi
   `python -m nhabe export-thesis runs/reports/thesis_prelim/thesis_prelim.json`.
3. Ở máy local: `bash scripts/fetch_results.sh thesis_prelim` (chép JSON, MD và hình về `docs/results/`).
4. Thay các khung `#pending` tương ứng bằng văn bản và bảng (dùng các hàm trong `lib.typ`), biên dịch lại.
5. Sau khi chấm test (F-02): tạo báo cáo test riêng và thay khung "Kết quả trên tập test" ở chương 6.
