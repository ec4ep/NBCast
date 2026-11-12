// Bản nháp luận văn gửi giảng viên hướng dẫn (03/11/2026, cập nhật 12/11/2026 sau khi chấm test). Không phải file trong ~/Documents/ecaep/datn:
// học viên tự chép các chương sang template chính thức. Mọi số kết quả đọc từ docs/results/thesis_prelim.json.
// Biên dịch: typst compile --root docs docs/thesis-draft/main.typ (xem README.md)

#import "lib.typ": *

#set document(title: "Dự báo mưa ngắn hạn 0–3 giờ cho radar Nhà Bè — bản nháp")
#set page(paper: "a4", margin: (x: 2.5cm, y: 2.5cm), numbering: "1")
#set text(font: ("Liberation Serif", "Noto Serif"), size: 12pt, lang: "vi")
#set par(justify: true, leading: 0.75em, first-line-indent: (amount: 0em))
#set heading(numbering: "1.1.")
#show heading.where(level: 1): it => { pagebreak(weak: true); v(1em); text(size: 16pt, it); v(0.6em) }
#show heading.where(level: 2): it => { v(0.6em); text(size: 13pt, it); v(0.3em) }
#show heading.where(level: 3): it => { v(0.4em); text(size: 12pt, it); v(0.2em) }
#set figure(gap: 0.6em)
#show figure.caption: set text(size: 10pt)
#show figure.where(kind: table): set figure.caption(position: top)
#set table(inset: 4pt)
#set math.equation(numbering: "(1)")

// ---------------- trang bìa
#align(center)[
  #v(2cm)
  #text(size: 13pt)[LUẬN VĂN THẠC SĨ — BẢN NHÁP GỬI GIẢNG VIÊN HƯỚNG DẪN]
  #v(2.5cm)
  #text(size: 20pt, weight: "bold")[Dự báo mưa ngắn hạn 0–3 giờ cho radar Nhà Bè\ bằng học sâu kết hợp prior vật lý]
  #v(0.6cm)
  #text(size: 14pt)[và đánh giá công bằng với các phương pháp hiện đại]
  #v(3cm)
  #text(size: 12pt)[
    Học viên: [Họ tên học viên] \
    Giảng viên hướng dẫn: [Họ tên giảng viên] \
    #v(0.4cm)
    Bản nháp cập nhật ngày 12/11/2026 — đã có kết quả trên tập test
  ]
  #v(2cm)
  #block(width: 85%, inset: 10pt, stroke: 0.5pt + gray)[
    #set align(left)
    #set text(size: 10pt)
    *Cách đọc bản nháp này.* Các mô hình được đóng băng ngày 12/11/2026 và tập test được chấm một lần ngay sau đó;
    kết quả chính thức ở mục "Kết quả trên tập test" của chương 6, các mục còn lại của chương 6 là kết quả trên
    validation dùng để chọn mô hình. Không có con số kết quả nào được ước đoán: mọi bảng kết quả sinh tự động từ thư
    mục chấm điểm. Số liệu trích từ bài báo khác có dấu #cvk là chưa đối chiếu lại bản gốc. Bản luận văn đầy đủ
    (template của trường) được hoàn thiện song song và dùng cùng số liệu.
  ]
]

#pagebreak()
#heading(numbering: none, outlined: false)[Tóm tắt]
#include "chapters/00-tom-tat.typ"

#pagebreak()
#outline(depth: 2, indent: auto)

#include "chapters/01-mo-dau.typ"
#include "chapters/02-tong-quan.typ"
#include "chapters/03-du-lieu.typ"
#include "chapters/04-phuong-phap.typ"
#include "chapters/05-danh-gia.typ"
#include "chapters/06-ket-qua.typ"
#include "chapters/07-thao-luan.typ"
#include "chapters/08-ket-luan.typ"

#bibliography("refs.bib", title: "Tài liệu tham khảo", style: "ieee")

#counter(heading).update(0)
#set heading(numbering: "A.1.")
#include "chapters/09-phu-luc.typ"
