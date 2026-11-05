// Helpers of the thesis draft. Every result number comes from docs/results/thesis_prelim.json, the report that
// `python -m nhabe report configs/report/thesis_prelim.toml` regenerates from the run directories (CONSTRAINTS C4);
// nothing here is typed by hand. Rows whose runs are still going show as pending until the report is rerun.

#let R = json("../results/thesis_prelim.json")  // compile with --root docs (README.md)

#let names = (
  persistence: "Persistence",
  lk_b0: "pysteps LK",
  sprog_c6_ar2: "pysteps S-PROG",
  steps_c6_ar1_m8: "pysteps STEPS (M = 8)",
  stldm_s017: "STLDM (M = 8)",
  nowcastnet_zs: "NowcastNet zero-shot 1 km",
  nowcastnet_zs_2km: "NowcastNet zero-shot 2 km",
  nowcastnet_ft_evo: "NowcastNet-FT bước 1 (evolution)",
  nowcastnet_ft_gan: "NowcastNet-FT bước 2 (GAN)",
  b0: "B0 = SimVP-v2 (MSE)",
  b0_seed1: "B0, seed 1",
  b0_seed2: "B0, seed 2",
  b1: "B1 (+ L1 có trọng số)",
  b2: "B2 (B1 + PCPSD)",
  b2_facl: "B2-FACL (B1 + FACL)",
  b3: "B3 (B1 + prior evolution)",
  b4: "B4 = B (+ nhánh vượt ngưỡng)",
  b4_seed1: "B4, seed 1",
  b4_seed2: "B4, seed 2",
  b4_time: "B4-time (ngữ cảnh bản 1)",
  b4_ctx: "B4-ctx (ngữ cảnh bản 2)",
  d_random_100: "B4 train từ đầu (trục D, 100 %)",
  a_head: "A: head FM không trọng số",
  a_head_w: "A: head FM trọng số (trần 24)",
  a_head_w8: "A: head FM trọng số (trần 8)",
  c_base: "C-base (B4, tập có velocity)",
  c: "C (C-base + velocity CD2)",
)
#let mname(m) = names.at(m, default: m)
// short labels for table rows
#let shorts = (
  persistence: "Persistence", lk_b0: "LK", sprog_c6_ar2: "S-PROG", steps_c6_ar1_m8: "STEPS",
  stldm_s017: "STLDM", nowcastnet_zs: "NowcastNet ZS 1 km", nowcastnet_zs_2km: "NowcastNet ZS 2 km",
  nowcastnet_ft_evo: "NowcastNet-FT evo", nowcastnet_ft_gan: "NowcastNet-FT GAN", b0: "B0", b0_seed1: "B0 seed 1",
  b0_seed2: "B0 seed 2", b1: "B1", b2: "B2", b2_facl: "B2-FACL", b3: "B3", b4: "B4", b4_seed1: "B4 seed 1",
  b4_seed2: "B4 seed 2", b4_time: "B4-time", b4_ctx: "B4-ctx", d_random_100: "B4 từ đầu (D, 100 %)",
  a_head: "A (FM)", a_head_w: "A (FM, w ≤ 24)", a_head_w8: "A (FM, w ≤ 8)", c_base: "C-base", c: "C",
)
#let sname(m) = shorts.at(m, default: m)

// ---- number formatting (Vietnamese decimal comma, true minus sign)
#let fixed(x, nd: 3) = {
  if x == none { return "—" }
  let a = calc.round(calc.abs(x), digits: nd)
  let s = str(a)
  if s.contains("e") { s = str(calc.round(a * calc.pow(10, nd)) / calc.pow(10, nd)) }
  let parts = s.split(".")
  let frac = if parts.len() > 1 { parts.at(1) } else { "" }
  while frac.len() < nd { frac += "0" }
  let out = parts.at(0) + (if nd > 0 { "," + frac.slice(0, nd) } else { "" })
  if x < 0 and a != 0 { "−" + out } else { out }
}
#let signed(x, nd: 4) = if x == none { "—" } else if x > 0 { "+" + fixed(x, nd: nd) } else { fixed(x, nd: nd) }
#let int-vi(n) = {
  let s = str(n)
  let out = ""
  let k = 0
  for i in range(s.len() - 1, -1, step: -1) {
    out = s.at(i) + out
    k += 1
    if calc.rem(k, 3) == 0 and i > 0 { out = "." + out }
  }
  out
}

// a CI dict {estimate, low, high}
#let ci(d, nd: 4, sign: false) = {
  if d == none { return "—" }
  let f = if sign { x => signed(x, nd: nd) } else { x => fixed(x, nd: nd) }
  [#f(d.estimate) [#f(d.low); #f(d.high)]]
}
#let excludes0(d) = d != none and d.low != none and d.high != none and (d.low > 0 or d.high < 0)
// a paired difference, bold when its 95 % CI excludes 0
#let dci(d, nd: 4) = if excludes0(d) { strong(ci(d, nd: nd, sign: true)) } else { ci(d, nd: nd, sign: true) }

// ---- lookups
#let split(s) = R.splits.at(s, default: (runs: (:), vs_reference: (:), pairs: (:)))
#let run(s, m) = split(s).runs.at(m, default: none)
#let has(s, m) = run(s, m) != none
#let P(s, m) = { let r = run(s, m); if r == none { none } else { r.P } }
#let Pe(s, m, nd: 4) = { let r = run(s, m); if r == none { "—" } else { fixed(r.P.estimate, nd: nd) } }
#let PQMe(s, m, nd: 4) = { let r = run(s, m); if r == none or r.P_QM == none { "—" } else { fixed(r.P_QM.estimate, nd: nd) } }
#let val(s, m, key, nd: 3) = { let r = run(s, m); if r == none { "—" } else { fixed(r.at(key, default: none), nd: nd) } }
#let pooled(s, m, k: "16", nd: 3) = { let r = run(s, m); if r == none or r.at("pooled10", default: none) == none { "—" } else { fixed(r.pooled10.at(k), nd: nd) } }
#let fss(s, m, k: "9", nd: 3) = { let r = run(s, m); if r == none or r.at("fss10", default: none) == none { "—" } else { fixed(r.fss10.at(k), nd: nd) } }
#let brier(s, m, t: "10", nd: 5) = { let r = run(s, m); if r == none or r.at("brier", default: none) == none { "—" } else { fixed(r.brier.at(t), nd: nd) } }
// CSI at threshold index k (thresholds 1, 5, 10, 20, 30, 50) and lead (1-based, every lead 1..20)
#let csi(s, m, k, lead, nd: 3) = { let r = run(s, m); if r == none { "—" } else { fixed(r.csi_leads.at(k).at(lead - 1), nd: nd) } }
#let vsref(s, m) = split(s).vs_reference.at(m, default: none)
#let pair(s, a, b) = split(s).pairs.at(a + " - " + b, default: none)
#let dP(s, a, b) = { let p = pair(s, a, b); if p == none { none } else { p.P.at("5") } }
#let dPQM(s, a, b) = { let p = pair(s, a, b); if p == none { none } else { p.at("P_QM", default: none) } }

// ---- boxes
#let pending(due, body) = block(
  fill: rgb("#fff6dc"), stroke: (left: 3pt + rgb("#d99a00")), inset: 8pt, width: 100%, breakable: true,
)[#text(weight: "bold")[Đang chạy — dự kiến có kết quả #due.] #body]
#let prelim(body) = block(
  fill: rgb("#e8f1fb"), stroke: (left: 3pt + rgb("#2f6db5")), inset: 8pt, width: 100%, breakable: true,
)[#text(weight: "bold")[Kết quả sơ bộ.] #body]
// a number taken from a paper and not yet re-checked against the original
#let cvk = super[†]
#let na = text(fill: gray)[đang chạy]

// ---- tables
// main table of one split: P, P_QM with CIs, bias / FAR / POD at >= 10 mm/h, pooled CSI 16 km, FSS 9 km
#let main-table(s, models, caption: none) = {
  let rows = ()
  for m in models {
    let r = run(s, m)
    if r == none {
      rows += (sname(m), na, [], [], [], [], [], [], [])
    } else {
      rows += (
        sname(m), int-vi(r.n_cases), ci(r.P), if r.P_QM == none { "—" } else { fixed(r.P_QM.estimate, nd: 4) },
        fixed(r.bias10, nd: 2), fixed(r.far10, nd: 3), fixed(r.pod10, nd: 3), pooled(s, m), fss(s, m),
      )
    }
  }
  figure(
    table(
      columns: (auto, auto, auto, auto, auto, auto, auto, auto, auto),
      align: (left, right, center, right, right, right, right, right, right),
      stroke: 0.4pt + gray,
      table.header[*Model*][*Số ca*][*P [CI 95 %]*][*P#sub[QM]*][*bias*][*FAR*][*POD*][*pooled 16*][*FSS 9*],
      ..rows.map(x => text(size: 8pt, x)),
    ),
    caption: caption,
  )
}

// paired differences (row minus reference), P at block 5 and P_QM
#let diff-table(s, items, caption: none) = {
  let rows = ()
  for (a, b) in items {
    let p = if b == R.reference { vsref(s, a) } else { pair(s, a, b) }
    if p == none {
      rows += ([#sname(a) − #sname(b)], na, [])
    } else {
      rows += ([#sname(a) − #sname(b)], dci(p.P.at("5")), dci(p.at("P_QM", default: none)))
    }
  }
  figure(
    table(
      columns: (auto, auto, auto),
      align: (left, center, center),
      stroke: 0.4pt + gray,
      table.header[*Cặp*][*ΔP [CI 95 %]*][*ΔP#sub[QM] [CI 95 %]*],
      ..rows.map(x => text(size: 8.5pt, x)),
    ),
    caption: caption,
  )
}

// CSI at one threshold over the table leads for several models
#let csi-table(s, models, k: 2, leads: (1, 3, 6, 9, 12, 15, 18, 20), caption: none) = {
  let rows = ()
  for m in models {
    rows.push(sname(m))
    for l in leads { rows.push(csi(s, m, k, l)) }
  }
  figure(
    table(
      columns: (auto,) + leads.map(_ => auto),
      align: (left,) + leads.map(_ => right),
      stroke: 0.4pt + gray,
      table.header([*Model*], ..leads.map(l => [*+#(l * 10)*])),
      ..rows.map(x => text(size: 8.5pt, x)),
    ),
    caption: caption,
  )
}

// P by life-cycle group of the runs that were scored with groups
#let group-table(s, models, groups: ("initiation+growth", "steady", "decay"), caption: none) = {
  let rows = ()
  for m in models {
    let r = run(s, m)
    rows.push(sname(m))
    for g in groups {
      if r == none or r.at("by_group", default: none) == none { rows.push("—") } else {
        let x = r.by_group.at(g, default: none)
        rows.push(if x == none { "—" } else { [#ci(x.P) (#int-vi(x.n_cases))] })
      }
    }
  }
  figure(
    table(
      columns: (auto,) + groups.map(_ => auto),
      align: (left,) + groups.map(_ => center),
      stroke: 0.4pt + gray,
      table.header([*Model*], ..groups.map(g => [*#g*])),
      ..rows.map(x => text(size: 8.5pt, x)),
    ),
    caption: caption,
  )
}
