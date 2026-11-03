"""Vẽ đúng ý nghĩa các sản phẩm IRIS/Sigmet của radar Nhà Bè (RAW, PPI, MAX, RHI, VAD, TRACK).

Mỗi loại tệp có cấu trúc khác nhau; nhận loại bằng header (product_type_code), không bằng đuôi tệp:
đuôi IRIS là loại + mã thứ tự 4 ký tự (vd. NHB200728165314.RAWJTRA là RAW, NHB210307130314.MAXJVAD là MAX).

  RAW   (IRIS raw volume)  dữ liệu polar: nhiều sweep (elevation) x ray x gate; DBZH, VRADH, WRADH. Đọc bằng xradar.
  PPI   (type 1)   ảnh Cartesian y_size x x_size uint8 sau 640 byte product_hdr; hàng 0 = phía bắc.
  MAX   (type 16)  như PPI nhưng ảnh gồm plan view (column max, hàng/cột 0..size-n-1, hàng 0 = bắc) + 2 dải
                   rộng n = side_panels_num_pixels: side panel dưới (hàng size-n..) = max projection theo hướng bắc-nam
                   (x - độ cao), side panel phải (cột size-n..) = max projection theo hướng đông-tây (độ cao - y). Độ cao tăng dần
                   ra xa plan view, từ interval_bottom (sát plan view) đến interval_top. Góc dưới phải là thang màu.
  RHI   (type 2)   ảnh Cartesian range x độ cao; hàng 0 = mặt đất, cột 0 = radar; azimuth trong PSI.
  VAD   (type 35)  number_elements bản ghi vad_results 20 byte (mỗi ray một bản ghi): elevation, azimuth,
                   số bin đã lấy trung bình, radial velocity trung bình và độ lệch chuẩn ((N-32768)/100 m/s),
                   chỉ số elevation. Gió ngang suy ra bằng sine fit v_r = a0 + a1 cos(az) + b1 sin(az).
  TRACK (type 6)   1024 byte bảng protected area, sau đó number_elements bản ghi track_results 300 byte
                   (vĩ/kinh độ, độ cao, thời điểm, propagation speed/direction, ...).

Giá trị DB_DBZ (uint8): dBZ = (N - 64) / 2; N = 0 no echo; N = 255 no data / ngoài vùng scan.

Dùng (môi trường ~/radar-tools/.venv trên máy GPU):
  python plot_iris.py ppi   FILE.PPIxxxx --out ppi.png
  python plot_iris.py max   FILE.MAXxxxx --out max.png
  python plot_iris.py raw   FILE.RAWxxxx --out raw.png
  python plot_iris.py rhi   FILE.RHIxxxx [...] --out rhi.png [--grid rhi_grid.png]
  python plot_iris.py vad   FILE.VADxxxx [...] --out vad.png      # nhiều tệp trong ngày -> mặt cắt gió theo thời gian
  python plot_iris.py track FILE.TRAxxxx [...] --out track.png
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from xradar.io.backends import iris as xi

HDR = 640
TRACK_TABLE = 1024
EARTH_KM = 6371.0 * 4 / 3  # effective Earth radius (mô hình 4/3)
ECHO_TOP_DBZ = 18.0

# Thang dBZ rời rạc 5 dB, một tông tuần tự (nhạt = yếu, đậm = mạnh), dùng chung cho mọi hình
LEVELS = np.arange(0, 65, 5)
CMAP = ListedColormap(plt.get_cmap("viridis")(np.linspace(0.05, 1.0, len(LEVELS) - 1))[::-1])
CMAP.set_under("#dfe7ef")
CMAP.set_over("#2a0a3a")
NORM = BoundaryNorm(LEVELS, CMAP.N)
NODATA = "#d9d9d9"
INK = "#3b5b92"

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------- đọc tệp

def read_product(path):
    raw = Path(path).read_bytes()
    hdr = xi._unpack_dictionary(raw[:HDR], xi.PRODUCT_HDR, rawdata=False)
    pc, pe = hdr["product_configuration"], hdr["product_end"]
    return raw, pc, pe


def psi(pc, struct):
    return xi._unpack_dictionary(pc["product_specific_info"], struct, rawdata=False)


def dbz_image(raw, pc):
    nx, ny = pc["x_size"], pc["y_size"]
    if pc["data_type"] != 2:
        raise ValueError(f"data_type {pc['data_type']} không phải DB_DBZ")
    img = np.frombuffer(raw[HDR:HDR + nx * ny], np.uint8).reshape(ny, nx)
    dbz = (img.astype(np.float32) - 64.0) / 2.0
    dbz[(img == 0) | (img == 255)] = np.nan
    return dbz, img == 255


def site(pe):
    return pe["latitude"], pe["longitude"]


def expect(pc, code, path):
    if pc["product_type_code"] != code:
        raise ValueError(f"{path}: product_type_code={pc['product_type_code']}, cần {code}")


# ---------------------------------------------------------------- bản đồ nền (km quanh radar)

_BASE = {}


def basemap_km(ax, lat0, lon0, rmax, rings=100):
    """Bờ biển, biên giới, ranh giới tỉnh (Natural Earth 10m) chiếu azimuthal equidistant tâm radar, đơn vị km."""
    key = (round(lat0, 4), round(lon0, 4))
    if key not in _BASE:
        import cartopy.crs as ccrs
        import cartopy.io.shapereader as shp
        aeqd = ccrs.AzimuthalEquidistant(central_longitude=lon0, central_latitude=lat0)
        ll = ccrs.PlateCarree()
        lines = []
        for cat, name, lw in [("physical", "coastline", 0.8), ("cultural", "admin_0_boundary_lines_land", 0.8),
                              ("cultural", "admin_1_states_provinces_lines", 0.3)]:
            try:
                reader = shp.Reader(shp.natural_earth(resolution="10m", category=cat, name=name))
            except Exception as e:  # không có mạng / chưa cache
                warnings.warn(f"bỏ qua {name}: {e}")
                continue
            for g in reader.geometries():
                if g.bounds[2] < lon0 - 4 or g.bounds[0] > lon0 + 4 or g.bounds[3] < lat0 - 4 or g.bounds[1] > lat0 + 4:
                    continue
                for part in getattr(g, "geoms", [g]):
                    xy = np.asarray(part.coords)
                    p = aeqd.transform_points(ll, xy[:, 0], xy[:, 1])
                    lines.append((p[:, 0] / 1e3, p[:, 1] / 1e3, lw))
        _BASE[key] = lines
    for x, y, lw in _BASE[key]:
        ax.plot(x, y, color="#555555", lw=lw, zorder=3)
    t = np.linspace(0, 2 * np.pi, 361)
    for r in np.arange(rings, rmax + 1, rings):
        ax.plot(r * np.sin(t), r * np.cos(t), color="#999999", lw=0.5, ls=":", zorder=3)
        ax.text(r * np.sin(np.pi / 4), r * np.cos(np.pi / 4), f"{r:.0f} km", fontsize=7, color="#777777", zorder=3)
    ax.plot(0, 0, marker="+", color="black", ms=8, mew=1.5, zorder=4)
    ax.set_xlim(-rmax, rmax)
    ax.set_ylim(-rmax, rmax)
    ax.set_aspect("equal")
    ax.set_xlabel("Tây ← km → Đông")
    ax.set_ylabel("Nam ← km → Bắc")


def image_extent(pc, nx=None, ny=None, x0=0, y0=0):
    """extent (km) của ảnh Cartesian; x_location/y_location = vị trí radar tính bằng 1/1000 pixel."""
    dx, dy = pc["x_scale"] / 1e5, pc["y_scale"] / 1e5
    nx = nx or pc["x_size"]
    ny = ny or pc["y_size"]
    cx, cy = pc["x_location"] / 1000 - x0, pc["y_location"] / 1000 - y0
    return [-cx * dx, (nx - cx) * dx, -(ny - cy) * dy, cy * dy]


def draw_dbz(ax, dbz, nodata, extent, origin="upper"):
    ax.imshow(np.where(nodata, 1.0, np.nan), extent=extent, origin=origin, cmap=ListedColormap([NODATA]),
              vmin=0, vmax=1, interpolation="nearest", zorder=1)
    return ax.imshow(dbz, extent=extent, origin=origin, cmap=CMAP, norm=NORM, interpolation="nearest", zorder=2)


def dbz_colorbar(fig, im, ax, **kw):
    cb = fig.colorbar(im, ax=ax, extend="both", **kw)
    cb.set_label("Reflectivity (dBZ)")
    return cb


def note(ax, text, loc="lower right"):
    x, ha = (0.99, "right") if "right" in loc else (0.01, "left")
    y, va = (0.01, "bottom") if "lower" in loc else (0.99, "top")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=8, color="#444444", zorder=5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.8))


def beam_height(r_km, elev_deg, h0_km=0.035):
    e = np.deg2rad(elev_deg)
    return np.sqrt(r_km ** 2 + EARTH_KM ** 2 + 2 * r_km * EARTH_KM * np.sin(e)) - EARTH_KM + h0_km


# ---------------------------------------------------------------- PPI

def plot_ppi(a):
    raw, pc, pe = read_product(a.files[0])
    expect(pc, 1, a.files[0])
    dbz, nodata = dbz_image(raw, pc)
    elev = psi(pc, xi.PPI_PSI_STRUCT)["elevation_angle"]
    lat0, lon0 = site(pe)
    ext = image_extent(pc)
    rmax = min(ext[1], 300)
    fig, ax = plt.subplots(figsize=(8.2, 7.4))
    im = draw_dbz(ax, dbz, nodata, ext)
    basemap_km(ax, lat0, lon0, rmax)
    dbz_colorbar(fig, im, ax, shrink=0.8, pad=0.02)
    ax.set_title(f"PPI elevation {elev:.1f}° ({pc['product_name'].strip()}) — radar Nhà Bè, "
                 f"{pc['sweep_ingest_time']:%Y-%m-%d %H:%M:%S} UTC", loc="left", fontsize=10.5)
    note(ax, f"{pc['x_size']}×{pc['y_size']} pixel, {pc['x_scale'] / 1e5:.3f} km/pixel\n"
             "xám: no data (beam blockage)  ·  trắng: no echo")
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight")
    print("wrote", a.out)


# ---------------------------------------------------------------- MAX

def plot_max(a):
    raw, pc, pe = read_product(a.files[0])
    expect(pc, 16, a.files[0])
    dbz, nodata = dbz_image(raw, pc)
    p = psi(pc, xi.MAX_PSI_STRUCT)
    n = p["side_panels_num_pixels"]
    hb, ht = p["interval_bottom"] / 1e5, p["interval_top"] / 1e5
    lat0, lon0 = site(pe)
    ny, nx = dbz.shape
    plan, plan_nd = dbz[:ny - n, :nx - n], nodata[:ny - n, :nx - n]
    top, top_nd = dbz[ny - n:, :nx - n], nodata[ny - n:, :nx - n]  # x - độ cao, hàng đầu = interval_bottom
    side, side_nd = dbz[:ny - n, nx - n:], nodata[:ny - n, nx - n:]  # độ cao - y, cột đầu = interval_bottom
    ext = image_extent(pc, nx - n, ny - n, 0, 0)
    rmax = min(ext[1], 300)

    from mpl_toolkits.axes_grid1 import make_axes_locatable
    fig, ax = plt.subplots(figsize=(9.2, 9.2))
    im = draw_dbz(ax, plan, plan_nd, ext)
    basemap_km(ax, lat0, lon0, rmax)
    div = make_axes_locatable(ax)  # giữ panel cạnh thẳng hàng với bản đồ tỉ lệ 1:1
    axt = div.append_axes("top", size="28%", pad=0.12, sharex=ax)
    axs = div.append_axes("right", size="28%", pad=0.12, sharey=ax)
    cax = div.append_axes("right", size="4%", pad=0.25)
    draw_dbz(axt, top, top_nd, [ext[0], ext[1], hb, ht], origin="lower")  # vẽ phía trên bản đồ, mặt đất ở dưới
    draw_dbz(axs, side, side_nd, [hb, ht, ext[2], ext[3]])
    hmax = min(ht, 18.0)
    axt.set_ylim(hb, hmax)
    axt.set_aspect("auto")
    axt.set_ylabel("Độ cao (km)")
    axt.tick_params(labelbottom=False)
    axs.set_xlim(hb, hmax)
    axs.set_aspect("auto")
    axs.set_xlabel("Độ cao (km)")
    axs.tick_params(labelleft=False)
    for s in (axt, axs):
        s.set_facecolor("white")
    axt.set_title(f"MAX ({pc['product_name'].strip()}) — radar Nhà Bè, {pc['sweep_ingest_time']:%Y-%m-%d %H:%M:%S} UTC",
                  loc="left", fontsize=10.5)
    note(axt, "max projection theo hướng Bắc–Nam", "upper left")
    axs.text(0.5, 0.99, "max projection\ntheo hướng\nĐông–Tây", transform=axs.transAxes, ha="center", va="top",
             fontsize=8, color="#444444")
    note(ax, f"plan view: column max {hb:.0f}–{ht:.0f} km\n"
             "xám: no data  ·  trắng: no echo")
    dbz_colorbar(fig, im, None, cax=cax)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight")
    print("wrote", a.out)


# ---------------------------------------------------------------- RAW

def plot_raw(a):
    import xarray as xr
    import xradar  # noqa: F401  (đăng ký engine "iris" và accessor .xradar)
    path = a.files[0]
    f = xi.IrisRawFile(path, loaddata=False)
    dsp = f.ingest_header["task_configuration"]["task_dsp_info"]
    lam = f.product_hdr["product_end"]["wavelength"] / 1e4  # 1/100 cm -> m
    nyq = lam * dsp["prf"] / 4
    lat0, lon0 = f.product_hdr["product_end"]["latitude"], f.product_hdr["product_end"]["longitude"]
    nsweeps = f.ingest_header["ingest_configuration"]["number_sweeps_completed"]
    sweeps = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(nsweeps):
            try:
                ds = xr.open_dataset(path, engine="iris", group=f"sweep_{i}").xradar.georeference()
            except Exception as e:  # volume bị ngắt giữa chừng
                print(f"sweep_{i}: bỏ qua ({e})")
                continue
            sweeps.append(ds)
    rmax = float(sweeps[0].range.max()) / 1e3
    t0 = np.datetime64(sweeps[0].time.values.min(), "s")

    from mpl_toolkits.axes_grid1 import make_axes_locatable

    def cbar(fig, mappable, ax, label, **kw):
        cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.08)
        return fig.colorbar(mappable, cax=cax, label=label, **kw)

    show = sweeps[:4]
    fig = plt.figure(figsize=(15, 9.4))
    top = fig.add_gridspec(1, len(show), left=0.05, right=0.93, top=0.88, bottom=0.53, wspace=0.08)
    bot = fig.add_gridspec(1, 3, left=0.05, right=0.97, top=0.44, bottom=0.06, wspace=0.32, width_ratios=[1, 1, 1.5])
    for j, ds in enumerate(show):
        ax = fig.add_subplot(top[0, j])
        im = ax.pcolormesh(ds.x / 1e3, ds.y / 1e3, ds.DBZH.where(ds.DBZH > -30), cmap=CMAP, norm=NORM,
                           shading="auto", zorder=2, rasterized=True)
        basemap_km(ax, lat0, lon0, rmax)
        ax.set_title(f"DBZH, sweep {j}: {float(ds.sweep_fixed_angle):.1f}° ({ds.sizes['azimuth']} rays)",
                     fontsize=9.5, loc="left")
        if j:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
    dbz_colorbar(fig, im, None, cax=fig.add_axes([0.945, 0.56, 0.01, 0.29]))

    ref = sweeps[1] if len(sweeps) > 1 else sweeps[0]
    el = float(ref.sweep_fixed_angle)
    echo = ref.DBZH.notnull() & (ref.DBZH > -30)  # chỉ vẽ velocity/spectrum width ở gate có echo
    vgood = echo & (ref.VRADH > -nyq - 1)          # mã 0 (-327.68 m/s) = không có velocity (bị lọc ngưỡng)
    axv = fig.add_subplot(bot[0, 0])
    vel = axv.pcolormesh(ref.x / 1e3, ref.y / 1e3, ref.VRADH.where(vgood), cmap="RdBu_r", vmin=-nyq, vmax=nyq,
                         shading="auto", zorder=2, rasterized=True)
    note(axv, f"có velocity: {int(vgood.sum()) / max(int(echo.sum()), 1):.0%} số gate có echo")
    basemap_km(axv, lat0, lon0, rmax)
    axv.set_title(f"VRADH {el:.1f}° (±Nyquist {nyq:.1f} m/s)", fontsize=9.5, loc="left")
    cbar(fig, vel, axv, "m/s (dương: away from radar)")
    axw = fig.add_subplot(bot[0, 1])
    wid = axw.pcolormesh(ref.x / 1e3, ref.y / 1e3, ref.WRADH.where(vgood & (ref.WRADH > 0)), cmap="magma_r", vmin=0, vmax=nyq,
                         shading="auto", zorder=2, rasterized=True)
    basemap_km(axw, lat0, lon0, rmax)
    axw.set_title(f"WRADH {el:.1f}° (spectrum width)", fontsize=9.5, loc="left")
    axw.set_ylabel("")
    cbar(fig, wid, axw, "m/s")

    axb = fig.add_subplot(bot[0, 2])
    r = np.linspace(0, rmax, 300)
    hmax = 20.0
    for ds in sweeps:
        e = float(ds.sweep_fixed_angle)
        axb.fill_between(r, beam_height(r, e - 0.5), beam_height(r, e + 0.5), color=INK, alpha=0.18, lw=0)
        axb.plot(r, beam_height(r, e), color=INK, lw=1)
        rl = r[beam_height(r, e) <= hmax * 0.93][-1]
        axb.text(rl, beam_height(rl, e), f"{e:.1f}°", fontsize=8, ha="right", va="bottom")
    axb.set_xlim(0, rmax)
    axb.set_ylim(0, hmax)
    axb.set_xlabel("Range (km)")
    axb.set_ylabel("Độ cao beam center (km)")
    axb.set_title("Volume scan geometry: mỗi sweep là một mặt nón\n(beamwidth 1°, mô hình 4/3 Earth radius)", fontsize=9.5,
                  loc="left")
    axb.grid(color="#e5e5e5", lw=0.6)
    s0 = sweeps[0]
    note(axb, f"{len(sweeps)} sweep × ≤{max(d.sizes['azimuth'] for d in sweeps)} rays × {s0.sizes['range']} gate "
              f"({float(s0.range[1] - s0.range[0]):.0f} m)\nPRF {dsp['prf']} Hz, λ {lam * 100:.2f} cm → "
              f"Nyquist {nyq:.1f} m/s (velocity bị aliasing)", "upper left")
    fig.suptitle(f"RAW (volume scan) — radar Nhà Bè, {Path(path).name}, bắt đầu {str(t0).replace('T', ' ')} UTC",
                 x=0.05, ha="left", y=0.96)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight")
    print("wrote", a.out)


# ---------------------------------------------------------------- RHI

def read_rhi(path):
    raw, pc, pe = read_product(path)
    expect(pc, 2, path)
    dbz, unscanned = dbz_image(raw, pc)
    dx, dy = pc["x_scale"] / 1e5, pc["y_scale"] / 1e5
    ny, nx = dbz.shape
    return dict(dbz=dbz, unscanned=unscanned, r_km=(np.arange(nx) + 0.5) * dx, h_km=(np.arange(ny) + 0.5) * dy,
                dx=dx, dy=dy, azimuth=psi(pc, xi.RHI_PSI_STRUCT)["azimuth_angle"], time=pc["sweep_ingest_time"],
                lat=pe["latitude"], lon=pe["longitude"])


def rhi_profiles(d):
    dbz = d["dbz"]
    valid = np.isfinite(dbz).any(axis=0)
    colmax = np.full(dbz.shape[1], np.nan, np.float32)
    colmax[valid] = np.nanmax(dbz[:, valid], axis=0)
    above = dbz >= ECHO_TOP_DBZ
    top_idx = np.where(above.any(0), dbz.shape[0] - 1 - np.argmax(above[::-1], axis=0), -1)
    echo_top = np.where(top_idx >= 0, d["h_km"][top_idx.clip(0)] + d["dy"] / 2, np.nan)
    return colmax, echo_top


def draw_rhi(ax, d, rmax, hmax):
    ext = [0, d["r_km"][-1] + d["dx"] / 2, 0, d["h_km"][-1] + d["dy"] / 2]
    im = draw_dbz(ax, d["dbz"], d["unscanned"], ext, origin="lower")
    ax.set_aspect("auto")
    ax.set_xlim(0, rmax)
    ax.set_ylim(0, hmax)
    return im


def plot_rhi(a):
    scans = sorted((read_rhi(f) for f in a.files), key=lambda d: d["time"])
    for d in scans:
        cm, et = rhi_profiles(d)
        print(f"{d['time']:%H:%M:%S} az={d['azimuth']:.1f}° max={np.nanmax(cm):.1f} dBZ echo-top max={np.nanmax(et):.1f} km")
    d = scans[len(scans) // 2]  # hình chính: scan ở giữa (hoặc tệp duy nhất)
    colmax, echo_top = rhi_profiles(d)
    rmax, hmax = 250.0, 18.0

    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(10, 8.2), sharex=True,
                                        gridspec_kw=dict(height_ratios=[3.2, 1, 1], hspace=0.12))
    im = draw_rhi(ax0, d, rmax, hmax)
    ax0.plot(d["r_km"], echo_top, color="black", lw=1.0, label=f"Echo top ({ECHO_TOP_DBZ:.0f} dBZ)")
    ax0.set_ylabel("Độ cao (km)")
    ax0.legend(loc="upper right", frameon=False)
    ax0.set_title(f"RHI azimuth {d['azimuth']:.0f}° — radar Nhà Bè ({d['lat']:.3f}°N, {d['lon']:.3f}°E), "
                  f"{d['time']:%Y-%m-%d %H:%M:%S} UTC", loc="left", fontsize=11)
    dbz_colorbar(plt.gcf(), im, [ax0, ax1, ax2], shrink=0.45, anchor=(0, 1), pad=0.015)
    ax0.text(0.995, 0.02, "xám: ngoài vùng scan  ·  trắng: no echo", transform=ax0.transAxes,
             ha="right", va="bottom", fontsize=8, color="#555")
    ax1.plot(d["r_km"], colmax, color=INK, lw=1.2)
    ax1.set_ylabel("Column max\n(dBZ)")
    ax1.set_ylim(0, 65)
    ax1.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax2.plot(d["r_km"], echo_top, color=INK, lw=1.2)
    ax2.set_ylabel(f"Echo top\n{ECHO_TOP_DBZ:.0f} dBZ (km)")
    ax2.set_ylim(0, hmax)
    ax2.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax2.set_xlabel(f"Range từ radar theo azimuth {d['azimuth']:.0f}° (km)")
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight")
    print("wrote", a.out)

    if a.grid and len(scans) > 1:
        cols = 4
        rows = int(np.ceil(len(scans) / cols))
        fig, axs = plt.subplots(rows, cols, figsize=(14, 2.3 * rows), sharex=True, sharey=True,
                                gridspec_kw=dict(hspace=0.35, wspace=0.06))
        for ax, s in zip(axs.flat, scans):
            im = draw_rhi(ax, s, rmax, hmax)
            ax.set_title(f"{s['time']:%H:%M:%S}", fontsize=9, loc="left")
        for ax in axs.flat[len(scans):]:
            ax.axis("off")
        for ax in axs[:, 0]:
            ax.set_ylabel("km")
        for ax in axs[-1]:
            ax.set_xlabel("Range (km)")
        fig.suptitle(f"{len(scans)} RHI scan, azimuth {scans[0]['azimuth']:.0f}°, {scans[0]['time']:%Y-%m-%d}  "
                     f"{scans[0]['time']:%H:%M:%S}–{scans[-1]['time']:%H:%M:%S} UTC", x=0.125, ha="left")
        fig.colorbar(im, ax=axs, extend="both", shrink=0.6, pad=0.01, label="dBZ")
        fig.savefig(a.grid, dpi=a.dpi, bbox_inches="tight")
        print("wrote", a.grid)


# ---------------------------------------------------------------- VAD

VAD_DTYPE = np.dtype([("el", "<u2"), ("az", "<u2"), ("nbins", "<u2"), ("vel", "<u2"), ("sd", "<u2"),
                      ("eidx", "<u2"), ("spare", "V8")])
VAD_MIN_RAYS, VAD_MIN_R2 = 90, 0.3


def read_vad(path):
    raw, pc, pe = read_product(path)
    expect(pc, 35, path)
    p = psi(pc, xi.VAD_PSI_STRUCT)
    n = pe["number_elements"]
    rec = np.frombuffer(raw[HDR:HDR + n * VAD_DTYPE.itemsize], VAD_DTYPE)
    r_mid = (p["min_slant_range"] + p["max_slant_range"]) / 2e5  # km
    levels = []
    for e in range(p["number_elevation_angles"]):
        s = rec[(rec["eidx"] == e) & (rec["nbins"] > 0) & (rec["vel"] > 0)]
        el = float(np.median(s["el"].astype(np.float64))) * 360 / 65536 if len(s) else np.nan
        lv = dict(eidx=e, elev=el, az=s["az"].astype(np.float64) * 360 / 65536,
                  vr=(s["vel"].astype(np.float64) - 32768) / 100, n=len(s), h_km=beam_height(r_mid, el))
        if len(s) >= 3:
            A = np.c_[np.ones(len(s)), np.cos(np.deg2rad(lv["az"])), np.sin(np.deg2rad(lv["az"]))]
            c, *_ = np.linalg.lstsq(A, lv["vr"], rcond=None)
            ss = ((lv["vr"] - lv["vr"].mean()) ** 2).sum()
            lv["coef"] = c
            lv["r2"] = 1 - ((lv["vr"] - A @ c) ** 2).sum() / ss if ss > 0 else 0.0
            ce = np.cos(np.deg2rad(el))
            u, v = c[2] / ce, c[1] / ce            # v_r = (u sin az + v cos az) cos el + ...
            lv.update(u=u, v=v, speed=np.hypot(u, v), wdir=np.degrees(np.arctan2(-u, -v)) % 360)
        else:
            lv.update(coef=None, r2=0.0, u=np.nan, v=np.nan, speed=np.nan, wdir=np.nan)
        lv["ok"] = lv["n"] >= VAD_MIN_RAYS and lv["r2"] >= VAD_MIN_R2
        levels.append(lv)
    return dict(time=pc["sweep_ingest_time"], name=pc["product_name"].strip(), levels=levels, r_mid=r_mid,
                rmin=p["min_slant_range"] / 1e5, rmax=p["max_slant_range"] / 1e5)


def plot_vad(a):
    vads = sorted((read_vad(f) for f in a.files), key=lambda d: d["time"])
    score = [np.mean([lv["r2"] for lv in d["levels"]]) for d in vads]
    d = vads[int(np.argmax(score))] if a.at is None else min(vads, key=lambda x: abs(
        (x["time"].hour * 60 + x["time"].minute) - a.at))
    show = [lv for lv in d["levels"]][:: max(1, len(d["levels"]) // 4)][:4]

    fig = plt.figure(figsize=(13, 9.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.35], hspace=0.38, wspace=0.12)
    t = np.linspace(0, 360, 361)
    for j, lv in enumerate(show):
        ax = fig.add_subplot(gs[0, j])
        ax.scatter(lv["az"], lv["vr"], s=4, color="#9aa7bd", lw=0, label="ray (trung bình theo range)")
        if lv["coef"] is not None:
            c = lv["coef"]
            ax.plot(t, c[0] + c[1] * np.cos(np.deg2rad(t)) + c[2] * np.sin(np.deg2rad(t)), color=INK, lw=2,
                    label="sine fit")
        ax.axhline(0, color="#bbbbbb", lw=0.6)
        ax.set_xlim(0, 360)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_ylim(-12, 12)
        ax.set_title(f"elevation {lv['elev']:.1f}° (~{lv['h_km']:.1f} km)", fontsize=9.5, loc="left")
        ax.set_xlabel("Azimuth (°)")
        if j == 0:
            ax.set_ylabel("Radial velocity (m/s)")
            ax.legend(loc="lower left", fontsize=7.5, frameon=False, markerscale=3)
        else:
            ax.tick_params(labelleft=False)
        txt = (f"gió {lv['speed']:.1f} m/s từ {lv['wdir']:.0f}°\nR² = {lv['r2']:.2f}, {lv['n']} rays"
               if lv["coef"] is not None else "không đủ ray")
        note(ax, txt, "upper right")

    ax = fig.add_subplot(gs[1, :])
    times, hs, us, vs, sp = [], [], [], [], []
    for x in vads:
        hour = x["time"].hour + x["time"].minute / 60 + x["time"].second / 3600
        for lv in x["levels"]:
            if lv["ok"]:
                times.append(hour), hs.append(lv["h_km"]), us.append(lv["u"]), vs.append(lv["v"]), sp.append(lv["speed"])
    if times:
        q = ax.quiver(times, hs, us, vs, sp, cmap="viridis_r", clim=(0, 10), scale=110, width=0.0022, pivot="mid")
        ax.quiverkey(q, 0.94, 1.04, 5, "5 m/s", labelpos="E", coordinates="axes", fontproperties=dict(size=8))
        fig.colorbar(q, ax=ax, pad=0.01, label="Wind speed (m/s)")
    ax.axvline(d["time"].hour + d["time"].minute / 60, color="#d0d0d0", lw=6, zorder=0)
    ax.set_xlim(-0.25, 24.25)
    ax.set_xticks(range(0, 25, 3))
    ax.set_ylim(0, max(lv["h_km"] for lv in d["levels"]) + 0.4)
    ax.set_xlabel(f"Giờ UTC, ngày {vads[0]['time']:%Y-%m-%d}")
    ax.set_ylabel("Độ cao (km)")
    ax.grid(color="#eeeeee", lw=0.6)
    ax.set_title(f"Time–height wind profile (VWP) từ {len(vads)} tệp VAD (mũi tên = hướng gió thổi tới; "
                 f"chỉ giữ mức có R² ≥ {VAD_MIN_R2} và ≥ {VAD_MIN_RAYS} rays)", fontsize=9.5, loc="left")
    fig.suptitle(f"VAD ({d['name']}) — radar Nhà Bè\nTrên: {d['time']:%Y-%m-%d %H:%M} UTC, radial velocity trung bình "
                 f"trên slant range {d['rmin']:.0f}–{d['rmax']:.0f} km theo azimuth, mỗi elevation một mức độ cao",
                 x=0.125, ha="left", y=0.99)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight")
    print("wrote", a.out, "| hình trên lấy lúc", f"{d['time']:%H:%M}")
    for lv in d["levels"]:
        print(f"  {lv['elev']:5.2f}° h~{lv['h_km']:.2f} km n={lv['n']:3d} R2={lv['r2']:.2f} "
              f"{lv['speed']:.1f} m/s từ {lv['wdir']:.0f}°")


# ---------------------------------------------------------------- TRACK

def read_track(path):
    raw, pc, pe = read_product(path)
    expect(pc, 6, path)
    n = pe["number_elements"]
    size = (len(raw) - HDR - TRACK_TABLE) // max(n, 1)
    recs = [xi._unpack_dictionary(raw[HDR + TRACK_TABLE + i * size:HDR + TRACK_TABLE + (i + 1) * size],
                                  xi.TRACK_RESULTS, rawdata=False) for i in range(n)]
    return dict(path=Path(path).name, time=pc["sweep_ingest_time"], pc=pc, pe=pe, recs=recs,
                psi=psi(pc, xi.TRACK_PSI_STRUCT))


def plot_track(a):
    import cartopy.crs as ccrs
    tracks = sorted((read_track(f) for f in a.files), key=lambda d: d["time"])
    lat0, lon0 = site(tracks[0]["pe"])
    aeqd = ccrs.AzimuthalEquidistant(central_longitude=lon0, central_latitude=lat0)
    fig = plt.figure(figsize=(12.5, 7.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1], wspace=0.05)
    ax = fig.add_subplot(gs[0, 0])
    basemap_km(ax, lat0, lon0, 300)
    styles = [("o", "#1b7837"), ("s", "#762a83"), ("D", "#b35806"), ("^", "#2166ac")]
    rows = []
    for k, d in enumerate(tracks):
        m, col = styles[k % len(styles)]
        for r in d["recs"]:
            x, y = aeqd.transform_point(r["longitude"], r["latitude"], ccrs.PlateCarree())
            is_track = r["track_index_number"] > 0
            ax.plot(x / 1e3, y / 1e3, marker=m, ms=9 if is_track else 6, mfc=col if is_track else "white",
                    mec=col, mew=1.5, ls="none", zorder=5)
            ax.annotate(f"{r['height'] / 1e5:.1f} km", (x / 1e3, y / 1e3), xytext=(5, 4), textcoords="offset points",
                        fontsize=7.5, color=col)
        ntrk = sum(r["track_index_number"] > 0 for r in d["recs"])
        nsym = len(d["recs"]) - ntrk
        spd = {r["propagation_speed"] for r in d["recs"]}
        rows.append([f"{d['time']:%Y-%m-%d %H:%M}", str(len(d["recs"])), str(ntrk), str(nsym),
                     "0" if spd <= {0} else ", ".join(map(str, sorted(spd)))])
        ax.plot([], [], marker=m, color=col, ls="none", label=f"{d['time']:%Y-%m-%d %H:%M} UTC")
    ax.plot([], [], marker="o", mfc="#777777", mec="#777777", ls="none", label="đặc: track centroid (track #1)")
    ax.plot([], [], marker="o", mfc="white", mec="#777777", ls="none", label="rỗng: marker (icon thời tiết)")
    ax.legend(loc="lower left", fontsize=8, frameon=True, framealpha=0.9)
    ax.set_title("TRACK — các điểm lưu trong 4 tệp TRA (nhãn: độ cao, km)", loc="left", fontsize=10.5)

    axt = fig.add_subplot(gs[0, 1])
    axt.axis("off")
    tb = axt.table(cellText=rows, colLabels=["Thời điểm (UTC)", "Bản ghi", "Centroid", "Marker", "Speed"],
                   loc="upper center", cellLoc="center", colWidths=[0.32, 0.15, 0.14, 0.17, 0.14])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    tb.scale(1, 1.6)
    p = tracks[0]["psi"]
    axt.text(0.0, 0.62,
             "Mỗi bản ghi track_results (300 byte) có: vĩ/kinh độ, độ cao, diện tích\n"
             "và equal-area ellipse, giá trị max/mean trong vùng, track index,\n"
             "thời điểm, propagation speed/direction, ETA tới 32 protected area.\n\n"
             "Trong bộ dữ liệu Nhà Bè: 2/4 tệp rỗng; mọi bản ghi có propagation\n"
             "speed, direction, diện tích và reflectivity bằng 0, cùng một thời\n"
             "điểm, tức là không có trajectory hay vị trí dự báo nào được lưu.\n"
             f"Tham số: max forecast time {p['max_forecast_time'] / 60:.0f} phút.",
             transform=axt.transAxes, va="top", fontsize=9, color="#333333", linespacing=1.45)
    fig.savefig(a.out, dpi=a.dpi, bbox_inches="tight")
    print("wrote", a.out)
    for d in tracks:
        for r in d["recs"]:
            print(f"  {d['path']} idx={r['track_index_number']} {r['latitude']:.3f}N {r['longitude']:.3f}E "
                  f"h={r['height'] / 1e5:.2f} km flags={r['flags_0']} text={r['text']!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["ppi", "max", "raw", "rhi", "vad", "track"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", help="rhi: ảnh lưới mọi scan")
    ap.add_argument("--at", type=lambda s: int(s[:2]) * 60 + int(s[3:5]),
                    help="vad: giờ HH:MM cho hình VAD trên (mặc định: tệp khớp tốt nhất)")
    ap.add_argument("--dpi", type=int, default=180)
    a = ap.parse_args()
    {"ppi": plot_ppi, "max": plot_max, "raw": plot_raw, "rhi": plot_rhi, "vad": plot_vad, "track": plot_track}[a.kind](a)


if __name__ == "__main__":
    main()
