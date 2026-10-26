"""Interactive radar viewer for the frames made by tools/radar_prep.py (Panel + HoloViews + Bokeh).

    panel serve tools/radar_viewer.py --address 0.0.0.0 --port 5006 \
        --allow-websocket-origin=localhost:5006 --args data/nhabe
    (or: bash tools/run_radar_viewer.sh)

Tab "Quan trắc":      basemap (or offline coastlines/provinces) + rain rate of any stream, time player,
                      hover value, click -> rain time series at that point, motion vectors (pysteps LK),
                      day timeline and the rainiest days.
Tab "So sánh dự báo": events forecast by tools/nowcast_events.py: observation | NowcastNet | extrapolation
                      along the pysteps Lucas-Kanade motion side by side on linked maps, lead-time player, CSI per lead time.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import cv2
import holoviews as hv
import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh.models import ColumnDataSource, Div
from pyproj import Transformer

hv.extension("bokeh")
pn.extension("tabulator", notifications=True,
             # shown when the service restarts under an open page (its session is gone: the page needs a reload)
             disconnect_notification="Mất kết nối với server — hãy tải lại trang (F5).")

OUT = Path(next((a for a in sys.argv[1:] if not a.startswith("-")), os.environ.get("RADAR_OUT", "data/nhabe"))).resolve()
VN = dt.timedelta(hours=7)
SLOT = dt.timedelta(minutes=10)
INPUT_FRAMES, EVENT_FRAMES = 9, 29

# rain-rate colour scale (mm/h): bins between LEVELS, one colour per bin
LEVELS = [0.1, 0.5, 1, 2, 5, 10, 20, 30, 50, 75, 100, 200]
COLORS = ["#c6e9fb", "#8fd3fe", "#3fa9f5", "#1f6fd1", "#2bb24c", "#9ad13a", "#f4e43b", "#f7a531",
          "#ef4a2a", "#c2185b", "#7b1fa2"]
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{Z}}/{{Y}}/{{X}}"
TILES = {"Nền tối": ESRI.format("Canvas/World_Dark_Gray_Base"),  # Esri: no API key needed (Carto now wants one)
         "Nền sáng": ESRI.format("Canvas/World_Light_Gray_Base"),
         "Ảnh vệ tinh": ESRI.format("World_Imagery"),
         "Địa hình": ESRI.format("World_Topo_Map"),
         "OpenStreetMap": "https://tile.openstreetmap.org/{Z}/{X}/{Y}.png",
         "Không (offline)": None}
DARK_BASEMAPS = {"Nền tối", "Ảnh vệ tinh"}  # draw light coastlines/labels over these
CITIES = [("TP.HCM", 10.776, 106.700), ("Vũng Tàu", 10.346, 107.084), ("Biên Hòa", 10.957, 106.843),
          ("Thủ Dầu Một", 10.980, 106.652), ("Tây Ninh", 11.310, 106.098), ("Tân An", 10.535, 106.413),
          ("Mỹ Tho", 10.360, 106.360), ("Bến Tre", 10.241, 106.376), ("Cần Thơ", 10.045, 105.746),
          ("Phan Thiết", 10.933, 108.102), ("Côn Đảo", 8.683, 106.609), ("Đồng Xoài", 11.535, 106.883),
          ("Cao Lãnh", 10.460, 105.633), ("Vĩnh Long", 10.254, 105.972), ("Bảo Lộc", 11.548, 107.807)]


# ---------------------------------------------------------------------------- geometry (shared by sessions)


@pn.cache
def grid() -> dict:
    """Radar grid (azimuthal equidistant, km) <-> Web Mercator display raster."""
    g = json.loads((OUT / "grid.json").read_text())
    size, res = g["size"], g["res_km"]
    aeqd = f"+proj=aeqd +lat_0={g['lat_0']} +lon_0={g['lon_0']} +units=km +datum=WGS84"
    fwd = Transformer.from_crs(aeqd, "EPSG:3857", always_xy=True)
    inv = Transformer.from_crs("EPSG:3857", aeqd, always_xy=True)
    half = size * res / 2
    e = np.linspace(-half, half, 101)
    bx = np.concatenate([e, np.full_like(e, half), e[::-1], np.full_like(e, -half)])
    by = np.concatenate([np.full_like(e, -half), e, np.full_like(e, half), e[::-1]])
    mx, my = fwd.transform(bx, by)
    x0, x1, y0, y1 = mx.min(), mx.max(), my.min(), my.max()
    w = 560  # ~ the 512-px radar grid; a bigger raster only adds bytes to every frame update
    h = int(round(w * (y1 - y0) / (x1 - x0)))
    gx = x0 + (np.arange(w) + 0.5) * (x1 - x0) / w
    gy = y1 - (np.arange(h) + 0.5) * (y1 - y0) / h  # row 0 = north, like hv.Image expects
    X, Y = inv.transform(*np.meshgrid(gx, gy))
    col, row = np.floor(X / res + size / 2).astype(int), np.floor(size / 2 - Y / res).astype(int)
    valid = (col >= 0) & (col < size) & (row >= 0) & (row < size)
    return {"size": size, "res": res, "lat0": g["lat_0"], "lon0": g["lon_0"], "fwd": fwd, "inv": inv,
            "bounds": (x0, y0, x1, y1), "idx": np.where(valid, row * size + col, 0), "valid": valid,
            "to_ll": Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True),
            "from_ll": Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)}


def to_display(a: np.ndarray) -> np.ndarray:
    G = grid()
    out = a.ravel()[G["idx"]].astype(np.float32)
    out[~G["valid"]] = np.nan
    return out


def cell_of(x: float, y: float):
    """Web Mercator point -> (row, col) in the radar grid, or None outside."""
    G = grid()
    X, Y = G["inv"].transform(x, y)
    col, row = int(np.floor(X / G["res"] + G["size"] / 2)), int(np.floor(G["size"] / 2 - Y / G["res"]))
    return (row, col) if 0 <= row < G["size"] and 0 <= col < G["size"] else None


def cell_xy(rows: np.ndarray, cols: np.ndarray):
    G = grid()
    return G["fwd"].transform((cols + 0.5 - G["size"] / 2) * G["res"], (G["size"] / 2 - rows - 0.5) * G["res"])


@pn.cache
def base_lines() -> dict:
    """Coastline, borders, provinces (Natural Earth 10m), range rings, cities - in Web Mercator."""
    import cartopy.io.shapereader as shp
    from shapely.geometry import box
    from shapely.ops import transform

    G = grid()
    x0, y0, x1, y1 = G["bounds"]
    (lo0, lo1), (la0, la1) = zip(*[G["to_ll"].transform(x, y) for x, y in ((x0, y0), (x1, y1))])
    clip = box(lo0, la0, lo1, la1)
    out = {}
    for key, cat, name in [("coast", "physical", "coastline"), ("border", "cultural", "admin_0_boundary_lines_land"),
                           ("prov", "cultural", "admin_1_states_provinces_lines")]:
        paths = []
        for geom in shp.Reader(shp.natural_earth(resolution="10m", category=cat, name=name)).geometries():
            if not geom.intersects(clip):
                continue
            part = transform(G["from_ll"].transform, geom.intersection(clip))
            for line in getattr(part, "geoms", [part]):
                if line.geom_type == "LineString" and not line.is_empty:
                    paths.append(np.asarray(line.coords))
        out[key] = paths
    a = np.radians(np.linspace(0, 360, 181))
    out["rings"] = [np.column_stack(G["fwd"].transform(r * np.sin(a), r * np.cos(a))) for r in (50, 100, 150, 200, 250)]
    out["cities"] = [(*G["from_ll"].transform(lon, lat), name) for name, lat, lon in CITIES]
    out["radar"] = G["fwd"].transform(0, 0)
    return out


@pn.cache
def lines_png(w: int = 2000, dark: bool = False, names: bool = True) -> str:
    """Coastline, borders, provinces, range rings and cities pre-drawn as one transparent PNG data URL.

    As Bokeh MultiLines they cost ~250 ms per repaint (280 separate strokes), which capped browser
    playback at ~3 frames/s; as one image they cost ~nothing (~19 frames/s).
    """
    import base64
    import io

    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure

    G, L = grid(), base_lines()
    x0, y0, x1, y1 = G["bounds"]
    # w = 2x the on-screen width, so zooming in 2x stays sharp; line widths and fonts are in PNG pixels,
    # i.e. half that on screen whatever the map size
    h = int(round(w * (y1 - y0) / (x1 - x0)))
    fig = Figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axis("off")
    from matplotlib import patheffects

    # dark: light strokes for dark basemaps / satellite; text gets a contrasting halo to stay legible over rain
    ink, halo = ("#e8edf3", "#0b1016") if dark else ("#1d2733", "#ffffff")
    for key, color, lw, style, alpha in (("prov", ink, 1.2, "-", 0.35), ("border", ink, 2.4, "--", 0.7),
                                         ("coast", ink, 2.4, "-", 0.85), ("rings", ink, 1.2, ":", 0.45)):
        ax.add_collection(LineCollection(L[key], colors=color, linewidths=lw, linestyles=style, alpha=alpha))
    stroke = [patheffects.withStroke(linewidth=5, foreground=halo, alpha=0.85)]
    for x, y, name in L["cities"]:
        ax.plot(x, y, "o", color=ink, ms=6, mec=halo, mew=1.5)
        if names:  # the small forecast maps keep only the dots
            ax.text(x, y + 2500, name, fontsize=23, color=ink, ha="center", va="bottom", path_effects=stroke)
    ax.plot(*L["radar"], "^", color="#ff5a36", ms=15, mec=halo, mew=2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def lines_layer(basemap: pn.widgets.Select, show: pn.widgets.Widget | None = None, width: int = 2000,
                names: bool = True):
    """Plot hook adding lines_png as a static image layer: light or dark strokes to suit the basemap,
    toggled by `show` if given."""
    added = []

    def dark():
        return basemap.value in DARK_BASEMAPS or (TILES.get(basemap.value) is None and THEME["dark"])

    def hook(plot, element):
        if added:  # hooks also run on every update
            return
        x0, y0, x1, y1 = grid()["bounds"]
        r = plot.state.image_url(url=[lines_png(width, dark(), names)], x=x0, y=y1, w=x1 - x0, h=y1 - y0, anchor="top_left")
        r.visible = show.value if show is not None else True
        added.append(r)

    def update(*_):
        def apply():
            for r in added:
                r.visible = show.value if show is not None else True
                r.data_source.data = dict(r.data_source.data, url=[lines_png(width, dark(), names)])
        pn.state.execute(apply, schedule=True)

    basemap.param.watch(update, "value")
    if show is not None:
        show.param.watch(update, "value")
    return hook


TILE_ATTRIBUTION = {"OpenStreetMap": "© OpenStreetMap contributors"}


def basemaps(selector: pn.widgets.Select):
    """One static tile layer; the selector swaps its Bokeh tile source (and hides it for "offline").

    Why not simpler: Tiles inside a DynamicMap trip a HoloViews bug (TileRenderer pushed into the
    HoverTool renderers); rebuilding maps leaks stream subscriptions; and several tile layers with
    the unused ones hidden never "finish" in BokehJS (a hidden layer loads no tile), so the page never
    reports ready and Panel then holds back every server-side plot update.
    """
    from bokeh.models import WMTSTileSource

    renderers = []
    default = next(u for u in TILES.values() if u)

    def capture(plot, element):
        r = plot.handles["glyph_renderer"]
        if r not in renderers:
            renderers.append(r)

    def show(event):
        url = TILES.get(event.new)

        def apply():
            for r in renderers:
                if url:
                    r.tile_source = WMTSTileSource(url=url, attribution=TILE_ATTRIBUTION.get(event.new, "© Esri"))
                r.alpha = 1 if url else 0
        pn.state.execute(apply, schedule=True)  # touch Bokeh models under the document lock

    selector.param.watch(show, "value")
    return hv.Tiles(TILES.get(selector.value) or default, name="basemap").opts(hooks=[capture])


# ---------------------------------------------------------------------------- data


@pn.cache(ttl=300)
def catalog() -> dict:
    """stream -> (DataFrame indexed by slot 'YYYYmmddHHMM', {day 'YYYYmmdd': [slots]}). Refreshed every 5 min."""
    cats = {}
    for f in sorted((OUT / "index").glob("*.csv")):
        if f.name == "ignored.csv":
            continue
        df = pd.read_csv(f, dtype={"slot": str}, on_bad_lines="skip")
        df = df.dropna(subset=["slot", "png"]).drop_duplicates("slot", keep="last").set_index("slot").sort_index()
        days = {}
        for s in df.index:
            days.setdefault(s[:8], []).append(s)
        cats[f.stem] = (df, days)
    return cats


def streams() -> list[str]:
    return sorted(catalog())


@pn.cache(max_items=400)
def read_png(path: str) -> np.ndarray:
    return cv2.imread(path, cv2.IMREAD_UNCHANGED)


def png_to_rain(png: np.ndarray) -> np.ndarray:
    rain = png.astype(np.float32) / 10 - 3
    rain[png == 0] = np.nan
    return np.maximum(rain, 0, where=~np.isnan(rain), out=rain)


def is_vel(stream: str) -> bool:
    return stream.endswith("_vel")


def png_to_vel(png: np.ndarray) -> np.ndarray:
    v = png.astype(np.float32) / 100 - 100
    v[png == 0] = np.nan
    return v


def frame_values(stream: str, slot: str) -> np.ndarray | None:
    """Rain rate (mm/h) of a frame, or radial velocity (m/s) for *_vel streams."""
    df, _ = catalog().get(stream, (None, None))
    if df is None or slot not in df.index:
        return None
    png = read_png(str(OUT / df.at[slot, "png"]))
    if png is None:
        return None
    return png_to_vel(png) if is_vel(stream) else png_to_rain(png)


def frame_rain(stream: str, slot: str) -> np.ndarray | None:
    return None if is_vel(stream) else frame_values(stream, slot)


def slot_time(slot: str) -> dt.datetime:
    return dt.datetime.strptime(slot, "%Y%m%d%H%M")


def fmt_slot(slot: str) -> str:
    t = slot_time(slot)
    return f"{(t + VN):%d/%m/%Y %H:%M} giờ VN ({t:%H:%M} UTC)"


# radial velocity (m/s): blue = towards the radar, red = away from it
VEL_LEVELS = [-30, -20, -15, -10, -6, -3, -1, 1, 3, 6, 10, 15, 20, 30]
VEL_COLORS = ["#053061", "#2166ac", "#4393c3", "#92c5de", "#c5dfec", "#e6eff4", "#f2f2f2", "#f8e1d6", "#f9c5ab",
              "#f4a582", "#d6604d", "#b2182b", "#67001f"]
SCALES = {"rain": (LEVELS, COLORS, "Mưa", "mm/h"), "vel": (VEL_LEVELS, VEL_COLORS, "Vận tốc hướng tâm", "m/s")}


# One uint8 image per frame for both kinds: rain classes 0..10, velocity classes 11..23 on one palette,
# 255 = transparent. ~0.3 MB raw (and compressible) instead of two float32 layers with value planes;
# the hover label is looked up in the browser (CustomJSHover).
PALETTE = COLORS + VEL_COLORS
OFFSET = {"rain": 0, "vel": len(COLORS)}
TRANSPARENT = 255


def class_labels() -> list[str]:
    out = []
    for kind in ("rain", "vel"):
        levels, _, _, unit = SCALES[kind]
        out += [f"{a:g} – {b:g} {unit}" for a, b in zip(levels[:-1], levels[1:])]
    return out


def class_array(values: np.ndarray | None, kind: str = "rain") -> np.ndarray:
    """Display raster of colour classes (row 0 = north), TRANSPARENT where nothing is shown."""
    levels, colors = SCALES[kind][:2]
    img = np.full(grid()["valid"].shape, np.nan, np.float32) if values is None else to_display(values)
    cls = (np.clip(np.digitize(img, levels) - 1, 0, len(colors) - 1) + OFFSET[kind]).astype(np.uint8)
    # transparent: no rain (rain) / no echo (velocity), and outside coverage
    cls[~(img >= levels[0]) if kind == "rain" else np.isnan(img)] = TRANSPARENT
    return cls


def value_image(values: np.ndarray | None, kind: str = "rain", alpha: float = 0.85, title: str = ""):
    cls = class_array(values, kind)
    x0, y0, x1, y1 = grid()["bounds"]
    h, w = cls.shape
    xs = x0 + (np.arange(w) + 0.5) * (x1 - x0) / w
    ys = y1 - (np.arange(h) + 0.5) * (y1 - y0) / h
    return hv.Image((xs, ys, cls), kdims=["x", "y"], vdims=["cls"]).opts(alpha=alpha, title=title)


def _png_palette() -> list[int]:
    rgb = [int(c[i:i + 2], 16) for c in PALETTE for i in (1, 3, 5)]
    return rgb + [0] * (768 - len(rgb))


@pn.cache(max_items=24)
def frame_pngs(stream: str, day: str) -> list[str]:
    """Every frame of a day as a palette PNG data URL (~10-40 KB each), for playback in the browser."""
    import base64
    import io

    from PIL import Image

    kind, pal, urls = "vel" if is_vel(stream) else "rain", _png_palette(), []
    for slot in catalog()[stream][1].get(day, []):
        im = Image.fromarray(class_array(frame_values(stream, slot), kind), "P")
        im.putpalette(pal)
        buf = io.BytesIO()
        im.save(buf, "PNG", transparency=TRANSPARENT, compress_level=6)
        urls.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    return urls


def rain_image(rain: np.ndarray | None, alpha: float = 0.85, title: str = ""):
    return value_image(rain, "rain", alpha, title)


# ---------------------------------------------------------------------------- look & feel

# Per-session theme (the template's light/dark toggle reloads the page with ?theme=...). Colours are CSS
# custom properties on :root, so they also reach inside the widgets' shadow DOM (via `stylesheets`).
THEME = {"dark": True}
TOKENS = {
    "dark": {"bg": "#0e1318", "surface": "#161d24", "surface-2": "#1d252e", "border": "#2a343f",
             "text": "#e6ebf0", "muted": "#94a2b0", "accent": "#4ea1ff", "accent-ink": "#06121f"},
    "light": {"bg": "#f4f6f8", "surface": "#ffffff", "surface-2": "#f0f3f6", "border": "#d9e0e7",
              "text": "#17212b", "muted": "#5c6b7a", "accent": "#1f6fd1", "accent-ink": "#ffffff"},
}


def css_tokens() -> str:
    t = TOKENS["dark" if THEME["dark"] else "light"]
    return ":root {" + "".join(f"--rv-{k}: {v};" for k, v in t.items()) + "}"


APP_CSS = """
.rv-iconbtn { display: inline-flex; align-items: center; justify-content: center; width: 34px; height: 34px;
  border: 1px solid var(--rv-border); border-radius: 8px; background: var(--rv-surface); color: var(--rv-text);
  text-decoration: none; font-size: 16px; } .rv-iconbtn:hover { border-color: var(--rv-accent); }
.rv-iconbtn:focus-visible { outline: 2px solid var(--rv-accent); outline-offset: 2px; }
.rv-brand { font-size: 18px; font-weight: 650; color: var(--rv-text); line-height: 1.2; }
.rv-brand .sub { font-size: 12px; font-weight: 400; color: var(--rv-muted); margin-top: 2px; }
.rv-section { font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
  color: var(--rv-muted); margin: 6px 0 2px; }
.rv-row { display: flex; align-items: stretch; gap: 12px; }
.rv-hint { font-size: 12px; color: var(--rv-muted); }
.rv-stats { display: flex; flex-wrap: wrap; align-items: stretch; gap: 0; border: 1px solid var(--rv-border);
  border-radius: 10px; background: var(--rv-surface); color: var(--rv-text); min-height: 64px; }
.rv-stat { padding: 10px 18px; border-right: 1px solid var(--rv-border); min-width: 120px; }
.rv-stat:last-child { border-right: none; }
.rv-stat .k { font-size: 12px; color: var(--rv-muted); white-space: nowrap; }
.rv-stat .v { font-size: 20px; font-weight: 600; font-variant-numeric: tabular-nums; line-height: 1.3; }
.rv-stat .v small { font-size: 12px; font-weight: 400; color: var(--rv-muted); margin-left: 3px; }
.rv-stat.wide { flex: 1 1 220px; }
.rv-legend { display: flex; align-items: center; gap: 10px; color: var(--rv-text); font-size: 12px; }
.rv-legend .bar { display: flex; }
.rv-legend .c { width: 34px; height: 10px; }
.rv-legend .c:first-child { border-radius: 3px 0 0 3px; } .rv-legend .c:last-child { border-radius: 0 3px 3px 0; }
.rv-legend .ticks { display: flex; font-size: 10.5px; color: var(--rv-muted); font-variant-numeric: tabular-nums; }
.rv-legend .ticks span { width: 34px; margin-left: -6px; }
.rv-note { font-size: 12px; color: var(--rv-muted); padding: 2px 2px 0; }
"""

# the template shell (light DOM)
SHELL_CSS = """
#header, #header-design-provider { display: none !important; }  /* no top bar: title + theme switch sit atop the sidebar */
#container, #content, #main, #sidebar { height: 100vh !important; max-height: 100vh !important; }  /* was 100vh - header */
#sidebar { background: var(--rv-bg) !important; border-right: 1px solid var(--rv-border); }
"""
# sidebar groups and the clock card
CARD_CSS = [""":host { background: var(--rv-surface); border: 1px solid var(--rv-border); border-radius: 10px;
  padding: 6px 4px 8px; }"""]
TIMEBAR_CSS = CARD_CSS  # forecast tab: clock + lead player
# widgets, themed with the --rv-* tokens (each widget renders in its own shadow DOM)
SEGMENT_CSS = ["""
.bk-btn-group { gap: 0; }
.bk-btn { background: transparent !important; border: 1px solid var(--rv-border) !important; color: var(--rv-text) !important;
  font-size: 13px !important; min-height: 32px; box-shadow: none !important; }
.bk-btn:hover:not(.bk-active) { background: var(--rv-surface-2) !important; }
.bk-btn.bk-active { background: var(--rv-accent) !important; border-color: var(--rv-accent) !important;
  color: var(--rv-accent-ink) !important; font-weight: 600; }
"""]
FIELD_CSS = ["""
label { font-size: 12px !important; color: var(--rv-muted) !important; margin-bottom: 2px; }
select, input { background: var(--rv-surface-2) !important; color: var(--rv-text) !important;
  border: 1px solid var(--rv-border) !important; border-radius: 6px !important; min-height: 32px; font-size: 13px !important; }
select:focus, input:focus { border-color: var(--rv-accent) !important; outline: none; }
"""]
ICON_BTN_CSS = [""".bk-btn { background: var(--rv-surface-2) !important; border: 1px solid var(--rv-border) !important;
  color: var(--rv-text) !important; border-radius: 6px !important; min-height: 32px; box-shadow: none !important; }
.bk-btn:hover { border-color: var(--rv-accent) !important; }"""]
LINK_BTN_CSS = [""".bk-btn { background: transparent !important; border: none !important; color: var(--rv-muted) !important;
  font-size: 12px !important; box-shadow: none !important; } .bk-btn:hover { color: var(--rv-accent) !important; }"""]
# a checkbox drawn as a switch (still an <input type=checkbox>, so keyboard and screen readers keep working)
SWITCH_CSS = ["""
:host, label { display: flex !important; align-items: center; gap: 10px; cursor: pointer; }
.bk-label, label { font-size: 13px; color: var(--rv-text); }
input[type=checkbox] { appearance: none; -webkit-appearance: none; flex: none; width: 34px; height: 20px; margin: 0;
  border-radius: 10px; background: var(--rv-border); position: relative; cursor: pointer; transition: background .15s; }
input[type=checkbox]::after { content: ""; position: absolute; top: 3px; left: 3px; width: 14px; height: 14px;
  border-radius: 50%; background: #fff; transition: left .15s; }
input[type=checkbox]:checked { background: var(--rv-accent); }
input[type=checkbox]:checked::after { left: 17px; }
input[type=checkbox]:focus-visible { outline: 2px solid var(--rv-accent); outline-offset: 2px; }
"""]
SLIDER_CSS = ["""
.bk-input-group > div:first-child, label { font-size: 12px; color: var(--rv-muted); }
.noUi-target { background: var(--rv-border) !important; border: none !important; box-shadow: none !important; height: 4px !important; }
.noUi-connect { background: var(--rv-accent) !important; }
.noUi-handle { width: 14px !important; height: 14px !important; right: -7px !important; top: -5px !important;
  border-radius: 50% !important; border: 2px solid var(--rv-accent) !important; background: var(--rv-surface) !important;
  box-shadow: none !important; }
.noUi-handle::before, .noUi-handle::after { display: none !important; }
"""]
TABLE_CSS = ["""
.tabulator { background: transparent !important; border: none !important; font-size: 13px !important; }
.tabulator .tabulator-header { background: transparent !important; border-bottom: 1px solid var(--rv-border) !important;
  color: var(--rv-muted) !important; font-weight: 500 !important; }
.tabulator .tabulator-header .tabulator-col { background: transparent !important; border: none !important; }
.tabulator .tabulator-tableholder, .tabulator .tabulator-table { background: transparent !important; }
.tabulator-row { background: transparent !important; color: var(--rv-text) !important; border: none !important;
  border-bottom: 1px solid var(--rv-border) !important; min-height: 30px; }
.tabulator-row .tabulator-cell { border: none !important; padding: 6px 8px !important; }
.tabulator-row:hover { background: var(--rv-surface-2) !important; cursor: pointer; }
.tabulator-row.tabulator-selected { background: var(--rv-surface-2) !important; box-shadow: inset 3px 0 0 var(--rv-accent); }
"""]
# Panel's player: keep step/play/pause, drop the speed and reverse buttons (speed has its own control)
PLAYER_CSS = ["""
.slower, .faster, .reverse { display: none !important; }
button { background: var(--rv-surface-2) !important; color: var(--rv-text) !important; border: 1px solid var(--rv-border) !important;
  border-radius: 6px !important; width: 34px !important; height: 30px !important; margin: 0 2px !important; }
button:hover { border-color: var(--rv-accent) !important; }
button.play { background: var(--rv-accent) !important; color: var(--rv-accent-ink) !important;
  border-color: var(--rv-accent) !important; width: 44px !important; }
input[type=range] { accent-color: var(--rv-accent); width: 100%; }
.bk-input-group { padding: 0 !important; }
.bk-input-group > label, .pn-loading { color: var(--rv-muted); }
"""]


def legend_html(kind: str) -> str:
    """Colour legend as HTML (the observation map swaps rain/velocity, a Bokeh colour bar cannot)."""
    levels, colors, label, unit = SCALES[kind]
    cells = "".join(f'<div class="c" style="background:{c}"></div>' for c in colors)
    ticks = "".join(f"<span>{v:g}</span>" for v in levels)
    return (f'<div class="rv-legend"><div><b>{label}</b><br><span class="rv-hint">{unit}</span></div>'
            f'<div><div class="bar">{cells}</div><div class="ticks">{ticks}</div></div></div>')


CLOCK_T = "font-size:26px;font-weight:650;font-variant-numeric:tabular-nums;color:var(--rv-text);line-height:1.15"
CLOCK_D = "font-size:12px;color:var(--rv-muted);white-space:nowrap"


def clock_html(slot: str | None, detail: str | None = None) -> str:
    """Big local time + date line. Inline styles: it also goes into a Bokeh Div, whose stylesheets do
    not reach the HTML content."""
    if not slot or slot == "-":
        big, small = "--:--", "Chưa có dữ liệu"
    else:
        t = slot_time(slot)
        big, small = f"{(t + VN):%H:%M}", detail or f"{(t + VN):%d/%m/%Y} · giờ VN · {t:%H:%M} UTC"
    return f'<div style="min-width:200px"><div style="{CLOCK_T}">{big}</div><div style="{CLOCK_D}">{small}</div></div>'



def stat(k: str, v: str, unit: str = "", wide: bool = False) -> str:
    return (f'<div class="rv-stat{" wide" if wide else ""}"><div class="k">{k}</div>'
            f'<div class="v">{v}<small>{unit}</small></div></div>')


def image_opts():
    from bokeh.models import CustomJSHover

    label = CustomJSHover(args={"labels": class_labels()},
                          code="const i = Math.round(value); return i < labels.length ? labels[i] : 'không có';")
    return hv.opts.Image(cmap=PALETTE, clim=(-0.5, len(PALETTE) - 0.5), colorbar=False,
                         clipping_colors={"max": "transparent", "NaN": "transparent"}, tools=["hover"],
                         hover_tooltips=[("Giá trị", "@cls{custom}")], hover_formatters={"@cls": label})


MAP_OPTS = dict(xaxis=None, yaxis=None, active_tools=["wheel_zoom", "pan"], responsive=True)


# ---------------------------------------------------------------------------- motion (pysteps)


def lucas_kanade(frames: np.ndarray, factor: int = 2) -> np.ndarray:
    """Optical flow of rain frames (T, H, W) mm/h -> (2, H, W) pixels per 10 min (u east, v down).

    Computed on a `factor`x coarser grid (the flow is smooth; ~4x faster), then expanded back.
    """
    from pysteps import motion

    t, h, w = frames.shape
    r = np.nan_to_num(frames, nan=0.0).reshape(t, h // factor, factor, w // factor, factor).mean(axis=(2, 4))
    db = np.where(r >= 0.1, 10 * np.log10(np.maximum(r, 0.1)), -15.0)
    V = motion.get_method("LK")(db, verbose=False) * factor
    return np.repeat(np.repeat(V, factor, axis=1), factor, axis=2).astype(np.float32)


@pn.cache(max_items=300)
def motion_field(stream: str, slot: str):
    t = slot_time(slot)
    frames = [frame_rain(stream, (t - k * SLOT).strftime("%Y%m%d%H%M")) for k in (2, 1, 0)]
    if any(f is None for f in frames) or np.nansum(frames[-1] > 0.5) < 50:
        return None
    return lucas_kanade(np.stack(frames))


def vectors_element(V: np.ndarray | None, rain: np.ndarray | None, step: int = 20):
    if V is None or rain is None:
        return hv.VectorField([], vdims=["Angle", "length", "speed"])
    G = grid()
    rr, cc = np.meshgrid(np.arange(step // 2, G["size"], step), np.arange(step // 2, G["size"], step), indexing="ij")
    blocks = np.nan_to_num(rain)[: G["size"] // step * step, : G["size"] // step * step]
    wet = blocks.reshape(G["size"] // step, step, G["size"] // step, step).max(axis=(1, 3)) >= 0.5
    rr, cc = rr[: wet.shape[0], : wet.shape[1]][wet], cc[: wet.shape[0], : wet.shape[1]][wet]
    u, v = V[0][rr, cc], V[1][rr, cc]
    x, y = cell_xy(rr, cc)
    speed = np.hypot(u, v) * G["res"] * 6  # px / 10 min -> km/h
    # fixed scale (80 km/h = one grid step), not per frame, so arrow lengths compare across times
    return hv.VectorField((x, y, np.arctan2(-v, u), np.clip(speed / 80, 0.05, 1), speed),
                          vdims=["Angle", "length", "speed"])


VECTOR_OPTS = hv.opts.VectorField(magnitude="length", pivot="tail", color="#111", line_width=1.6,
                                  tools=["hover"], hover_tooltips=[("Tốc độ di chuyển", "@speed{0} km/h")])


def motion_summary(V: np.ndarray | None, rain: np.ndarray | None) -> str:
    if V is None or rain is None:
        return ""
    w = np.nan_to_num(rain)
    if w.sum() <= 0:
        return ""
    u, v = (V[0] * w).sum() / w.sum(), (V[1] * w).sum() / w.sum()
    speed = np.hypot(u, v) * grid()["res"] * 6
    bearing = (np.degrees(np.arctan2(u, -v)) + 360) % 360  # direction of travel, clockwise from north
    names = ["Bắc", "Đông Bắc", "Đông", "Đông Nam", "Nam", "Tây Nam", "Tây", "Tây Bắc"]
    return f"**Mây mưa di chuyển:** về hướng **{names[int((bearing + 22.5) // 45) % 8]}** ({bearing:.0f}°), ~**{speed:.0f} km/h**"


# ---------------------------------------------------------------------------- tab 1: observations


def widget_stream(**widgets) -> hv.streams.Stream:
    """One HoloViews stream mirroring the widgets' values (kwarg name -> widget, or any Parameterized
    with a `value` parameter).

    DynamicMaps are driven by this explicit stream instead of pn.bind: under `panel serve`, pn.bind-based
    DynamicMaps inside these overlays were not refreshed when a widget changed from a callback.
    """
    clash = [k for k in widgets if hasattr(hv.streams.Stream, k)]  # e.g. "event", "name"
    assert not clash, f"stream parameter names clash with Stream attributes: {clash}"
    stream = hv.streams.Stream.define("View", **{k: w.value for k, w in widgets.items()})()

    def push(*_):
        stream.event(**{k: w.value for k, w in widgets.items()})

    for w in widgets.values():
        w.param.watch(push, "value")
    return stream


def rainy_days(stream: str) -> pd.DataFrame:
    """Days ranked by rain area; a 3-frame rolling median keeps one bad frame from ranking a day."""
    df, _ = catalog()[stream]
    day = df.index.str[:8]
    cov = df["cov20"].astype(float).rolling(3, center=True, min_periods=1).median()
    g = pd.DataFrame({"day": day, "cov": cov.values, "rain": df["mean_rain"].astype(float).values}).groupby("day")
    t = pd.DataFrame({"max_cov": g["cov"].max() * 100, "wet_slots": g["cov"].apply(lambda c: int((c >= 0.01).sum())),
                      "max_mean_rain": g["rain"].max()}).sort_values("max_cov", ascending=False).head(60)
    vel = is_vel(stream)
    return pd.DataFrame({"Ngày": [f"{d[6:8]}/{d[4:6]}/{d[:4]}" for d in t.index],
                         ("Tín hiệu %" if vel else "Mưa %"): t["max_cov"].round(1).values,
                         "Số mốc": t["wet_slots"].values,
                         ("|v| TB lớn nhất (m/s)" if vel else "Mưa TB lớn nhất (mm/h)"): t["max_mean_rain"].round(2).values,
                         "_day": t.index})


KIND_LABELS = {"rain": "Mưa", "vel": "Gió hướng tâm"}
TASK_LABELS = {"CD1": "Tầm xa 300 km", "CD2": "Tầm gần 120 km"}
FIELD_LABELS = {"cmax": "Cực đại theo cột (nên dùng)", "ppi": "Góc nâng thấp 0,5°", "cappi": "CAPPI",
                "rate": "Cường độ mưa do radar tính"}
SPEEDS = {"0,5×": 800, "1×": 400, "2×": 200, "4×": 100, "8×": 50}  # ms per frame


def stream_parts(stream: str) -> tuple[str, str, str]:
    """"NHB_CD1_cmax" -> ("rain", "CD1", "cmax")."""
    _, task, field = stream.split("_", 2)
    return ("vel" if field == "vel" else "rain"), task, field


def html(obj="", **kw) -> pn.pane.HTML:
    """HTML pane styled by APP_CSS (panes live in shadow DOM: global CSS does not reach them)."""
    return pn.pane.HTML(obj, stylesheets=[APP_CSS], **kw)


def section(title: str) -> pn.pane.HTML:
    return html(f'<div class="rv-section">{title}</div>', margin=(0, 10))


def card(title: str, *objects, **kw) -> pn.Column:
    """A titled group in the sidebar."""
    return pn.Column(section(title), *objects, stylesheets=CARD_CSS, sizing_mode="stretch_width",
                     margin=(6, 8), **kw)


def stats_html(stream: str, slot: str, show_vec: bool) -> str:
    if slot in (None, "-"):
        return '<div class="rv-stats">' + stat("Dữ liệu", "—", wide=True) + "</div>"
    r = catalog()[stream][0].loc[slot]
    if is_vel(stream):
        cells = [stat("Vùng có tín hiệu", f"{float(r['cov20']) * 100:.1f}", "%"),
                 stat("|v| ≥ 10 m/s", f"{float(r['cov35']) * 100:.1f}", "%"),
                 stat("|v| cực đại", f"{float(r['max_dbz']):.1f}", "m/s"),
                 stat("|v| trung bình", f"{float(r['mean_rain']):.1f}", "m/s"),
                 stat("Cách đọc", '<span style="font-size:13px;font-weight:400">xanh: về phía radar · đỏ: ra xa — '
                      "gió thổi từ phía xanh sang phía đỏ</span>", wide=True)]
    else:
        cells = [stat("Diện tích mưa (≥20 dBZ)", f"{float(r['cov20']) * 100:.1f}", "%"),
                 stat("Mưa to (≥35 dBZ)", f"{float(r['cov35']) * 100:.1f}", "%"),
                 stat("Phản hồi cực đại", f"{float(r['max_dbz']):.0f}", "dBZ"),
                 stat("Mưa trung bình", f"{float(r['mean_rain']):.2f}", "mm/h")]
        if show_vec:
            m = motion_summary(motion_field(stream, slot), frame_rain(stream, slot))
            cells.append(stat("Mây mưa di chuyển", m.replace("**", "").replace("Mây mưa di chuyển: ", "")
                              if m else '<span style="font-size:13px;font-weight:400">không đủ mưa để tính</span>',
                              wide=True))
    qc = f" · đã lọc nhiễu {int(float(r['qc_rays']))} tia" if "qc_rays" in r and float(r["qc_rays"] or 0) > 0 else ""
    return (f'<div class="rv-stats">{"".join(cells)}</div>'
            f'<div class="rv-note">Nguồn: {r["source"]} ({r["kind"]}){qc}</div>')


def observation_tab():
    names = streams()
    start = "NHB_CD1_cmax" if "NHB_CD1_cmax" in names else names[0]
    parts = {s: stream_parts(s) for s in names}
    w_stream = pn.widgets.Select(options=names, value=start, visible=False)  # the source of truth

    # -- data choice in words, mapped onto w_stream
    k0, t0, f0 = parts[start]
    kinds = [k for k in KIND_LABELS if any(p[0] == k for p in parts.values())]
    seg = dict(button_type="default", sizing_mode="stretch_width", margin=(4, 10), stylesheets=SEGMENT_CSS)
    w_kind = pn.widgets.RadioButtonGroup(options={KIND_LABELS[k]: k for k in kinds}, value=k0, **seg)
    w_task = pn.widgets.RadioButtonGroup(options={TASK_LABELS.get(t0, t0): t0}, value=t0, **seg)
    w_field = pn.widgets.Select(name="Kiểu ảnh", options={FIELD_LABELS.get(f0, f0): f0}, value=f0,
                                sizing_mode="stretch_width", margin=(4, 10), stylesheets=FIELD_CSS)
    busy = []

    def choices(*_):
        if busy:
            return
        busy.append(1)
        try:
            kind = w_kind.value
            tasks = sorted({p[1] for p in parts.values() if p[0] == kind})
            task = w_task.value if w_task.value in tasks else tasks[0]
            w_task.param.update(options={TASK_LABELS.get(t, t): t for t in tasks}, value=task)
            fields = [f for f in list(FIELD_LABELS) + ["vel"] if (kind, task, f) in parts.values()]
            field = w_field.value if w_field.value in fields else fields[0]
            w_field.param.update(options={FIELD_LABELS.get(f, f): f for f in fields}, value=field,
                                 visible=kind == "rain" and len(fields) > 1)
            stream = next(s for s, p in parts.items() if p == (kind, task, field))
            if w_stream.value != stream:
                w_stream.value = stream
        finally:
            busy.clear()

    choices()
    for w in (w_kind, w_task, w_field):
        w.param.watch(choices, "value")

    # -- day + time
    w_date = pn.widgets.DatePicker(name="", sizing_mode="stretch_width", margin=(4, 4), stylesheets=FIELD_CSS)
    w_prev = pn.widgets.Button(icon="chevron-left", width=38, margin=(4, 0, 4, 10), description="Ngày trước",
                               stylesheets=ICON_BTN_CSS)
    w_next = pn.widgets.Button(icon="chevron-right", width=38, margin=(4, 10, 4, 0), description="Ngày sau",
                               stylesheets=ICON_BTN_CSS)
    w_time = pn.widgets.DiscretePlayer(name="", options=["-"], value="-", interval=SPEEDS["1×"], loop_policy="loop",
                                       show_value=False, show_loop_controls=False, sizing_mode="stretch_width",
                                       visible_buttons=["first", "previous", "pause", "play", "next", "last"],
                                       stylesheets=PLAYER_CSS, margin=(2, 10))
    w_rate = pn.widgets.RadioButtonGroup(name="Tốc độ", options=list(SPEEDS), value="1×", button_type="default",
                                         sizing_mode="stretch_width", margin=(4, 10), stylesheets=SEGMENT_CSS)
    w_smooth = pn.widgets.Checkbox(name="Chiếu mượt (phát trong trình duyệt)", value=True, margin=(6, 10),
                                   stylesheets=SWITCH_CSS)
    w_rate.param.watch(lambda e: setattr(w_time, "interval", SPEEDS[e.new]), "value")

    # -- display
    w_tiles = pn.widgets.Select(name="Bản đồ nền", options=list(TILES), value="Nền tối" if THEME["dark"] else "Nền sáng",
                                sizing_mode="stretch_width", margin=(4, 10), stylesheets=FIELD_CSS)
    w_alpha = pn.widgets.FloatSlider(name="Độ đậm lớp radar", start=0.2, end=1, step=0.05, value=0.85,
                                     sizing_mode="stretch_width", margin=(4, 14, 8, 14), stylesheets=SLIDER_CSS)
    w_lines = pn.widgets.Checkbox(name="Bờ biển, tỉnh, vòng bán kính", value=True, margin=(6, 10),
                                  stylesheets=SWITCH_CSS)
    w_vec = pn.widgets.Checkbox(name="Mũi tên hướng di chuyển mây mưa", value=False, margin=(6, 10),
                                stylesheets=SWITCH_CSS)
    w_window = pn.widgets.RadioButtonGroup(options=["1 ngày", "3 ngày", "7 ngày"], value="1 ngày", button_type="default",
                                           width=210, margin=(0, 10), stylesheets=SEGMENT_CSS)
    w_reload = pn.widgets.Button(name="Tải lại danh sách", icon="refresh", sizing_mode="stretch_width", margin=(0, 10),
                                 stylesheets=LINK_BTN_CSS)
    table = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, disabled=True, selectable=1, height=300,
                                 hidden_columns=["_day"], layout="fit_columns", sizing_mode="stretch_width",
                                 theme="simple", stylesheets=TABLE_CSS, margin=(2, 10))

    def days_of(stream):
        return sorted(catalog()[stream][1])

    def set_day(day: str, keep_time: str | None = None):
        slots = catalog()[w_stream.value][1].get(day, [])
        if not slots:
            return
        df = catalog()[w_stream.value][0].loc[slots]
        pick = next((s for s in slots if keep_time and s[8:] == keep_time), None)
        pick = pick or df["cov20"].astype(float).idxmax()
        w_time.param.update(options=slots, value=pick)
        d = dt.date(int(day[:4]), int(day[4:6]), int(day[6:]))
        if w_date.value != d:
            w_date.value = d

    def on_stream(*_):
        days = days_of(w_stream.value)
        w_date.enabled_dates = [dt.date(int(d[:4]), int(d[4:6]), int(d[6:])) for d in days]
        ranked = rainy_days(w_stream.value)
        table.param.update(value=ranked, hidden_columns=["_day", ranked.columns[3]])
        cur = w_date.value.strftime("%Y%m%d") if w_date.value else None
        keep = w_time.value[8:] if w_time.value not in (None, "-") else None
        set_day(cur if cur in days else table.value["_day"].iloc[0], keep)

    def on_date(event):
        if event.new:
            day = event.new.strftime("%Y%m%d")
            if not w_time.options or w_time.options[0][:8] != day:
                set_day(day, w_time.value[8:] if w_time.value not in (None, "-") else None)

    def step_day(delta):
        days = days_of(w_stream.value)
        cur = w_time.value[:8] if w_time.value not in (None, "-") else days[0]
        i = max(0, min(len(days) - 1, (days.index(cur) if cur in days else 0) + delta))
        set_day(days[i], w_time.value[8:] if w_time.value not in (None, "-") else None)

    def on_table(event):
        if event.new:
            set_day(table.value["_day"].iloc[event.new[0]])

    def on_reload(_):
        catalog.clear()
        w_stream.options = streams()
        on_stream()
        pn.state.notifications.info("Đã tải lại danh sách dữ liệu", duration=2000)

    w_stream.param.watch(on_stream, "value")
    w_date.param.watch(on_date, "value")
    w_prev.on_click(lambda _: step_day(-1))
    w_next.on_click(lambda _: step_day(1))
    table.param.watch(on_table, "selection")
    w_reload.on_click(on_reload)
    on_stream()

    # -- map: fixed layers, never rebuilt (rebuilt maps keep their stream subscriptions alive)
    x0, y0, x1, y1 = grid()["bounds"]

    def vec_el(stream, slot, show):
        if not show or slot == "-" or is_vel(stream):
            return vectors_element(None, None)
        return vectors_element(motion_field(stream, slot), frame_rain(stream, slot))

    # "Smooth" playback runs in the browser: the day's frames are sent once as PNG data URLs and a JS
    # callback on the player swaps them (and the clock). The server side (hover image, stats, red time
    # lines, arrows) follows `shown`, which tracks the player only while it is paused - otherwise every
    # played frame would queue a server round trip (~0.2 s) and the server would fall behind.
    class Shown(param.Parameterized):
        value = param.Parameter(default=w_time.value)

    shown = Shown()

    def sync_shown(*_):
        playing = getattr(w_time, "direction", 0) != 0
        if not (w_smooth.value and playing) and shown.value != w_time.value:
            shown.value = w_time.value

    for name in ("value", "direction"):
        if name in w_time.param:
            w_time.param.watch(sync_shown, name)
    w_smooth.param.watch(sync_shown, "value")

    frames_src = ColumnDataSource({"url": []})
    labels_src = ColumnDataSource({"label": []})
    shown_src = ColumnDataSource({"url": [""], "x": [x0], "y": [y1], "w": [x1 - x0], "h": [y1 - y0]})
    clock = Div(text=clock_html(w_time.value))
    client = {"renderer": None}

    def add_client_layer(plot, element):
        if client["renderer"] is None:  # hooks also run on updates
            r = plot.state.image_url(url="url", x="x", y="y", w="w", h="h", anchor="top_left", source=shown_src,
                                     global_alpha=w_alpha.value)
            r.visible = w_smooth.value
            plot.state.renderers.remove(r)
            plot.state.renderers.insert(2, r)  # above the tiles and the hover image, below lines/arrows
            client["renderer"] = r

    def day_payload():
        slots = list(w_time.options) if w_time.value not in (None, "-") else []
        urls = frame_pngs(w_stream.value, w_time.value[:8]) if w_smooth.value and slots else []
        i = slots.index(w_time.value) if w_time.value in slots else 0
        return urls, [clock_html(s) for s in slots], (urls[i] if i < len(urls) else "")

    def push_day(*_):
        urls, labels, current = day_payload()

        def apply():
            frames_src.data = {"url": urls}
            labels_src.data = {"label": labels}
            shown_src.data = dict(shown_src.data, url=[current])
        pn.state.execute(apply, schedule=True)

    def style_client(*_):
        def apply():
            r = client["renderer"]
            if r is not None:
                r.visible, r.glyph.global_alpha = w_smooth.value, w_alpha.value
        pn.state.execute(apply, schedule=True)

    w_time.param.watch(lambda e: push_day() if e.new and e.new != "-" and (e.old in (None, "-") or e.new[:8] != e.old[:8])
                       else None, "value")
    w_stream.param.watch(push_day, "value")
    w_smooth.param.watch(push_day, "value")
    for w in (w_smooth, w_alpha):
        w.param.watch(style_client, "value")
    urls, labels, current = day_payload()  # first day: models not in a document yet
    frames_src.data, labels_src.data = {"url": urls}, {"label": labels}
    shown_src.data = dict(shown_src.data, url=[current])
    w_time.jscallback(args={"frames": frames_src, "labels": labels_src, "shown": shown_src, "clock": clock}, value="""
        const i = cb_obj.value;
        const u = frames.data.url[i];
        if (u !== undefined) { shown.data = Object.assign({}, shown.data, {url: [u]}); }
        const l = labels.data.label[i];
        if (l !== undefined) { clock.text = l; }""")

    # one stream per kind of change, so a time step only re-sends what depends on the time
    frame = widget_stream(stream=w_stream, slot=shown, alpha=w_alpha, smooth=w_smooth)
    dm_val = hv.DynamicMap(lambda stream, slot, alpha, smooth: value_image(
        frame_values(stream, slot) if slot != "-" else None, "vel" if is_vel(stream) else "rain",
        0.0 if smooth else alpha),  # smooth: the browser layer draws, this one only serves the hover
        streams=[frame]).opts(image_opts())
    # clicks arrive on a Tap stream but are kept in a plain stream: re-triggering a Tap from Python (to
    # redraw the point series after a day/stream change) does not refresh its DynamicMaps
    point = hv.streams.Stream.define("Point", x=None, y=None)()
    tap = hv.streams.Tap(source=dm_val, x=None, y=None)
    tap.add_subscriber(lambda x, y: point.event(x=x, y=y) if x is not None else None)
    marker = hv.DynamicMap(lambda x, y: hv.Points([] if x is None else [(x, y)]), streams=[point]).opts(
        hv.opts.Points(marker="x", size=16, line_width=3, color="#ff3b30"))
    arrow_color = "#f1f5f9" if THEME["dark"] else "#111111"
    the_map = (basemaps(w_tiles) * dm_val
               * hv.DynamicMap(vec_el, streams=[widget_stream(stream=w_stream, slot=shown, show=w_vec)]).opts(
                   VECTOR_OPTS, hv.opts.VectorField(color=arrow_color))
               * marker
               ).opts(hv.opts.Overlay(xlim=(x0, x1), ylim=(y0, y1), min_height=640,
                                      hooks=[add_client_layer, lines_layer(w_tiles, w_lines)], **MAP_OPTS))

    # -- charts under the map
    def timeline(stream, date):
        # recomputed per day only; the red "now" line is a separate per-frame layer
        t, cov = pd.DatetimeIndex([]), np.array([])
        df, days = catalog()[stream]
        day = date.strftime("%Y%m%d") if date else None
        if day in days:
            sub = df.loc[days[day]]
            t = pd.to_datetime(sub.index, format="%Y%m%d%H%M") + pd.Timedelta(VN)
            cov = sub["cov20"].astype(float).values * 100
        vel = is_vel(stream)
        # labels on the elements: this overlay is itself overlaid with the "now" line, whose outer
        # overlay would drop options set here on the inner one
        labels = dict(ylabel="% có tín hiệu" if vel else "% diện tích ≥20 dBZ", framewise=True,
                      title="Vùng có tín hiệu trong ngày" if vel else "Diện tích mưa trong ngày")
        return (hv.Area((t, cov), "time", "cov").opts(color=TOKENS["dark" if THEME["dark"] else "light"]["accent"],
                                                      alpha=0.25, line_alpha=0, **labels)
                * hv.Curve((t, cov), "time", "cov").opts(color=TOKENS["dark" if THEME["dark"] else "light"]["accent"],
                                                         line_width=2, tools=["hover"], **labels))

    def now_line(slot, **_):
        return hv.VLine(pd.Timestamp(slot_time(slot) + VN) if slot != "-" else pd.Timestamp("2000-01-01"))

    def point_series(x, y, stream, date, window):
        """Values at the clicked point over 1/3/7 days around `date`. Every input comes from a stream, so
        HoloViews' memoization (results cached per stream values) recomputes exactly when one changes."""
        vel = is_vel(stream)
        df, days = catalog()[stream]
        day = date.strftime("%Y%m%d") if date else None

        def plot(ts, vals, title):
            if not len(ts) and day in days:  # no point yet: keep a sensible axis (the day), not 1970
                ts = [slot_time(s) + VN for s in days[day]]
                vals = [np.nan] * len(ts)
            return hv.Curve((pd.DatetimeIndex(ts), np.asarray(vals, dtype=float)), "time", "val_pt").opts(
                color=TOKENS["dark" if THEME["dark"] else "light"]["accent"], line_width=2, tools=["hover"],
                framewise=True, title=title, ylabel="Vận tốc (m/s)" if vel else "Mưa (mm/h)")

        if x is None or day not in days:
            return plot([], [], "Bấm vào bản đồ để xem diễn biến tại một điểm")
        cell = cell_of(x, y)
        if cell is None:
            return plot([], [], "Điểm nằm ngoài vùng radar")
        n = {"1 ngày": 1, "3 ngày": 3, "7 ngày": 7}[window]
        all_days = sorted(days)
        i = all_days.index(day)
        span = all_days[max(0, i - n // 2): i - n // 2 + n] if n > 1 else [day]
        ts, vals = [], []
        for d in span:
            for s in days[d]:
                png = read_png(str(OUT / df.at[s, "png"])) if n == 1 else cv2.imread(str(OUT / df.at[s, "png"]), -1)
                if png is not None:
                    ts.append(slot_time(s) + VN)
                    if not png[cell]:
                        vals.append(np.nan)
                    else:
                        vals.append(png[cell] / 100 - 100 if vel else max(png[cell] / 10 - 3, 0))
        lon, lat = grid()["to_ll"].transform(x, y)
        where = f"{lat:.3f}°N {lon:.3f}°E"
        if vel:
            return plot(ts, vals, f"Vận tốc hướng tâm tại {where}")
        total = np.nansum(vals) / 6  # mm/h every 10 min -> mm
        return plot(ts, vals, f"Mưa tại {where} — tổng {total:.1f} mm")

    chart = dict(responsive=True, show_grid=True, xlabel="Giờ VN", framewise=True)
    ctx = widget_stream(stream=w_stream, date=w_date, window=w_window)
    dm_series = (hv.DynamicMap(point_series, streams=[point, ctx])
                 * hv.DynamicMap(now_line, streams=[frame]).opts(color="#ff3b30")
                 ).opts(hv.opts.Overlay(height=240, **chart))
    dm_timeline = (hv.DynamicMap(timeline, streams=[widget_stream(stream=w_stream, date=w_date)])
                   * hv.DynamicMap(now_line, streams=[frame]).opts(color="#ff3b30", line_width=2)
                   ).opts(hv.opts.Overlay(height=240, **chart))

    # -- layout
    # theme switch = a plain link reloading with ?theme=... (the template's own mechanism; no JS needed)
    other, glyph, tip = ("default", "☀", "Giao diện sáng") if THEME["dark"] else ("dark", "☾", "Giao diện tối")
    brand = html(f'''<div style="display:flex;align-items:center;justify-content:space-between;gap:8px">
        <div class="rv-brand">Radar Nhà Bè<div class="sub">Theo dõi mưa và gió · TP.HCM &amp; Nam Bộ</div></div>
        <a class="rv-iconbtn" href="?theme={other}" title="{tip}" aria-label="{tip}">{glyph}</a></div>''',
                 sizing_mode="stretch_width", margin=(10, 12, 4, 14))
    sidebar = pn.Column(
        brand,
        card("Dữ liệu", w_kind, w_task, w_field, w_stream),
        card("Thời gian", pn.Row(w_prev, w_date, w_next, sizing_mode="stretch_width"), w_time,
             html('<div class="rv-hint" style="margin:2px 0 -2px">Tốc độ phát</div>', margin=(0, 10)), w_rate, w_smooth),
        card("Lớp bản đồ", w_tiles, w_alpha, w_lines, w_vec),
        card("Ngày mưa nổi bật", table, w_reload),
        sizing_mode="stretch_width", margin=(4, 0))
    clock_card = pn.Column(pn.pane.Bokeh(clock, margin=(4, 12)), stylesheets=CARD_CSS, width=230, margin=(4, 12, 4, 0))
    legend = html(pn.bind(lambda s: legend_html("vel" if is_vel(s) else "rain"), w_stream), margin=(6, 4))
    hint = html('<div class="rv-hint">Cuộn để phóng to · kéo để di chuyển · rê chuột để xem giá trị · '
                "bấm một điểm để xem diễn biến tại đó</div>", align="center", margin=(6, 4))
    charts = pn.FlexBox(
        pn.pane.HoloViews(dm_timeline, linked_axes=False, sizing_mode="stretch_width", styles={"flex": "1 1 420px"}),
        pn.Column(w_window, pn.pane.HoloViews(dm_series, linked_axes=False, sizing_mode="stretch_width"),
                  styles={"flex": "1 1 420px"}),
        sizing_mode="stretch_width", gap="16px")
    main = pn.Column(
        pn.Row(clock_card, html(pn.bind(stats_html, w_stream, shown.param.value, w_vec), sizing_mode="stretch_width",
                                margin=(4, 0)), sizing_mode="stretch_width"),
        # linked_axes=False: Panel would otherwise share x/y ranges with the forecast maps
        pn.pane.HoloViews(the_map, sizing_mode="stretch_width", linked_axes=False),
        pn.Row(legend, pn.layout.HSpacer(), hint, sizing_mode="stretch_width"),
        charts,
        sizing_mode="stretch_width")
    return sidebar, main


# ---------------------------------------------------------------------------- tab 2: forecasts


def predicted(stream: str) -> list[str]:
    d = OUT / "predictions" / stream
    return sorted(p.stem for p in d.glob("*.npz") if not p.stem.endswith(".part")) if d.is_dir() else []


@pn.cache(max_items=20)
def event_data(stream: str, name: str):
    d = OUT / "events" / stream / name
    obs = np.stack([png_to_rain(read_png(str(d / f"{name}-{i:02d}.png"))) for i in range(EVENT_FRAMES)])
    pred = np.load(OUT / "predictions" / stream / f"{name}.npz")["rain"].astype(np.float32) / 10
    pred[np.isnan(obs[INPUT_FRAMES:])] = np.nan  # same coverage as the observation
    return obs, pred


def advect(field: np.ndarray, V: np.ndarray, steps: int) -> np.ndarray:
    """Semi-Lagrangian extrapolation (backward trajectories, like pysteps' extrapolation) with cv2.remap.

    pysteps.nowcasts.extrapolation takes ~5 s for 20 steps of 512x512; this takes ~0.1 s.
    """
    h, w = field.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx, dy = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    out = []
    for _ in range(steps):
        px, py = xx - dx, yy - dy
        dx += cv2.remap(V[0], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        dy += cv2.remap(V[1], px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out.append(cv2.remap(field, xx - dx, yy - dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0))
    return np.stack(out)


@pn.cache(max_items=20)
def pysteps_forecast(stream: str, name: str) -> np.ndarray:
    """Baseline: pysteps Lucas-Kanade motion of the last 3 inputs, rain advected along it (no growth/decay)."""
    obs, _ = event_data(stream, name)
    V = lucas_kanade(obs[INPUT_FRAMES - 3: INPUT_FRAMES])
    fc = advect(np.nan_to_num(obs[INPUT_FRAMES - 1]), V, EVENT_FRAMES - INPUT_FRAMES)
    fc[np.isnan(obs[INPUT_FRAMES:])] = np.nan
    return fc


def csi(obs: np.ndarray, fc: np.ndarray, thr: float) -> np.ndarray:
    ok = ~np.isnan(obs) & ~np.isnan(fc)
    o, f = (obs >= thr) & ok, (fc >= thr) & ok
    hits = (o & f).sum(axis=(1, 2))
    return hits / np.maximum(hits + (o & ~f).sum(axis=(1, 2)) + (~o & f).sum(axis=(1, 2)), 1)


def forecast_tab():
    with_pred = [s for s in streams() if predicted(s)]
    if not with_pred:
        return pn.pane.Markdown("Chưa có dự báo nào. Chạy `tools/nowcast_events.py` để tạo dự báo NowcastNet cho các event.")
    def stream_label(stream):
        kind, task, field = stream_parts(stream)
        return " · ".join([KIND_LABELS[kind], TASK_LABELS.get(task, task)] + ([FIELD_LABELS.get(field, field)]
                                                                              if kind == "rain" else []))

    w_stream = pn.widgets.Select(name="Dữ liệu", options={stream_label(s): s for s in with_pred}, value=with_pred[0],
                                 width=300, stylesheets=FIELD_CSS)
    w_event = pn.widgets.Select(name="Đợt mưa (giờ bắt đầu, giờ VN)", width=340, stylesheets=FIELD_CSS)
    w_lead = pn.widgets.DiscretePlayer(name="", options=list(range(EVENT_FRAMES)), value=INPUT_FRAMES + 5,
                                       interval=800, loop_policy="loop", show_value=False, show_loop_controls=False,
                                       visible_buttons=["first", "previous", "pause", "play", "next", "last"],
                                       stylesheets=PLAYER_CSS, sizing_mode="stretch_width", margin=(0, 8))
    w_tiles = pn.widgets.Select(name="Bản đồ nền", options=list(TILES), value="Nền tối" if THEME["dark"] else "Nền sáng",
                                width=170, stylesheets=FIELD_CSS)
    w_ps = pn.widgets.Checkbox(name="So sánh với ngoại suy theo chuyển động", value=True, align="end",
                               margin=(0, 10, 18, 10), stylesheets=SWITCH_CSS)

    meta = {}

    def event_options(stream):
        meta.clear()
        f = OUT / "events" / stream / "events.csv"
        if f.exists():
            meta.update(pd.read_csv(f, dtype={"event": str}).set_index("event")["mean_cov20"].to_dict())
        return {f"{(slot_time(n) + VN):%d/%m/%Y %H:%M} — mưa TB {meta.get(n, 0) * 100:.1f}%": n for n in predicted(stream)}

    def on_stream(*_):
        opts = event_options(w_stream.value)
        w_event.options = opts
        w_event.value = max(opts.values(), key=lambda n: meta.get(n, 0)) if opts else None  # rainiest first

    w_stream.param.watch(on_stream, "value")
    on_stream()

    def lead_text(name, k):
        if not name:
            return clock_html(None)
        t = slot_time(name) + k * SLOT
        lead = (k - (INPUT_FRAMES - 1)) * 10
        phase = f"đầu vào · khung {k + 1}/9" if k < INPUT_FRAMES else f"dự báo T+{lead} phút"
        return clock_html(t.strftime("%Y%m%d%H%M"), f"{(t + VN):%d/%m/%Y} · giờ VN · {phase}")

    def panel_el(stream, name, k, which, show_ps):
        if not name:
            return rain_image(None)
        obs, pred = event_data(stream, name)
        lead = k - INPUT_FRAMES
        if which == "obs":
            return rain_image(obs[k], title="Quan trắc (thực tế)")
        if which == "pred":
            return rain_image(pred[lead] if lead >= 0 else None,
                              title="NowcastNet" + ("" if lead >= 0 else " (chưa dự báo: đang là đầu vào)"))
        if not show_ps:
            return rain_image(None, title="Ngoại suy (đang tắt)")
        return rain_image(pysteps_forecast(stream, name)[lead] if lead >= 0 else None,
                          title="Ngoại suy theo chuyển động" + ("" if lead >= 0 else " (chưa dự báo)"))

    x0, y0, x1, y1 = grid()["bounds"]
    fview = widget_stream(stream=w_stream, case=w_event, lead=w_lead, ps=w_ps)

    def one(which):
        # fixed frame matching the grid's aspect: a responsive frame would stretch the ranges
        side = 370  # three maps side by side, no colour bars (HTML legend above)
        return (basemaps(w_tiles)
                * hv.DynamicMap(lambda stream, case, lead, ps: panel_el(stream, case, lead, which, ps),
                                streams=[fview]).opts(
                    image_opts())
                ).opts(hv.opts.Overlay(xlim=(x0, x1), ylim=(y0, y1), frame_width=side,
                                       hooks=[lines_layer(w_tiles, width=2 * side, names=False)],
                                       frame_height=int(side * (y1 - y0) / (x1 - x0)), xaxis=None, yaxis=None,
                                       active_tools=["wheel_zoom", "pan"]))

    maps = hv.Layout([one(w) for w in ("obs", "pred", "ps")]).cols(3).opts(shared_axes=True)

    def scores(stream, name, k, show_ps):
        # always 4 curves + 1 line (a DynamicMap must keep the same layers); empty data when not applicable
        leads = np.arange(1, EVENT_FRAMES - INPUT_FRAMES + 1) * 10
        none = np.full(len(leads), np.nan)
        nc = ps = {1: none, 10: none}
        if name:
            obs, pred = event_data(stream, name)
            truth = obs[INPUT_FRAMES:]
            nc = {thr: csi(truth, pred, thr) for thr in (1, 10)}
            if show_ps:
                fc = pysteps_forecast(stream, name)
                ps = {thr: csi(truth, fc, thr) for thr in (1, 10)}
        curves = []
        for model, vals, dash in (("NowcastNet", nc, "solid"), ("Ngoại suy", ps, "dashed")):
            for thr, color in ((1, TOKENS["dark" if THEME["dark"] else "light"]["accent"]), (10, "#e8457a")):
                curves.append(hv.Curve((leads, vals[thr]), "lead", "csi", label=f"{model} ≥{thr} mm/h")
                              .opts(color=color, line_dash=dash, line_width=2, tools=["hover"]))
        lead = (k - (INPUT_FRAMES - 1)) * 10
        return (hv.Overlay(curves) * hv.VLine(lead).opts(color="#ff3b30", alpha=1 if lead > 0 else 0)).opts(
            hv.opts.Overlay(height=280, responsive=True, ylim=(0, 1), show_grid=True, legend_position="top_right",
                            xlabel="Thời hạn dự báo (phút)", ylabel="CSI",
                            title="Độ chính xác theo thời hạn dự báo (CSI, càng gần 1 càng tốt)"))

    return pn.Column(
        pn.Row(w_stream, w_event, w_tiles, w_ps, sizing_mode="stretch_width"),
        pn.Row(html(pn.bind(lead_text, w_event, w_lead), margin=(0, 8)), w_lead,
               sizing_mode="stretch_width", stylesheets=TIMEBAR_CSS, margin=(8, 0, 4, 0)),
        html(legend_html("rain"), margin=(6, 4)),
        pn.pane.HoloViews(maps, sizing_mode="stretch_width", linked_axes=False),
        pn.pane.HoloViews(hv.DynamicMap(lambda stream, case, lead, ps: scores(stream, case, lead, ps),
                                        streams=[fview]), sizing_mode="stretch_width", linked_axes=False),
        html('<div class="rv-hint">Khung 1–9: dữ liệu đầu vào (80 phút trước) · khung 10–29: dự báo 10–200 phút · '
             "CSI = trúng / (trúng + bỏ sót + báo động nhầm) tại ngưỡng mưa đã ghi; càng gần 1 càng tốt.</div>"),
        sizing_mode="stretch_width")


HELP = f"""
### Dữ liệu
Ảnh radar Nhà Bè trên lưới 512×512 km (1 km/ô) quanh radar, mỗi 10 phút. Chọn ở mục **Dữ liệu** của thanh bên:

| Lựa chọn | Ý nghĩa |
|---|---|
| **Mưa** / **Gió hướng tâm** | cường độ mưa (mm/h, đổi từ dBZ theo Z = 200·R^1.6) / vận tốc gió hướng tâm (m/s) |
| **Tầm xa 300 km** / **Tầm gần 120 km** | hai chế độ quét của radar (CD1 / CD2) |
| **Cực đại cột** | phản hồi lớn nhất theo chiều cao — đủ 360°, **nên dùng** |
| **Góc 0,5°** | góc nâng thấp nhất (có một góc bị che) |
| **CAPPI**, **Cường độ radar** | sản phẩm radar tính sẵn, chỉ có vài ngày |

Gió hướng tâm: xanh = gió đi về phía radar, đỏ = đi ra xa; cặp vùng xanh–đỏ đối xứng qua radar cho biết hướng gió
(gió thổi từ phía xanh sang phía đỏ). Thời gian hiển thị theo giờ Việt Nam (UTC+7), kèm giờ UTC.

### Thao tác
- Khối **Thời gian** ở thanh bên: ‹ › hoặc lịch để đổi ngày; nút ▶ để phát, ◀ ▶ để lùi/tiến một khung, kéo thanh
  trượt để tua; **0,5× … 8×** để đổi tốc độ (1× = 2,5 khung/giây, 8× = 20 khung/giây). Giờ đang xem hiện ở ô lớn
  đầu hàng chỉ số phía trên bản đồ.
- **Chiếu mượt** (bật sẵn): khi đổi ngày, cả ngày được tải một lần vào trình duyệt (~1–2 giây) rồi phát không cần
  chờ server. Trong lúc phát, các chỉ số, giá trị khi rê chuột và mũi tên chỉ cập nhật lúc **tạm dừng**.
- **Bản đồ**: cuộn để phóng to, kéo để di chuyển, rê chuột để xem giá trị, **bấm** để xem diễn biến tại điểm đó
  (1, 3 hoặc 7 ngày) ở biểu đồ bên phải phía dưới.
- **Ngày mưa nổi bật**: bấm một dòng để chuyển tới ngày đó.
- **Mũi tên**: hướng và tốc độ di chuyển của vùng mưa (optical flow pysteps Lucas-Kanade từ 3 khung liền nhau) —
  chuyển động của mây mưa, gần với gió dẫn đường, không phải gió đo trực tiếp.
- **Bản đồ nền** cần mạng; khi không có mạng chọn "Không (offline)" — bờ biển và ranh giới tỉnh vẫn hiện
  (Natural Earth, 63 tỉnh cũ). Nút ☀/☾ ở góc phải trên để đổi giao diện sáng/tối.

### Dự báo
Tab **So sánh dự báo**: các đợt mưa đã chạy NowcastNet (`tools/nowcast_events.py`) — quan trắc, NowcastNet và
ngoại suy theo chuyển động (pysteps Lucas-Kanade, không tăng/giảm cường độ) cạnh nhau, phóng to/di chuyển đồng bộ,
kèm CSI theo thời hạn dự báo.

<span style="color:var(--rv-muted);font-size:12px">Dữ liệu: `{OUT}`</span>
"""


# the template's theme switch reloads the page with ?theme=dark|default; dark is the default here
THEME["dark"] = (pn.state.session_args.get("theme", [b"dark"])[0].decode() if pn.state.session_args else "dark") == "dark"
_t = TOKENS["dark" if THEME["dark"] else "light"]
sidebar, main = observation_tab()
template = pn.template.FastListTemplate(
    title="Radar Nhà Bè", sidebar=[sidebar], sidebar_width=330, theme="dark" if THEME["dark"] else "default",
    accent=_t["accent"], header_background=_t["surface"], header_color=_t["text"], background_color=_t["bg"],
    main_layout=None, raw_css=[css_tokens(), APP_CSS, SHELL_CSS],
    main=[pn.Tabs(("Quan trắc", main), ("So sánh dự báo", forecast_tab()),
                  ("Hướng dẫn", pn.pane.Markdown(HELP, sizing_mode="stretch_width", max_width=900)),
                  dynamic=True, sizing_mode="stretch_width")])
template.servable()
