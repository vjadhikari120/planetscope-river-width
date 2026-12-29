"""
PlanetScope  ->  water width along the transect, for every image, automatically.
================================================================================

For each PlanetScope surface-reflectance GeoTIFF (+ its UDM2 mask):
  1. NDWI = (Green - NIR) / (Green + NIR)
  2. usable pixels from UDM2 (clear, no cloud / shadow / haze)
  3. water threshold = Otsu on the NDWI of usable pixels in a window around the transect (local, not whole scene)
  4. NDWI is sampled every 0.5 m along the transect line (bilinear), and every threshold crossing is located by linear
     interpolation, so the width is SUB-PIXEL (about 1 m instead of 3 m steps)
  5. outputs per image:  wetted_width_m (sum of water segments = what the profile area needs),
     outer_extent_m (first to last bank, includes dry bars), n_segments, width_lo/hi (threshold +- delta and +-1 pixel),
     usable fraction, cloud fraction, quality status
  6. one preview PNG per image so you can look at it in seconds (SAVE_PREVIEWS)

Then:  width -> WSE (inverse of the fixed profile) -> Manning discharge   (next script).

Needs: numpy pandas geopandas shapely rasterio scipy matplotlib
Run:   python planetscope_width_at_transect.py
"""

import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import map_coordinates

DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")
PLANET_DIR = os.environ.get("PLANET_DIR", os.path.join(DATA_DIR, "planetscope"))

CONFIG = dict(
    IMG_DIR=os.path.join(PLANET_DIR, "images"),  # searched recursively
    SR_PATTERN="*_SR*.tif",  # surface-reflectance files
    UDM2_PATTERN="*_udm2*.tif",  # usable-data masks (matched to the SR file by the scene id)
    UDM2_DIR=os.path.join(PLANET_DIR, "metadata"),  # UDM2 files are searched here AND in IMG_DIR
    TRANSECT_SHP=os.path.join(
        DATA_DIR, "psscenes_and_swot", "ADCP_shp", "adcp_transect_line_pnts.shp"
    ),
    OUT_DIR=os.path.join(DATA_DIR, "psscenes_and_swot", "planet_width"),
    BAND_MODE="8band",  # the files are analytic_8b_sr_udm2: Green = band 4, NIR = band 8
    REFLECTANCE_SCALE=10000.0,
    EXTEND_M=15.0,  # measuring line = transect + this many metres at BOTH ends, only to detect "water continues"
    CLIP_TO_TRANSECT=True,  # river cannot be wider than the transect (settlement / cliff): width is counted inside it
    CORRIDOR_M=80.0,  # water threshold is estimated only from pixels this close to the line (keeps cliff shadow / roofs out)
    WINDOW_M=400.0,  # half-size of the image window read around the line
    SAMPLE_STEP_M=0.5,
    FIXED_THRESHOLD=None,  # e.g. 0.0 to skip Otsu and use a fixed NDWI threshold
    WATER_INDEX="nir",  # "nir" (per-image Otsu threshold), "nirfix" (same fixed threshold for ALL images) or "ndwi"
    NIR_THR_CLIP=(
        0.05,
        0.20,
    ),  # the per-image Otsu NIR threshold is kept inside this range (stops haze/fog outliers)
    FIXED_NIR_THRESHOLD=0.10,  # NIR surface reflectance below this = water (used by "nirfix"); tune with the printed median
    CLOUD_LIKE_MAX=0.30,  # only when no UDM2: flag the image if more than this fraction near the line looks like cloud
    THRESH_DELTA=dict(ndwi=0.10, nir=0.03, nirfix=0.03),  # width uncertainty: threshold +- this
    MIN_SEG_M=6.0,  # ignore water segments shorter than this (2 pixels)
    MIN_VALID_FRAC=0.80,  # fraction of usable pixels needed within LINE_BUF_M of the transect
    LINE_BUF_M=15.0,
    MIN_CLASS_SEP=dict(
        ndwi=0.25, nir=0.08, nirfix=0.0
    ),  # the two classes must differ by at least this, else no real water/land split
    SAVE_PREVIEWS=True,
)

BANDS = {
    "4band": dict(blue=1, green=2, red=3, nir=4),
    "8band": dict(blue=2, green=4, red=6, nir=8),
}  # 1-based


def scene_key(path):
    m = re.match(r"(\d{8}_\d{6}(?:_\d+)?_[0-9a-fA-F]{4})", os.path.basename(path))
    return m.group(1) if m else os.path.basename(path).split("_3B")[0]


def stamp(path):
    m = re.match(r"(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", os.path.basename(path))
    return pd.Timestamp(f"{m[1]}-{m[2]}-{m[3]} {m[4]}:{m[5]}:{m[6]}") if m else pd.NaT


def otsu(v, bins=256):
    h, e = np.histogram(v, bins=bins, range=(-1, 1))
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h)
    w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    var = w0 * w1 * (m0 - m1) ** 2
    i = int(np.argmax(var))
    return float(c[i]), float(m1[i] - m0[i])


def load_transect(cfg):
    g = gpd.read_file(cfg["TRANSECT_SHP"])
    geom = (
        g.geometry.iloc[0]
        if len(g) == 1
        else g.geometry.union_all() if hasattr(g.geometry, "union_all") else g.geometry.unary_union
    )
    if geom.geom_type == "MultiLineString":
        geom = max(geom.geoms, key=lambda x: x.length)
    if (
        geom.geom_type != "LineString"
    ):  # points (e.g. ADCP verticals): draw the line through the extreme points
        pts = np.array([(p.x, p.y) for p in g.geometry.explode(index_parts=False)])
        d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        i, j = np.unravel_index(np.argmax(d), d.shape)
        from shapely.geometry import LineString

        geom = LineString([pts[i], pts[j]])
    from shapely import force_2d

    return force_2d(geom), g.crs


def extend_line(ln, ext):
    from shapely.geometry import LineString

    (x1, y1), (x2, y2) = ln.coords[0][:2], ln.coords[-1][:2]
    L = float(np.hypot(x2 - x1, y2 - y1))
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    return LineString([(x1 - ux * ext, y1 - uy * ext), (x2 + ux * ext, y2 + uy * ext)]), (
        x1 - ux * ext,
        y1 - uy * ext,
        ux,
        uy,
    )


def crossings(x, mask, v, thr):
    """water segments [(start, end)] along x with sub-pixel ends from linear interpolation of v at thr."""
    segs, inside, start = [], False, None
    for k in range(len(x)):
        if mask[k] and not inside:
            inside = True
            if k == 0:
                start = x[0]
            else:
                f = (thr - v[k - 1]) / (v[k] - v[k - 1]) if v[k] != v[k - 1] else 0.0
                start = x[k - 1] + f * (x[k] - x[k - 1])
        elif not mask[k] and inside:
            inside = False
            f = (v[k - 1] - thr) / (v[k - 1] - v[k]) if v[k - 1] != v[k] else 0.0
            segs.append((start, x[k - 1] + f * (x[k] - x[k - 1])))
    if inside:
        segs.append((start, x[-1]))
    return segs


def widths_from_profile(x, v, valid, thr, min_seg):
    ok = np.isfinite(v)
    vv = np.where(ok, v, -1.0)
    segs = [s for s in crossings(x, (vv > thr) & ok, vv, thr) if s[1] - s[0] >= min_seg]
    wet = float(sum(b - a for a, b in segs))
    outer = float(segs[-1][1] - segs[0][0]) if segs else 0.0
    return wet, outer, segs


def process(sr_path, udm_path, line, line_crs, cfg):
    row = dict(file=os.path.basename(sr_path), time=stamp(sr_path), status="ok")
    b = BANDS[cfg["BAND_MODE"]]
    with rasterio.open(sr_path) as src:
        crs = src.crs
        ln0 = gpd.GeoSeries([line], crs=line_crs).to_crs(crs).iloc[0]
        ln, (ox, oy, ux, uy) = extend_line(ln0, cfg["EXTEND_M"])
        L0 = ln0.length
        px = abs(src.transform.a)
        row["pixel_m"] = px
        minx, miny, maxx, maxy = ln.bounds
        wb = (
            minx - cfg["WINDOW_M"],
            miny - cfg["WINDOW_M"],
            maxx + cfg["WINDOW_M"],
            maxy + cfg["WINDOW_M"],
        )
        win = from_bounds(*wb, transform=src.transform).round_offsets().round_lengths()
        try:
            win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        except Exception:
            row["status"] = "transect_outside_image"
            return row, None
        if win.width < 5 or win.height < 5:
            row["status"] = "transect_outside_image"
            return row, None
        g = (
            src.read(b["green"], window=win, boundless=False).astype(float)
            / cfg["REFLECTANCE_SCALE"]
        )
        n = src.read(b["nir"], window=win, boundless=False).astype(float) / cfg["REFLECTANCE_SCALE"]
        blue = (
            src.read(b["blue"], window=win, boundless=False).astype(float)
            / cfg["REFLECTANCE_SCALE"]
        )
        red = (
            src.read(b["red"], window=win, boundless=False).astype(float) / cfg["REFLECTANCE_SCALE"]
        )
        tr = src.window_transform(win)
        nodata = src.read(1, window=win) == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ndwi = (g - n) / (g + n)
    ndwi[nodata | ~np.isfinite(ndwi)] = np.nan
    usable = np.ones_like(ndwi, bool)
    row["udm2_found"] = bool(udm_path)
    if udm_path:
        with rasterio.open(udm_path) as u:
            uw = from_bounds(*wb, transform=u.transform).round_offsets().round_lengths()
            uw = uw.intersection(rasterio.windows.Window(0, 0, u.width, u.height))
            d = u.read(window=uw)
            if d.shape[1:] != ndwi.shape:  # tiny size mismatch: crop to common size
                h, w = min(d.shape[1], ndwi.shape[0]), min(d.shape[2], ndwi.shape[1])
                d, ndwi, usable = d[:, :h, :w], ndwi[:h, :w], usable[:h, :w]
                n, blue, red = n[:h, :w], blue[:h, :w], red[:h, :w]
            if d.shape[0] >= 6:  # clear, snow, shadow, light haze, heavy haze, cloud
                usable = (d[0] == 1) & (d[2] == 0) & (d[4] == 0) & (d[5] == 0)
                if d.shape[0] >= 8:  # B8 = unusable-pixel bit mask (any bit set = unusable)
                    usable &= d[7] == 0
                row["cloud_frac"] = float(((d[5] == 1) | (d[4] == 1) | (d[2] == 1)).mean())
                row["light_haze_frac"] = float((d[3] == 1).mean())
            else:
                usable = d[0] == 1
                row["cloud_frac"] = float(1 - usable.mean())
    else:
        row["cloud_frac"] = np.nan
    ndwi_u = np.where(usable, ndwi, np.nan)
    # ---- sample along the transect
    L = ln.length
    dist = np.arange(0, L + 1e-9, cfg["SAMPLE_STEP_M"])
    xs = np.array([ln.interpolate(d).x for d in dist])
    ys = np.array([ln.interpolate(d).y for d in dist])
    cols = (xs - tr.c) / tr.a - 0.5
    rows_ = (ys - tr.f) / tr.e - 0.5
    filled = np.where(np.isfinite(ndwi), ndwi, 0.0)
    v = map_coordinates(filled, [rows_, cols], order=1, mode="nearest")
    bad = (
        map_coordinates(
            (~np.isfinite(ndwi_u)).astype(float), [rows_, cols], order=1, mode="nearest"
        )
        > 0.01
    )
    v[bad] = np.nan
    # usable fraction near the line
    near = map_coordinates(usable.astype(float), [rows_, cols], order=0, mode="nearest")
    row["valid_frac_line"] = float(near.mean())
    if row["valid_frac_line"] < cfg["MIN_VALID_FRAC"]:
        row["status"] = "cloud_or_shadow_on_transect"
    # ---- two water indices (higher = more water): NDWI and (minus) NIR reflectance. Water is dark in NIR while wet
    #      gravel/sand is bright, so NIR separates water from bars better than NDWI in a braided gravel river.
    arr_nir = np.where(np.isfinite(ndwi_u) & np.isfinite(n), -n, np.nan)
    v_nir = map_coordinates(
        np.where(np.isfinite(arr_nir), arr_nir, 0.0), [rows_, cols], order=1, mode="nearest"
    )
    v_nir[bad] = np.nan
    INDEX = {"ndwi": (ndwi_u, v), "nir": (arr_nir, v_nir), "nirfix": (arr_nir, v_nir)}
    # threshold only from the corridor around the measuring line (the whole window would be dominated by vegetation)
    hh, ww = ndwi_u.shape
    gy, gx = np.mgrid[0:hh, 0:ww]
    px_x, px_y = tr.c + (gx + 0.5) * tr.a, tr.f + (gy + 0.5) * tr.e
    tproj = (px_x - ox) * ux + (px_y - oy) * uy
    perp = np.abs(-(px_x - ox) * uy + (px_y - oy) * ux)
    corridor = (perp <= cfg["CORRIDOR_M"]) & (tproj >= -50) & (tproj <= L + 50)

    # no UDM2: crude cloud/haze screen = bright, spectrally FLAT pixels (gravel rises with wavelength, cloud does not)
    if not udm_path:
        with np.errstate(divide="ignore", invalid="ignore"):
            cl = (
                (blue > 0.15)
                & (n > 0.15)
                & (np.abs(n / blue - 1) < 0.35)
                & (np.abs(red / blue - 1) < 0.35)
            )
        cl &= np.isfinite(ndwi)
        near_c = corridor & (perp <= cfg["LINE_BUF_M"] + 60)
        row["cloud_like_frac"] = float(cl[near_c].mean()) if near_c.any() else np.nan
        if row["cloud_like_frac"] > cfg["CLOUD_LIKE_MAX"] and row["status"] == "ok":
            row["status"] = "possible_cloud_or_haze"

    def measure(name):
        arr, vline = INDEX[name]
        vals = arr[np.isfinite(arr) & corridor]
        if name == "ndwi" and cfg["FIXED_THRESHOLD"] is not None:
            thr, sep = float(cfg["FIXED_THRESHOLD"]), np.nan
        elif name == "nirfix":
            thr, sep = -float(cfg["FIXED_NIR_THRESHOLD"]), np.nan
        elif vals.size > 500:
            thr, sep = otsu(vals)
            if name == "nir":  # idx = -NIR, so clip the NIR value into the plausible range
                lo_c, hi_c = cfg["NIR_THR_CLIP"]
                thr_c = -float(np.clip(-thr, lo_c, hi_c))
                row["nir_thr_was_clipped"] = bool(abs(thr_c - thr) > 1e-9)
                thr = thr_c
        else:
            return None
        d = cfg["THRESH_DELTA"][name]
        wet, outer, segs = widths_from_profile(dist, vline, near, thr, cfg["MIN_SEG_M"])
        wet_hi, _, _ = widths_from_profile(
            dist, vline, near, thr - d, cfg["MIN_SEG_M"]
        )  # lower threshold -> more water
        wet_lo, _, _ = widths_from_profile(dist, vline, near, thr + d, cfg["MIN_SEG_M"])
        return dict(
            thr=thr,
            sep=sep,
            wet=wet,
            outer=outer,
            segs=segs,
            lo=max(wet_lo - px, 0),
            hi=wet_hi + px,
        )

    M = {k: measure(k) for k in INDEX}
    for k, m in M.items():
        if m:
            row[f"wetted_width_{k}_m"] = m["wet"]
            row[f"threshold_{k}"] = m["thr"]
            row[f"class_sep_{k}"] = m["sep"]
    name = cfg["WATER_INDEX"]
    m = M[name]
    if m is None:
        row["status"] = "too_few_valid_pixels"
        return row, None
    thr, sep, segs = m["thr"], m["sep"], m["segs"]
    if sep < cfg["MIN_CLASS_SEP"][name] and row["status"] == "ok":
        row["status"] = "no_water_land_split"
    row["index_used"] = name
    row.update(
        wetted_width_m=m["wet"],
        outer_extent_m=m["outer"],
        n_segments=len(segs),
        width_lo_m=m["lo"],
        width_hi_m=m["hi"],
        ndwi_threshold=thr,
        otsu_class_sep=sep,
        segments_m=";".join(f"{a:.1f}-{b:.1f}" for a, b in segs),
    )
    if not segs and row["status"] == "ok":
        row["status"] = "no_water_on_transect"
    row["transect_length_m"] = L
    seg0 = [(max(a, cfg["EXTEND_M"]), min(b, cfg["EXTEND_M"] + L0)) for a, b in segs]
    row["width_on_original_transect_m"] = float(sum(max(b - a, 0) for a, b in seg0))
    row["original_transect_len_m"] = L0
    if cfg["CLIP_TO_TRANSECT"]:
        row["wetted_width_m"] = row["width_on_original_transect_m"]
        row["width_lo_m"] = min(row["width_lo_m"], L0)
        row["width_hi_m"] = min(row["width_hi_m"], L0)
        row["wetted_width_m"] = min(row["wetted_width_m"], L0)
    if row["status"].startswith("cloud"):  # a width measured through cloud/shadow is not a width
        for k in (
            "wetted_width_m",
            "width_lo_m",
            "width_hi_m",
            "outer_extent_m",
            "width_on_original_transect_m",
        ):
            row[k] = np.nan
    row["touch_start"] = bool(segs and segs[0][0] <= 0.5)
    row["touch_end"] = bool(segs and segs[-1][1] >= L - 0.5)
    if row["status"] == "ok":
        if row["touch_start"] and row["touch_end"]:
            row["status"] = (
                "full_transect"  # water fills the whole transect: valid, but width = a LOWER bound (censored)
            )
        elif row["touch_start"] or row["touch_end"]:
            row["status"] = (
                "water_touches_line_end"  # water runs off one end only: check the preview (bank misclassified?)
            )
    return row, (dist, INDEX[name][1], thr, segs, INDEX[name][0], tr, xs, ys, name)


def preview(path, row, pack):
    dist, v, thr, segs, ndwi_u, tr, xs, ys, name = pack
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw=dict(width_ratios=[1.1, 1.3]))
    h, w = ndwi_u.shape
    ext = (tr.c, tr.c + w * tr.a, tr.f + h * tr.e, tr.f)
    ax[0].imshow(
        ndwi_u,
        cmap="BrBG",
        extent=ext,
        vmin=(-0.6 if name == "ndwi" else -0.5),
        vmax=(0.6 if name == "ndwi" else 0.0),
    )
    ax[0].plot(xs, ys, "r-", lw=1.5)
    ax[0].set_title(f"{name.upper()} (usable pixels)  thr={thr:.2f}", fontsize=9)
    ax[0].tick_params(labelsize=6)
    ax[1].plot(dist, v, "k-", lw=1)
    ax[1].axhline(thr, color="tab:red", ls="--")
    for a, b in segs:
        ax[1].axvspan(a, b, color="tab:blue", alpha=0.25)
    ax[1].set_xlabel("distance along measuring line (m)")
    ax[1].set_ylabel(name.upper() + (" (-NIR)" if name == "nir" else ""))
    ax[1].set_title(
        f"{row['file'][:28]}  width={row.get('wetted_width_m', np.nan):.1f} m  [{row['status']}]",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(cfg=CONFIG):
    os.makedirs(cfg["OUT_DIR"], exist_ok=True)
    prev = os.path.join(cfg["OUT_DIR"], "previews")
    if cfg["SAVE_PREVIEWS"]:
        os.makedirs(prev, exist_ok=True)
    line, lcrs = load_transect(cfg)
    srs = sorted(glob.glob(os.path.join(cfg["IMG_DIR"], "**", cfg["SR_PATTERN"]), recursive=True))
    udms = {}
    for d_ in {cfg["IMG_DIR"], cfg.get("UDM2_DIR") or cfg["IMG_DIR"]}:
        for p_ in glob.glob(os.path.join(d_, "**", cfg["UDM2_PATTERN"]), recursive=True):
            udms.setdefault(scene_key(p_), p_)
    print(
        f"Transect: {line.length:.1f} m long (measuring line adds {cfg['EXTEND_M']:.0f} m at each end)"
    )
    n_match = sum(scene_key(p_) in udms for p_ in srs)
    print(f"{len(srs)} SR images, {len(udms)} UDM2 masks, {n_match} SR images have a matching UDM2")
    if n_match < len(srs):
        print(
            f"WARNING: {len(srs) - n_match} SR images have NO UDM2 (no cloud/shadow mask for them; fallback heuristic only)."
        )
    if len(udms) == 0:
        print(
            "WARNING: no UDM2 masks found -> NO cloud/shadow masking. Check UDM2_PATTERN / folder."
        )
    out = []
    for i, sr in enumerate(srs, 1):
        try:
            row, pack = process(sr, udms.get(scene_key(sr)), line, lcrs, cfg)
            if cfg["SAVE_PREVIEWS"] and pack is not None:
                base = os.path.join(prev, os.path.splitext(os.path.basename(sr))[0][:60])
                try:
                    preview(base + ".png", row, pack)
                except OSError:  # file open in a viewer / locked: write a second copy
                    try:
                        preview(base + f"_{pd.Timestamp.now():%H%M%S}.png", row, pack)
                    except OSError:
                        pass
        except Exception as e:
            row = dict(file=os.path.basename(sr), time=stamp(sr), status=f"error: {e}")
        out.append(row)
        print(
            f"[{i}/{len(srs)}] {row['file'][:40]:40s} {row['status']:28s} width={row.get('wetted_width_m', float('nan')):7.1f}"
        )
    df = pd.DataFrame(out).sort_values("time")
    df["date"] = df["time"].dt.strftime("%Y-%m-%d")
    cols = [
        "date",
        "time",
        "wetted_width_m",
        "width_lo_m",
        "width_hi_m",
        "outer_extent_m",
        "n_segments",
        "cloud_frac",
        "valid_frac_line",
        "udm2_found",
        "width_on_original_transect_m",
        "index_used",
        "wetted_width_ndwi_m",
        "wetted_width_nir_m",
        "wetted_width_nirfix_m",
        "threshold_nir",
        "cloud_like_frac",
        "light_haze_frac",
        "nir_thr_was_clipped",
        "touch_start",
        "touch_end",
        "ndwi_threshold",
        "otsu_class_sep",
        "status",
        "file",
        "segments_m",
        "pixel_m",
        "transect_length_m",
    ]
    dfo = df[[c for c in cols if c in df.columns]]
    target = os.path.join(cfg["OUT_DIR"], "planet_width_by_date.csv")
    try:
        dfo.to_csv(target, index=False, float_format="%.3f")
    except PermissionError:  # the old CSV is open in Excel
        target = os.path.join(
            cfg["OUT_DIR"], f"planet_width_by_date_{pd.Timestamp.now():%Y%m%d_%H%M%S}.csv"
        )
        dfo.to_csv(target, index=False, float_format="%.3f")
        print("(planet_width_by_date.csv is open in another program, so a new file was written)")
    print("\n" + df["status"].value_counts().to_string())
    if "threshold_nir" in df and df["threshold_nir"].notna().any():
        t = -df["threshold_nir"].dropna()
        print(
            f"\nPer-image NIR water threshold (Otsu): median {t.median():.3f}, 10-90% {t.quantile(.1):.3f}-{t.quantile(.9):.3f}. "
            f"If this spread is wide, use WATER_INDEX='nirfix' with FIXED_NIR_THRESHOLD near the median."
        )
    print(f"\nWrote {target}")


if __name__ == "__main__":
    run()
