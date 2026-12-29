"""
SWOT RiverSP NODE width at the transect (nearest node + 1 node upstream + 1 node downstream)
and comparison with the PlanetScope width at the same transect.
==========================================================================================
1. reads every RiverSP node file under NODE_DIR (.shp / .gpkg / .geojson / .nc), recursively
2. picks the 3 nodes: the node closest to the transect, the next node UPSTREAM and the next node DOWNSTREAM
   (order along the river comes from the centerline shapefile; if none is given, from the node_id numbers)
3. for each SWOT pass: width of the 3 nodes, quality flags, and ONE final width (mean of the usable nodes)
4. matches the pass dates with the PlanetScope widths (date_width.csv) and writes statistics + figures

Needs: numpy pandas geopandas shapely matplotlib scipy   (xarray + netCDF4 only if the files are .nc)
Run:   python swot_node_width_vs_planetscope.py
"""

import glob
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from shapely.geometry import Point
from shapely.ops import linemerge, unary_union

warnings.filterwarnings("ignore")

DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

CONFIG = dict(
    NODE_DIR=os.path.join(DATA_DIR, "psscenes_and_swot", "swot_riverSP_node", "extracted"),
    TRANSECT_SHP=os.path.join(
        DATA_DIR, "psscenes_and_swot", "ADCP_shp", "adcp_transect_line_pnts.shp"
    ),
    CENTERLINE_SHP=os.path.join(
        DATA_DIR, "psscenes_and_swot", "aoi", "Centreline_2km_utm.shp"
    ),  # optional: None -> use node_id order
    CENTERLINE_FLOWS_DOWNSTREAM=True,  # True if the centerline is digitised in the flow direction
    NODE_ID_INCREASES_UPSTREAM=True,  # only used when no centerline: SWORD node numbers normally increase upstream
    PLANET_CSV=os.path.join(
        DATA_DIR, "psscenes_and_swot", "planet_width", "date_width.csv"
    ),  # date, width_m, width_lo_m, width_hi_m
    OUT_DIR=os.path.join(DATA_DIR, "psscenes_and_swot", "swot_riverSP_node", "width_vs_planet"),
    UTM_CRS="EPSG:32645",
    NODE_IDS=dict(
        up="45243600690441", down="45243600690451"
    ),  # the nodes (SWORD reach 45243600691). None -> pick by distance
    REACH_ID_PREFIX="4524360069",  # first 10 digits of reach 45243600691; used only when NODE_IDS is None
    MAX_NODE_DIST_M=1500.0,  # candidate nodes must lie within this distance of the transect
    # node quality (SWOT RiverSP node product)
    NODE_Q_MAX=2,  # node_q: 0 good, 1 suspect, 2 degraded, 3 bad -> keep <= this
    DARK_FRAC_MAX=None,  # e.g. 0.5 drops nodes with >50% dark water; None = off
    PARTIAL_MAX=None,  # partial_f: 1 = node partly observed; None = keep, 0 = fully observed only
    DROP_ICE=True,  # drop nodes with ice_clim_f or ice_dyn_f > 0
    MIN_NODES=1,  # at least this many usable nodes to give a final width
    AGG="mean",  # final width from the usable nodes: "mean", "median" or "center" (nearest node only)
    TOL_DAYS=0,  # matching tolerance between SWOT and Planet dates (0 = same day only; try 1)
    SEASONS={
        12: "dry",
        1: "dry",
        2: "dry",
        3: "dry",
        4: "dry",
        5: "dry",
        6: "monsoon",
        7: "monsoon",
        8: "monsoon",
        9: "monsoon",
        10: "post-monsoon",
        11: "post-monsoon",
    },
)

NODE_COLS = [
    "node_id",
    "reach_id",
    "time",
    "time_str",
    "width",
    "width_u",
    "wse",
    "wse_u",
    "node_q",
    "node_q_b",
    "dark_frac",
    "ice_clim_f",
    "ice_dyn_f",
    "partial_f",
    "n_chan_max",
    "n_chan_mod",
    "xovr_cal_q",
    "p_lon",
    "p_lat",
    "p_width",
    "cycle_id",
    "pass_id",
]
FILL = 1e10  # RiverSP fill values are about -1e12


def read_nodes(path, bbox=None):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".shp", ".gpkg", ".geojson", ".json"):
        try:  # fast path: read only the nodes inside the bbox (lon/lat), not the whole region
            g = (
                gpd.read_file(path, bbox=bbox, engine="pyogrio")
                if bbox is not None
                else gpd.read_file(path)
            )
        except Exception:
            g = gpd.read_file(path, bbox=bbox) if bbox is not None else gpd.read_file(path)
        g.columns = [c.lower() if c != "geometry" else c for c in g.columns]
        if g.crs is not None and g.crs.to_epsg() != 4326:
            g = g.to_crs(4326)
        df = pd.DataFrame(g.drop(columns="geometry"))
        df["lon"], df["lat"] = g.geometry.x.values, g.geometry.y.values
    elif ext in (".nc", ".nc4"):
        import xarray as xr

        ds = xr.open_dataset(path, decode_times=False)
        if "node_id" not in ds:
            for grp in ("nodes", "node"):
                try:
                    ds = xr.open_dataset(path, group=grp, decode_times=False)
                    break
                except Exception:
                    pass
        df = ds.to_dataframe().reset_index(drop=True)
        df.columns = [c.lower() for c in df.columns]
        df["lon"] = df["p_lon"] if "p_lon" in df else df.get("longitude")
        df["lat"] = df["p_lat"] if "p_lat" in df else df.get("latitude")
        if bbox is not None:
            df = df[
                (df.lon >= bbox[0])
                & (df.lon <= bbox[2])
                & (df.lat >= bbox[1])
                & (df.lat <= bbox[3])
            ]
    else:
        return None
    df["file"] = os.path.basename(path)
    return df


def clean(df):
    for c in [
        "width",
        "width_u",
        "wse",
        "wse_u",
        "dark_frac",
        "node_q",
        "partial_f",
        "ice_clim_f",
        "ice_dyn_f",
        "n_chan_max",
        "n_chan_mod",
        "xovr_cal_q",
        "time",
    ]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df.loc[df[c].abs() > FILL, c] = np.nan
    df["node_id"] = df["node_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df.loc[df["width"] <= 0, "width"] = np.nan
    # time: ISO string if present, else seconds since 2000-01-01
    t = (
        pd.to_datetime(df["time_str"], errors="coerce", utc=True)
        if "time_str" in df
        else pd.Series(pd.NaT, index=df.index)
    )
    t2 = (
        pd.to_datetime(df["time"], unit="s", origin="2000-01-01", errors="coerce", utc=True)
        if "time" in df
        else pd.NaT
    )
    df["time_utc"] = t.fillna(t2) if hasattr(t, "fillna") else t2
    # nodes with no observation have fill/"no_data" times; fall back to the start time in the file name, e.g. ..._20240101T051234_...
    ft = pd.to_datetime(
        df["file"].str.extract(r"(\d{8}T\d{6})")[0],
        format="%Y%m%dT%H%M%S",
        errors="coerce",
        utc=True,
    )
    df["time_from_filename"] = df["time_utc"].isna()
    df["time_utc"] = df["time_utc"].fillna(ft)
    return df


def load_transect_point(cfg):
    g = gpd.read_file(cfg["TRANSECT_SHP"]).to_crs(cfg["UTM_CRS"])
    u = unary_union(list(g.geometry))
    return u.centroid


def load_centerline(cfg):
    if not cfg.get("CENTERLINE_SHP") or not os.path.exists(cfg["CENTERLINE_SHP"]):
        return None
    g = gpd.read_file(cfg["CENTERLINE_SHP"]).to_crs(cfg["UTM_CRS"])
    m = unary_union(list(g.geometry))
    if m.geom_type == "MultiLineString":
        m = linemerge(m)
    if m.geom_type == "MultiLineString":
        m = max(m.geoms, key=lambda x: x.length)
    return m


def choose_nodes(allnodes, tpt, cl, cfg):
    """static node table (one row per node_id) -> centre / upstream / downstream node ids"""
    st = allnodes.groupby("node_id").agg(lon=("lon", "median"), lat=("lat", "median")).reset_index()
    pts = gpd.GeoSeries(gpd.points_from_xy(st.lon, st.lat), crs=4326).to_crs(cfg["UTM_CRS"])
    st["x"], st["y"] = pts.x.values, pts.y.values
    st["dist_m"] = np.hypot(st.x - tpt.x, st.y - tpt.y)
    if cfg.get("NODE_IDS"):
        sel = {}
        print("Nodes requested:")
        for role, nid in cfg["NODE_IDS"].items():
            r = st[st.node_id == str(nid)]
            sel[role] = r.iloc[0] if len(r) else None
            print(
                f"  {role:6s}: {nid}  "
                + (
                    f"found, {r.iloc[0].dist_m:.0f} m from the transect"
                    if len(r)
                    else "NOT FOUND in the files"
                )
            )
        if any(v is None for v in sel.values()):
            near = st.sort_values("dist_m").head(8)[["node_id", "dist_m"]]
            print(
                "Nearest node ids that DO exist in the files (the SWORD version may differ between files):"
            )
            print(near.to_string(index=False))
        sel = {k: v for k, v in sel.items() if v is not None}
        if not sel:
            raise SystemExit(
                "None of NODE_IDS found. Check the ids above, or set NODE_IDS=None to pick by distance."
            )
        return sel, st
    if cfg["REACH_ID_PREFIX"]:
        sel = st[st.node_id.str.startswith(cfg["REACH_ID_PREFIX"])]
        if len(sel):
            st = sel
    st = st[st.dist_m <= cfg["MAX_NODE_DIST_M"]].copy()
    if st.empty:
        raise SystemExit(
            "No node within MAX_NODE_DIST_M of the transect. Check the folder, CRS and REACH_ID_PREFIX."
        )
    if cl is not None:
        s0 = cl.project(tpt)
        st["s_m"] = [cl.project(Point(x, y)) - s0 for x, y in zip(st.x, st.y)]
        if not cfg["CENTERLINE_FLOWS_DOWNSTREAM"]:
            st["s_m"] *= -1
        c = st.loc[st["s_m"].abs().idxmin()]
        up = st[st.s_m < c.s_m - 1e-6].sort_values("s_m", ascending=False)
        dn = st[st.s_m > c.s_m + 1e-6].sort_values("s_m")
        how = "centerline"
    else:
        st["num"] = (
            st.node_id.str[-4:-1].astype(int)
            if st.node_id.str.len().min() >= 14
            else st.node_id.astype(np.int64)
        )
        c = st.loc[st["dist_m"].idxmin()]
        st = st.sort_values("node_id")
        idx = st.index.get_loc(c.name)
        lo = st.iloc[idx - 1] if idx > 0 else None
        hi = st.iloc[idx + 1] if idx < len(st) - 1 else None
        up, dn = (hi, lo) if cfg["NODE_ID_INCREASES_UPSTREAM"] else (lo, hi)
        up = pd.DataFrame([up]) if up is not None else pd.DataFrame()
        dn = pd.DataFrame([dn]) if dn is not None else pd.DataFrame()
        st["s_m"] = np.nan
        how = "node_id order"
    sel = {
        "center": c,
        "up": up.iloc[0] if len(up) else None,
        "down": dn.iloc[0] if len(dn) else None,
    }
    print(f"Node selection ({how}):")
    for k, r in sel.items():
        print(
            f"  {k:6s}: "
            + (
                "none found"
                if r is None
                else f"{r.node_id}  {r.dist_m:7.0f} m from the transect"
                + (f"   s={r.s_m:+7.0f} m" if np.isfinite(r.get("s_m", np.nan)) else "")
            )
        )
    return sel, st


def usable_mask(d, cfg):
    ok = d["width"].notna()
    if "node_q" in d and cfg["NODE_Q_MAX"] is not None:
        ok &= d["node_q"].fillna(9) <= cfg["NODE_Q_MAX"]
    if cfg["DARK_FRAC_MAX"] is not None and "dark_frac" in d:
        ok &= d["dark_frac"].fillna(1) <= cfg["DARK_FRAC_MAX"]
    if cfg["PARTIAL_MAX"] is not None and "partial_f" in d:
        ok &= d["partial_f"].fillna(1) <= cfg["PARTIAL_MAX"]
    if cfg["DROP_ICE"]:
        for c in ("ice_clim_f", "ice_dyn_f"):
            if c in d:
                ok &= ~(d[c] > 0)
    return ok


def build_swot_table(allnodes, sel, cfg):
    ids = {k: r.node_id for k, r in sel.items()}
    d = allnodes[allnodes.node_id.isin([v for v in ids.values() if v])].copy()
    d["role"] = d.node_id.map({v: k for k, v in ids.items() if v})
    d["usable"] = usable_mask(d, cfg)
    nbad = int(d["time_utc"].isna().sum())
    if nbad:
        print(f"  {nbad} node records have no time at all (not observed) and are dropped")
    d = d[d["time_utc"].notna()].copy()
    d["pass_key"] = d["file"] + "|" + d["time_utc"].dt.floor("10min").astype(str)
    rows = []
    for key, g in d.groupby("pass_key"):
        r = dict(
            file=g.file.iloc[0],
            time_utc=g.time_utc.min(),
            date=g.time_utc.min().strftime("%Y-%m-%d"),
        )
        for role in ("up", "center", "down"):
            x = g[g.role == role]
            if len(x):
                x = x.iloc[0]
                r.update(
                    {
                        f"width_{role}": x.width,
                        f"width_u_{role}": x.get("width_u", np.nan),
                        f"node_q_{role}": x.get("node_q", np.nan),
                        f"dark_frac_{role}": x.get("dark_frac", np.nan),
                        f"partial_f_{role}": x.get("partial_f", np.nan),
                        f"usable_{role}": bool(x.usable),
                        f"node_id_{role}": x.node_id,
                    }
                )
        w = g[g.usable & g.width.notna()]
        r["n_usable_nodes"] = int(len(w))
        raw = g.width.dropna()
        r["width_mean3_raw"] = float(raw.mean()) if len(raw) else np.nan
        if len(w) >= cfg["MIN_NODES"]:
            if cfg["AGG"] == "center":
                c = w[w.role == "center"]
                r["swot_node_width_m"] = float(c.width.iloc[0]) if len(c) else np.nan
            elif cfg["AGG"] == "median":
                r["swot_node_width_m"] = float(w.width.median())
            else:
                r["swot_node_width_m"] = float(w.width.mean())
            r["swot_width_spread_m"] = (
                float(w.width.max() - w.width.min()) if len(w) > 1 else np.nan
            )
        rows.append(r)
    t = pd.DataFrame(rows).sort_values("time_utc").reset_index(drop=True)
    t["season"] = pd.to_datetime(t["date"]).dt.month.map(cfg["SEASONS"])
    return t, d


def metrics(x, y):
    """x = Planet, y = SWOT"""
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = len(x)
    if n < 3:
        return dict(N=n)
    sl, ic, r, p, _ = stats.linregress(x, y)
    return dict(
        N=n,
        pearson_r=r,
        spearman_rho=stats.spearmanr(x, y)[0],
        R2=r**2,
        RMSE_m=float(np.sqrt(np.mean((y - x) ** 2))),
        MAE_m=float(np.mean(np.abs(y - x))),
        bias_m=float(np.mean(y - x)),
        bias_pct=float(100 * np.mean(y - x) / np.mean(x)),
        slope=sl,
        intercept_m=ic,
        std_diff_m=float(np.std(y - x, ddof=1)),
        mean_planet_m=float(x.mean()),
        mean_swot_m=float(y.mean()),
    )


def match(swot, planet, tol):
    s = swot.dropna(subset=["swot_node_width_m"]).copy()
    s["d"] = pd.to_datetime(s["date"])
    s = s.groupby("date", as_index=False).agg(
        d=("d", "first"),
        swot_node_width_m=("swot_node_width_m", "mean"),
        n_passes=("swot_node_width_m", "size"),
    )
    p = planet.copy()
    p["d"] = pd.to_datetime(p["date"])
    out = []
    for _, r in s.iterrows():
        dd = (p["d"] - r["d"]).abs()
        j = dd.idxmin()
        if dd[j] <= pd.Timedelta(days=tol):
            q = p.loc[j]
            out.append(
                dict(
                    swot_date=r["date"],
                    planet_date=q["date"],
                    lag_days=int((q["d"] - r["d"]).days),
                    swot_node_width_m=r["swot_node_width_m"],
                    n_swot_passes=r["n_passes"],
                    planet_width_m=q["width_m"],
                    planet_lo_m=q.get("width_lo_m", np.nan),
                    planet_hi_m=q.get("width_hi_m", np.nan),
                )
            )
    return pd.DataFrame(out)


def figures(swot, planet, M, cfg, out):
    col = {"dry": "#d95f02", "monsoon": "#1b9e77", "post-monsoon": "#7570b3"}
    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(2, 1, 1)
    pl = planet.copy()
    pl["d"] = pd.to_datetime(pl["date"])
    if {"width_lo_m", "width_hi_m"} <= set(pl.columns):
        ax.errorbar(
            pl.d,
            pl.width_m,
            yerr=[
                (pl.width_m - pl.width_lo_m).clip(lower=0),
                (pl.width_hi_m - pl.width_m).clip(lower=0),
            ],
            fmt="o",
            ms=4,
            color="tab:blue",
            alpha=0.7,
            lw=0.8,
            label="PlanetScope (range = threshold uncertainty)",
        )
    else:
        ax.plot(pl.d, pl.width_m, "o", ms=4, color="tab:blue", label="PlanetScope")
    sw = swot.dropna(subset=["swot_node_width_m"])
    ax.plot(
        pd.to_datetime(sw.date),
        sw.swot_node_width_m,
        "s",
        ms=5,
        color="tab:red",
        label="SWOT node width (3-node)",
    )
    ax.set_ylabel("Width (m)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("River width at the transect: PlanetScope vs SWOT node")
    if len(M):
        a2 = fig.add_subplot(2, 3, 4)
        lim = [
            min(M.planet_width_m.min(), M.swot_node_width_m.min()) - 10,
            max(M.planet_width_m.max(), M.swot_node_width_m.max()) + 10,
        ]
        a2.plot(lim, lim, "k--", lw=1, label="1:1")
        M["season"] = pd.to_datetime(M.swot_date).dt.month.map(cfg["SEASONS"])
        for s, g in M.groupby("season"):
            a2.errorbar(
                g.planet_width_m,
                g.swot_node_width_m,
                xerr=[
                    (g.planet_width_m - g.planet_lo_m).clip(lower=0).fillna(0),
                    (g.planet_hi_m - g.planet_width_m).clip(lower=0).fillna(0),
                ],
                fmt="o",
                color=col.get(s, "gray"),
                label=s,
                alpha=0.85,
                lw=0.6,
            )
        st = metrics(M.planet_width_m.values, M.swot_node_width_m.values)
        if "slope" in st:
            xx = np.array(lim)
            a2.plot(
                xx, st["slope"] * xx + st["intercept_m"], color="tab:red", lw=1, label="OLS fit"
            )
            a2.set_title(
                f"N={st['N']}  r={st['pearson_r']:.2f}  RMSE={st['RMSE_m']:.1f} m  bias={st['bias_m']:+.1f} m",
                fontsize=9,
            )
        a2.set_xlim(lim)
        a2.set_ylim(lim)
        a2.set_xlabel("PlanetScope width (m)")
        a2.set_ylabel("SWOT node width (m)")
        a2.legend(fontsize=7)
        a2.grid(alpha=0.3)
        a3 = fig.add_subplot(2, 3, 5)
        mean = (M.planet_width_m + M.swot_node_width_m) / 2
        diff = M.swot_node_width_m - M.planet_width_m
        a3.scatter(mean, diff, c=[col.get(s, "gray") for s in M.season], s=22)
        a3.axhline(diff.mean(), color="k")
        a3.axhline(diff.mean() + 1.96 * diff.std(), color="k", ls="--")
        a3.axhline(diff.mean() - 1.96 * diff.std(), color="k", ls="--")
        a3.set_xlabel("mean of the two widths (m)")
        a3.set_ylabel("SWOT - Planet (m)")
        a3.set_title("Bland-Altman (bias, ±1.96 SD)", fontsize=9)
        a3.grid(alpha=0.3)
        a4 = fig.add_subplot(2, 3, 6)
        seas = [s for s in ["monsoon", "post-monsoon", "dry"] if s in set(M.season)]
        a4.boxplot([diff[M.season == s] for s in seas])
        a4.set_xticks(range(1, len(seas) + 1))
        a4.set_xticklabels([f"{s}\n(n={int((M.season == s).sum())})" for s in seas])
        a4.axhline(0, color="k", lw=0.8)
        a4.set_ylabel("SWOT - Planet (m)")
        a4.set_title("Difference by season", fontsize=9)
        a4.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "swot_node_vs_planet_width.png"), dpi=150)
    plt.close(fig)


def run(cfg=CONFIG):
    out = cfg["OUT_DIR"]
    os.makedirs(out, exist_ok=True)
    files = [
        f
        for e in ("shp", "gpkg", "geojson", "nc")
        for f in glob.glob(os.path.join(cfg["NODE_DIR"], "**", f"*.{e}"), recursive=True)
    ]
    print(f"{len(files)} node files found")
    tpt = load_transect_point(cfg)
    c4 = gpd.GeoSeries([tpt], crs=cfg["UTM_CRS"]).to_crs(4326).iloc[0]
    pad = (cfg["MAX_NODE_DIST_M"] + 500) / 100000.0  # degrees, generous
    bbox = (c4.x - pad * 1.2, c4.y - pad, c4.x + pad * 1.2, c4.y + pad)
    dfs = []
    for i, f in enumerate(files, 1):
        if i % 20 == 0 or i == len(files):
            print(f"  read {i}/{len(files)} files", flush=True)
        try:
            d = read_nodes(f, bbox)
            if d is not None and "node_id" in d and len(d):
                dfs.append(d)
        except Exception as e:
            print("  skipped", os.path.basename(f), "->", e)
    if not dfs:
        raise SystemExit(
            "No readable node files. Check NODE_DIR (needs .shp/.gpkg/.nc with a node_id column)."
        )
    allnodes = clean(pd.concat(dfs, ignore_index=True))
    print(f"{len(allnodes)} node records, {allnodes.node_id.nunique()} distinct nodes")
    cl = load_centerline(cfg)
    sel, static = choose_nodes(allnodes, tpt, cl, cfg)
    static.to_csv(os.path.join(out, "candidate_nodes.csv"), index=False)
    swot, long = build_swot_table(allnodes, sel, cfg)
    keep = [
        c
        for c in [
            "file",
            "time_utc",
            "node_id",
            "role",
            "width",
            "width_u",
            "wse",
            "node_q",
            "node_q_b",
            "dark_frac",
            "partial_f",
            "ice_clim_f",
            "ice_dyn_f",
            "n_chan_max",
            "xovr_cal_q",
            "cycle_id",
            "pass_id",
            "usable",
        ]
        if c in long.columns
    ]
    long.sort_values(["time_utc", "node_id"])[keep].to_csv(
        os.path.join(out, "swot_node_width_each_node_each_pass.csv"),
        index=False,
        float_format="%.3f",
    )
    swot.to_csv(os.path.join(out, "swot_node_width_by_pass.csv"), index=False, float_format="%.3f")
    ok = swot.swot_node_width_m.notna()
    print(f"{len(swot)} SWOT passes over the 3 nodes, {int(ok.sum())} with a usable width")
    if cfg["PLANET_CSV"] and os.path.exists(cfg["PLANET_CSV"]):
        planet = pd.read_csv(cfg["PLANET_CSV"])
        M = match(swot, planet, cfg["TOL_DAYS"])
        M.to_csv(os.path.join(out, "matched_pairs.csv"), index=False, float_format="%.3f")
        rows = (
            [dict(group="all", **metrics(M.planet_width_m.values, M.swot_node_width_m.values))]
            if len(M)
            else []
        )
        if len(M):
            M["season"] = pd.to_datetime(M.swot_date).dt.month.map(cfg["SEASONS"])
            for s, g in M.groupby("season"):
                rows.append(
                    dict(group=s, **metrics(g.planet_width_m.values, g.swot_node_width_m.values))
                )
        pd.DataFrame(rows).to_csv(
            os.path.join(out, "width_comparison_stats.csv"), index=False, float_format="%.3f"
        )
        print(f"\n{len(M)} matched dates (tolerance {cfg['TOL_DAYS']} d)")
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        figures(swot, planet, M, cfg, out)
    else:
        print("PLANET_CSV not found: only the SWOT table was written.")
    print("\nOutputs in", out)


if __name__ == "__main__":
    run()
