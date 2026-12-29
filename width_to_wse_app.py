"""
APP 2 - master profile + date_width.csv  ->  WSE, wetted area A, wetted perimeter P, hydraulic radius R (and optional Manning Q)
Run:  streamlit run width_to_wse_app.py --server.port 8502
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Width to WSE", layout="wide")
st.title("Width -> WSE, A, P, R from the fixed cross-section")

DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

PROFILE = os.path.join(DATA_DIR, "Final_discharge_calculation", "master_profile.csv")


def geom(x, z, wse):
    """wet area, wetted perimeter, top width at a water level (handles multi-channel / bars)."""
    area = per = top = 0.0
    for i in range(len(x) - 1):
        x1, z1, x2, z2 = x[i], z[i], x[i + 1], z[i + 1]
        d1, d2 = wse - z1, wse - z2
        if d1 <= 0 and d2 <= 0:
            continue
        if d1 > 0 and d2 > 0:
            dx = x2 - x1
            area += (d1 + d2) / 2 * dx
            per += np.hypot(dx, z2 - z1)
            top += dx
        else:
            xc = x1 + d1 / (d1 - d2) * (x2 - x1)
            if d1 > 0:
                dx = xc - x1
                area += d1 / 2 * dx
                per += np.hypot(dx, wse - z1)
            else:
                dx = x2 - xc
                area += d2 / 2 * dx
                per += np.hypot(dx, z2 - wse)
            top += dx
    return area, per, top


def parse_dates(col):
    """robust dates: 20230801 (int/str), 2023-08-01, 8/10/2023 (Excel m/d/Y), 10.08.2023 ..."""
    s = col.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    out = pd.to_datetime(s, format="%Y%m%d", errors="coerce")  # 8-digit numbers
    rest = out.isna()
    if rest.any():
        a = pd.to_datetime(s[rest], format="%Y-%m-%d", errors="coerce")
        b = pd.to_datetime(s[rest], format="%m/%d/%Y", errors="coerce")  # Excel US style
        c = pd.to_datetime(s[rest], errors="coerce", dayfirst=False)
        out[rest] = a.fillna(b).fillna(c)
    return out.dt.normalize()


@st.cache_data
def rating(x, z, step=0.005):
    """table WSE -> top width (monotonic non-decreasing)."""
    w = np.arange(z.min() + 0.01, z.max() + 3, step)
    T = np.array([geom(x, z, v)[2] for v in w])
    return w, T


def width_to_wse(T_target, w, T):
    if not np.isfinite(T_target):
        return np.nan, "no width"
    if T_target < T[0]:
        return w[0], "below lowest point"
    if T_target > T[-1] - 1e-6:
        return np.nan, "width larger than profile"
    idx = np.where(np.abs(T - T_target) <= 0.25)[
        0
    ]  # plateau (width flat over a range of WSE): take the middle
    if idx.size:
        return float(w[idx].mean()), "ok"
    return float(np.interp(T_target, T, w)), "ok"


# ---------------- inputs
st.sidebar.header("Inputs")
pf = st.sidebar.file_uploader("master_profile.csv (chainage, elevation)", type="csv")
wf = st.sidebar.file_uploader("date_width.csv (from App 1)", type="csv")
try:
    prof = pd.read_csv(pf) if pf else pd.read_csv(PROFILE)
except Exception as e:
    st.error(f"Profile not found: {e}")
    st.stop()
prof = prof.dropna(subset=["chainage", "elevation"]).sort_values("chainage")
x, z = prof["chainage"].values, prof["elevation"].values
L = x.max() - x.min()

offset = st.sidebar.number_input(
    "Datum offset added to output WSE (m)",
    value=0.0,
    step=0.01,
    help="0 = profile datum (~120-135 m). Add the offset to move to the SWOT datum (~180 m).",
)
use_cap = st.sidebar.checkbox("Use width_lo / width_hi for WSE range", True)
st.sidebar.header("Optional Manning Q")
do_q = st.sidebar.checkbox("Compute Q", False)
n_man = st.sidebar.number_input("n", value=0.036, step=0.001, format="%.4f")
slope = st.sidebar.number_input("Slope S (m/m)", value=0.00063, step=0.00001, format="%.6f")

st.write(
    f"Profile: **{len(prof)} points**, chainage {x.min():.1f} to {x.max():.1f} m (span **{L:.1f} m**), "
    f"elevation {z.min():.2f} to {z.max():.2f} m."
)
if L < 225:
    st.warning(
        "Profile span is shorter than the 232 m transect; widths near the maximum may not fit."
    )

w, T = rating(x, z)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].plot(x, z, "k-")
ax[0].set_xlabel("chainage (m)")
ax[0].set_ylabel("elevation (m)")
ax[0].set_title("Cross-section")
ax[1].plot(T, w)
ax[1].set_xlabel("top width (m)")
ax[1].set_ylabel("WSE (m, profile datum)")
ax[1].set_title("Width -> WSE curve")
ax[1].grid(alpha=0.3)

if wf is None:
    st.pyplot(fig)
    st.info("Upload date_width.csv in the sidebar.")
    st.stop()

d = pd.read_csv(wf)
wcol = "width_m" if "width_m" in d else "wetted_width_m"
d["date"] = parse_dates(d["date"])
if d["date"].isna().any():
    st.warning(f"{int(d['date'].isna().sum())} width dates could not be read and were dropped.")
d = d.dropna(subset=["date"])
rows = []
for _, r in d.iterrows():
    wse, st_ = width_to_wse(r[wcol], w, T)
    rec = dict(date=r["date"].strftime("%Y-%m-%d"), width_m=r[wcol], wse_profile_m=wse, status=st_)
    if use_cap and "width_lo_m" in d:
        rec["wse_lo_m"] = width_to_wse(r["width_lo_m"], w, T)[0]
        rec["wse_hi_m"] = width_to_wse(r["width_hi_m"], w, T)[0]
    if np.isfinite(wse):
        A, P, Tw = geom(x, z, wse)
        rec.update(
            area_m2=A,
            perimeter_m=P,
            R_m=A / P if P > 0 else np.nan,
            top_width_check_m=Tw,
            depth_max_m=wse - z.min(),
        )
        if do_q and A > 0:
            rec["Q_m3s"] = A * (A / P) ** (2 / 3) * np.sqrt(slope) / n_man
    rows.append(rec)
o = pd.DataFrame(rows)
o["wse_output_m"] = o["wse_profile_m"] + offset
if use_cap and "wse_lo_m" in o:
    o["wse_lo_output_m"] = o["wse_lo_m"] + offset
    o["wse_hi_output_m"] = o["wse_hi_m"] + offset
o = o.round(3)

ts = pd.to_datetime(o["date"])
ax2 = ax[0].twinx() if False else None
st.pyplot(fig)
fig2, a2 = plt.subplots(figsize=(11, 3.4))
a2.plot(ts, o["wse_output_m"], "o-", ms=4, lw=0.8)
if use_cap and "wse_lo_output_m" in o:
    a2.fill_between(ts, o["wse_lo_output_m"], o["wse_hi_output_m"], alpha=0.25)
a2.set_ylabel("WSE (m)")
a2.grid(alpha=0.3)
st.pyplot(fig2)

bad = o[o["status"] != "ok"]
if len(bad):
    st.warning(f"{len(bad)} dates could not be converted (see 'status').")
st.dataframe(o, width="stretch")
st.download_button(
    "Download wse_A_P_R.csv", o.to_csv(index=False).encode(), "wse_A_P_R.csv", "text/csv"
)

# ======================================================= SWOT comparison
st.markdown("---")
st.header("Compare PlanetScope WSE with SWOT WSE")
sf = st.file_uploader(
    "SWOT WSE csv (needs a date column and a WSE column, e.g. date_wse_slope.csv)",
    type="csv",
    key="swot",
)
if sf is not None:
    sw = pd.read_csv(sf)
    cols = list(sw.columns)
    dguess = next((c for c in cols if "date" in c.lower()), cols[0])
    wguess = next((c for c in cols if "wse" in c.lower()), cols[1] if len(cols) > 1 else cols[0])
    c1, c2, c3, c4 = st.columns(4)
    dcol = c1.selectbox("SWOT date column", cols, cols.index(dguess))
    wcol_s = c2.selectbox("SWOT WSE column", cols, cols.index(wguess))
    sw_off = c3.number_input(
        "Subtract from SWOT WSE (m)",
        value=0.0,
        step=0.01,
        help="0 if the SWOT file is already on the profile datum (~120-135 m). For SWOT ~180 m use the datum offset.",
    )
    win = c4.slider(
        "Date window +- days",
        0,
        10,
        3,
        help="Exact date is used first; if none, the closest SWOT date inside this window.",
    )
    sw["_d"] = parse_dates(sw[dcol])
    sw["_w"] = sw[wcol_s] - sw_off
    st.caption(
        f"SWOT dates read as {sw['_d'].min():%Y-%m-%d} to {sw['_d'].max():%Y-%m-%d} ({sw['_d'].notna().sum()} rows); "
        f"PlanetScope dates {d['date'].min():%Y-%m-%d} to {d['date'].max():%Y-%m-%d}."
    )
    sw = sw.dropna(subset=["_d", "_w"]).groupby("_d", as_index=False)["_w"].mean()

    ps = o[["date", "wse_profile_m"]].dropna().copy()
    ps["date"] = pd.to_datetime(ps["date"])
    pairs = []
    for _, r in ps.iterrows():
        dd = (sw["_d"] - r["date"]).abs().dt.days
        j = dd.idxmin()
        if dd[j] <= win:
            pairs.append(
                dict(
                    planet_date=r["date"],
                    swot_date=sw.loc[j, "_d"],
                    day_diff=int(dd[j]),
                    match="exact" if dd[j] == 0 else f"+-{int(dd[j])} d",
                    wse_planet=r["wse_profile_m"],
                    wse_swot=sw.loc[j, "_w"],
                )
            )
    m = pd.DataFrame(pairs)
    if len(m) < 3:
        st.warning(
            f"Only {len(m)} matched pairs. Increase the window or check the datum/date columns."
        )
    else:
        # one SWOT date can match several Planet dates: keep all pairs but tell the user
        e = m["wse_planet"].values
        q = m["wse_swot"].values
        err = e - q
        bias = err.mean()
        slope_, icpt = np.polyfit(q, e, 1)
        r = np.corrcoef(q, e)[0, 1]
        stats = {
            "pairs (n)": len(m),
            "exact-date pairs": int((m.day_diff == 0).sum()),
            "R2 (Pearson)": r**2,
            "r": r,
            "RMSE (m)": np.sqrt(np.mean(err**2)),
            "MAE (m)": np.mean(np.abs(err)),
            "Bias Planet-SWOT (m)": bias,
            "RMSE after removing bias (m)": np.sqrt(np.mean((err - bias) ** 2)),
            "NSE (SWOT as truth)": 1 - np.sum(err**2) / np.sum((q - q.mean()) ** 2),
            "Regression slope": slope_,
            "Regression intercept (m)": icpt,
        }
        st.subheader("Statistics")
        st.dataframe(pd.DataFrame({"value": stats}).round(4).astype(str), width=420)
        if abs(bias) > 0.5:
            st.info(
                f"Mean bias is {bias:.2f} m: a constant offset (datum or profile elevation) dominates. "
                f"R2 and 'RMSE after removing bias' measure how well the variations agree."
            )

        mm = m.sort_values("planet_date")
        fig3, ax3 = plt.subplots(figsize=(11, 3.8))
        ax3.plot(
            mm["planet_date"], mm["wse_planet"], "o-", ms=4, lw=1, label="PlanetScope (from width)"
        )
        ax3.plot(mm["swot_date"], mm["wse_swot"], "s--", ms=4, lw=1, color="tab:red", label="SWOT")
        ax3.set_ylabel("WSE (m)")
        ax3.grid(alpha=0.3)
        ax3.legend()
        ax3.set_title("WSE time series, matched dates")
        fig4, ax4 = plt.subplots(figsize=(4.6, 4.4))
        ax4.scatter(q, e, c=m["day_diff"], cmap="viridis", s=28)
        lo, hi = min(q.min(), e.min()) - 0.2, max(q.max(), e.max()) + 0.2
        ax4.plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1")
        xx = np.array([lo, hi])
        ax4.plot(xx, slope_ * xx + icpt, "r-", lw=1, label="fit")
        ax4.set_xlabel("SWOT WSE (m)")
        ax4.set_ylabel("PlanetScope WSE (m)")
        ax4.legend()
        ax4.set_title(f"R2 = {r**2:.2f}  (colour = day gap)")
        a, b = st.columns([2, 1])
        a.pyplot(fig3)
        b.pyplot(fig4)
        st.dataframe(m.round({"wse_planet": 3, "wse_swot": 3}), width="stretch")
        st.download_button(
            "Download matched_planet_swot.csv",
            m.to_csv(index=False).encode(),
            "matched_planet_swot.csv",
            "text/csv",
        )
        st.caption(
            "With a +-2 to 5 day window the river may change stage between the two dates, which adds scatter. "
            "Compare the exact-date pairs separately by setting the window to 0."
        )


# ======================================================= SWOT reach WIDTH comparison
st.markdown("---")
st.header("Compare PlanetScope width with SWOT reach width")
st.caption(
    "PlanetScope width = wetted width on the fixed 232 m transect. SWOT reach width = mean width over the whole reach "
    "(several km), so a constant offset is expected; look at R2 and the bias-removed error for the agreement in variation."
)
wf2 = st.file_uploader(
    "SWOT reach csv (date + width columns, e.g. swot_reach_date_slope_wse_width.csv)",
    type="csv",
    key="swot_w",
)
if wf2 is not None:
    sw2 = pd.read_csv(wf2)
    cols2 = list(sw2.columns)
    dg = next((c for c in cols2 if "date" in c.lower()), cols2[0])
    wg = next(
        (c for c in cols2 if c.lower() == "width"),
        next((c for c in cols2 if "width" in c.lower()), cols2[-1]),
    )
    k1, k2, k3 = st.columns(3)
    dcol2 = k1.selectbox("SWOT date column", cols2, cols2.index(dg), key="d2")
    wcol2 = k2.selectbox("SWOT width column", cols2, cols2.index(wg), key="w2")
    win2 = k3.slider("Date window +- days", 0, 10, 3, key="win2")
    sw2["_d"] = parse_dates(sw2[dcol2])
    sw2["_w"] = pd.to_numeric(sw2[wcol2], errors="coerce")
    sw2 = sw2.dropna(subset=["_d", "_w"]).groupby("_d", as_index=False)["_w"].mean()
    st.caption(
        f"SWOT dates {sw2['_d'].min():%Y-%m-%d} to {sw2['_d'].max():%Y-%m-%d} ({len(sw2)} dates); "
        f"PlanetScope dates {d['date'].min():%Y-%m-%d} to {d['date'].max():%Y-%m-%d}."
    )
    pw = d[["date", wcol]].dropna().rename(columns={wcol: "w"})
    prs = []
    for _, r in pw.iterrows():
        dd = (sw2["_d"] - r["date"]).abs().dt.days
        j = dd.idxmin()
        if dd[j] <= win2:
            prs.append(
                dict(
                    planet_date=r["date"],
                    swot_date=sw2.loc[j, "_d"],
                    day_diff=int(dd[j]),
                    match="exact" if dd[j] == 0 else f"+-{int(dd[j])} d",
                    width_planet=r["w"],
                    width_swot=sw2.loc[j, "_w"],
                )
            )
    mw = pd.DataFrame(prs)
    if len(mw) < 3:
        st.warning(f"Only {len(mw)} matched pairs. Increase the window or check the date columns.")
    else:
        e = mw["width_planet"].values
        q = mw["width_swot"].values
        er = e - q
        b = er.mean()
        sl, ic = np.polyfit(q, e, 1)
        rr = np.corrcoef(q, e)[0, 1]
        stw = {
            "pairs (n)": len(mw),
            "exact-date pairs": int((mw.day_diff == 0).sum()),
            "R2 (Pearson)": rr**2,
            "r": rr,
            "RMSE (m)": np.sqrt(np.mean(er**2)),
            "MAE (m)": np.mean(np.abs(er)),
            "Bias Planet-SWOT (m)": b,
            "RMSE after removing bias (m)": np.sqrt(np.mean((er - b) ** 2)),
            "Mean ratio Planet/SWOT": np.mean(e / q),
            "Regression slope": sl,
            "Regression intercept (m)": ic,
        }
        st.subheader("Width statistics")
        st.dataframe(pd.DataFrame({"value": stw}).round(4).astype(str), width=420)
        ex = mw[mw.day_diff == 0]
        if len(ex) >= 3:
            rx = np.corrcoef(ex.width_swot, ex.width_planet)[0, 1]
            st.write(
                f"Exact-date pairs only: n = {len(ex)}, R2 = {rx**2:.2f}, "
                f"RMSE = {np.sqrt(np.mean((ex.width_planet - ex.width_swot)**2)):.1f} m, "
                f"bias = {np.mean(ex.width_planet - ex.width_swot):+.1f} m"
            )
        mws = mw.sort_values("planet_date")
        f5, a5 = plt.subplots(figsize=(11, 3.8))
        a5.plot(
            mws["planet_date"],
            mws["width_planet"],
            "o-",
            ms=4,
            lw=1,
            label="PlanetScope (transect)",
        )
        a5.plot(
            mws["swot_date"],
            mws["width_swot"],
            "s--",
            ms=4,
            lw=1,
            color="tab:red",
            label="SWOT reach",
        )
        a5.set_ylabel("Width (m)")
        a5.grid(alpha=0.3)
        a5.legend()
        a5.set_title("Width time series, matched dates")
        f6, a6 = plt.subplots(figsize=(4.6, 4.4))
        a6.scatter(q, e, c=mw["day_diff"], cmap="viridis", s=28)
        lo, hi = min(q.min(), e.min()) - 5, max(q.max(), e.max()) + 5
        a6.plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1")
        xx = np.array([lo, hi])
        a6.plot(xx, sl * xx + ic, "r-", lw=1, label="fit")
        a6.set_xlabel("SWOT reach width (m)")
        a6.set_ylabel("PlanetScope width (m)")
        a6.legend()
        a6.set_title(f"R2 = {rr**2:.2f}")
        c_a, c_b = st.columns([2, 1])
        c_a.pyplot(f5)
        c_b.pyplot(f6)
        st.dataframe(mw.round({"width_planet": 2, "width_swot": 2}), width="stretch")
        st.download_button(
            "Download matched_width_planet_swot.csv",
            mw.to_csv(index=False).encode(),
            "matched_width_planet_swot.csv",
            "text/csv",
        )

st.caption(
    "P = wetted perimeter (bed length under water), R = A / P. WSE is a step function of width where banks are vertical "
    "or the bed is flat, so a few cm of width error can mean a large WSE error there; check the width-WSE curve."
)
