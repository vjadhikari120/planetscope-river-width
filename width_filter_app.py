"""
APP 1 - filter the PlanetScope width CSV  ->  clean  date, width  CSV
Run:  streamlit run width_filter_app.py --server.port 8501
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Width filter", layout="wide")
st.title("PlanetScope width: filter to date + width")

DATA_DIR = os.environ.get("THESIS_DATA_DIR", "data")

DEFAULT = os.path.join(DATA_DIR, "psscenes_and_swot", "planet_width", "planet_width_by_date.csv")
up = st.sidebar.file_uploader("planet_width_by_date.csv", type="csv")
path = st.sidebar.text_input("...or path", DEFAULT)
try:
    df = pd.read_csv(up) if up else pd.read_csv(path)
except Exception as e:
    st.error(f"Cannot read file: {e}")
    st.stop()
df["date"] = pd.to_datetime(df["date"])

st.sidebar.header("Filters")
all_status = sorted(df["status"].dropna().unique())
keep = st.sidebar.multiselect(
    "Keep status",
    all_status,
    default=[s for s in ["ok", "water_touches_line_end"] if s in all_status],
)
drop_clip = st.sidebar.checkbox("Drop images where NIR threshold hit the cap (clipped)", False)
max_unc = st.sidebar.slider("Max (width_hi - width_lo) in m", 10, 200, 200)
wmin, wmax = st.sidebar.slider("Width range kept (m)", 0, 235, (0, 235))
excl = st.sidebar.text_input(
    "Dates to exclude (YYYY-MM-DD, comma separated)", "2024-07-09, 2024-07-31"
)
agg = st.sidebar.radio("Several images on the same day", ["median", "mean", "keep all"], 0)

f = df[df["status"].isin(keep) & df["wetted_width_m"].notna()].copy()
if drop_clip and "nir_thr_was_clipped" in f:
    f = f[f["nir_thr_was_clipped"] != True]
f = f[((f["width_hi_m"] - f["width_lo_m"]) <= max_unc) & f["wetted_width_m"].between(wmin, wmax)]
bad = [pd.Timestamp(x.strip()) for x in excl.split(",") if x.strip()]
f = f[~f["date"].isin(bad)]

if agg == "keep all":
    out = f[["date", "wetted_width_m", "width_lo_m", "width_hi_m"]].copy()
else:
    out = (
        f.groupby("date")
        .agg(
            wetted_width_m=("wetted_width_m", agg),
            width_lo_m=("width_lo_m", "min"),
            width_hi_m=("width_hi_m", "max"),
            n_images=("wetted_width_m", "size"),
        )
        .reset_index()
    )
out["date"] = out["date"].dt.strftime("%Y-%m-%d")
out = out.rename(columns={"wetted_width_m": "width_m"}).round(2)

c1, c2, c3 = st.columns(3)
c1.metric("Rows in file", len(df))
c2.metric("Kept images", len(f))
c3.metric("Output dates", len(out))
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.errorbar(
    pd.to_datetime(out["date"]),
    out["width_m"],
    yerr=[out["width_m"] - out["width_lo_m"], out["width_hi_m"] - out["width_m"]],
    fmt="o",
    ms=4,
    lw=0.8,
    color="tab:blue",
)
ax.set_ylabel("Width (m)")
ax.grid(alpha=0.3)
st.pyplot(fig)
st.dataframe(out, use_container_width=True, height=300)
st.download_button(
    "Download date_width.csv", out.to_csv(index=False).encode(), "date_width.csv", "text/csv"
)
st.caption(
    "Open this CSV in App 2. Check the previews of any suspicious dates before trusting them."
)
