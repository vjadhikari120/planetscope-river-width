# PlanetScope river width

Sub-pixel river width at the Devghat transect from PlanetScope imagery, a comparison with SWOT RiverSP node widths, and two Streamlit tools that turn width into water surface elevation using the fixed cross-section.

Part of the M.S. thesis on a SWOT-based virtual river gauging station on the Narayani (Gandaki) River at Devghat, Nepal.

## Scripts

| Script | What it does | Main outputs |
|---|---|---|
| `planetscope_width_at_transect.py` | NDWI from each surface-reflectance GeoTIFF with its UDM2 mask, local Otsu threshold, sampling every 0.5 m along the transect and linear interpolation of threshold crossings to get sub-pixel width and a lower/upper range. | `planet_width_by_date.csv`, preview PNG per image |
| `swot_node_width_vs_planetscope.py` | Picks the RiverSP node nearest the transect plus one upstream and one downstream, builds SWOT width per pass and compares it with PlanetScope width on matched dates. | width tables, matched pairs, comparison statistics and figure |
| `width_filter_app.py` | Streamlit app to review and exclude dates from the width table. | clean `date_width.csv` (download) |
| `width_to_wse_app.py` | Streamlit app: width to WSE by inverting the fixed profile, with area, perimeter, hydraulic radius and optional Manning Q, plus a SWOT match. | `wse_A_P_R.csv`, matched tables (download) |

## Data

PlanetScope 8-band surface-reflectance scenes and UDM2 masks (set `PLANET_DIR`), the ADCP transect shapefile, and `master_profile.csv` for the apps. RiverSP node files are read from `THESIS_DATA_DIR/psscenes_and_swot/swot_riverSP_node`.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Python 3.10 or newer. Set `THESIS_DATA_DIR` to the folder that holds the input data
(default `./data`) and `THESIS_OUTPUT_DIR` where results are written (default `./outputs`).

## Usage

```bash
python planetscope_width_at_transect.py
python swot_node_width_vs_planetscope.py
streamlit run width_filter_app.py --server.port 8501
streamlit run width_to_wse_app.py --server.port 8502
```

## Author

Bijaya Adhikari, M.S. Geography and Anthropology, Louisiana State University.
