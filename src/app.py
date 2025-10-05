#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit app: displays predicted risk map + interactive folium map with popups.
Works with results/risk_map.tif and data/firms/*.csv (if available).
"""
import os
import glob
import math
import streamlit as st

st.set_page_config(layout="wide")
st.title("Space Fire Monitor — Predicted Risk (Demo)")

# Controls
st.sidebar.header("Controls")
threshold = st.sidebar.slider("Threshold (0..1) for displaying risk points", 0.0, 1.0, 0.5, 0.01)
top_n = st.sidebar.number_input("Max number of points on map", min_value=10, max_value=2000, value=300, step=10)
show_heatmap = st.sidebar.checkbox("Show raster heatmap (matplotlib)", value=True)
show_firms = st.sidebar.checkbox("Show FIRMS points", value=True)
show_clustered = st.sidebar.checkbox("Use marker clustering (folium)", value=True)

# Helper functions
def find_risk_tif():
    """Find risk map TIFF file in results directory"""
    candidates = sorted(glob.glob("results/risk_map.tif"))
    return candidates[0] if candidates else None

def load_risk(risk_tif):
    """Load risk map data using rasterio"""
    try:
        import rasterio
    except Exception as e:
        raise RuntimeError("rasterio required for reading risk_map.tif: " + str(e))
    
    with rasterio.open(risk_tif) as src:
        arr = src.read(1).astype('float32')
        meta = src.meta.copy()
        transform = src.transform
    return arr, meta, transform

def pixel_to_latlon(transform, row, col):
    """Convert pixel coordinates to latitude/longitude"""
    # transform: Affine(a, b, c, d, e, f)
    # lon = c + (col + 0.5)*a + (row + 0.5)*b  (b usually 0)
    # lat = f + (col + 0.5)*d + (row + 0.5)*e  (d usually 0, e negative)
    a = transform.a
    b = transform.b
    c = transform.c
    d = transform.d
    e = transform.e
    f = transform.f
    lon = c + (col + 0.5) * a + (row + 0.5) * b
    lat = f + (col + 0.5) * d + (row + 0.5) * e
    return float(lat), float(lon)

def load_firms_csv():
    """Load FIRMS CSV data if available"""
    files = sorted(glob.glob("data/firms/*.csv"))
    if not files:
        return None, None
    # Prefer synthetic data if present
    chosen = None
    for f in files:
        if 'synthetic' in os.path.basename(f).lower():
            chosen = f
            break
    if not chosen:
        chosen = files[0]
    import pandas as pd
    df = pd.read_csv(chosen)
    return chosen, df

# Main execution
risk_tif = find_risk_tif()
if not risk_tif:
    st.warning("File results/risk_map.tif not found — please create prediction results first.")
    st.info("Run: python src/predict_risk.py (and run train/feature first).")
    st.stop()

try:
    # Load risk map data
    arr, meta, transform = load_risk(risk_tif)
except Exception as e:
    st.error("Error reading risk_map.tif: " + str(e))
    st.stop()

# Normalize data to 0..1 range for thresholding and display
arr_min = float(arr.min())
arr_max = float(arr.max())
if arr_max - arr_min > 0:
    arr_norm = (arr - arr_min) / (arr_max - arr_min)
else:
    arr_norm = arr.copy()

st.markdown(f"**Risk raster:** `{risk_tif}` — raw range [{arr_min:.4f}, {arr_max:.4f}] — normalized for UI")

# Display heatmap using matplotlib
if show_heatmap:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(arr_norm, origin='upper', cmap='hot')
    ax.set_title("Risk map (normalized)")
    ax.set_axis_off()
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("normalized probability")
    st.pyplot(fig)

# Build candidate points above threshold
mask = arr_norm >= threshold
rows, cols = mask.nonzero()
probs = arr_norm[rows, cols]

if len(probs) == 0:
    st.info("No pixels above selected threshold. Lower threshold or check model.")
else:
    # Select top-N points by probability
    order = (-probs).argsort()
    order = order[:int(min(top_n, len(order)))]
    rows_sel = rows[order]
    cols_sel = cols[order]
    probs_sel = probs[order]

    # Convert pixel coordinates to lat/lon
    lats = []
    lons = []
    for r, c in zip(rows_sel, cols_sel):
        lat, lon = pixel_to_latlon(transform, r, c)
        lats.append(lat)
        lons.append(lon)

    # Create DataFrame with predicted points
    import pandas as pd
    df_pts = pd.DataFrame({
        'latitude': lats, 
        'longitude': lons, 
        'probability': probs_sel
    })
    st.subheader(f"Predicted risk points: {len(df_pts)} (top {min(top_n, len(probs))})")
    st.dataframe(df_pts.head(200))

    # Display interactive folium map
    try:
        import folium
        from streamlit_folium import st_folium
        
        # Calculate map center
        center_lat = float(df_pts['latitude'].mean())
        center_lon = float(df_pts['longitude'].mean())
        m = folium.Map(location=[center_lat, center_lon], zoom_start=10, tiles='OpenStreetMap')
        
        # Add risk points to map
        if show_clustered:
            from folium.plugins import MarkerCluster
            mc = MarkerCluster()
            for i, row in df_pts.iterrows():
                prob = float(row['probability'])
                # Color coding based on probability
                color = 'red' if prob >= 0.7 else ('orange' if prob >= 0.4 else 'yellow')
                folium.CircleMarker(
                    location=[row['latitude'], row['longitude']],
                    radius=6,
                    color=color,
                    fill=True,
                    fill_opacity=0.7,
                    popup=f"prob={prob:.3f}<br>lat={row['latitude']:.5f}<br>lon={row['longitude']:.5f}"
                ).add_to(mc)
            mc.add_to(m)
        else:
            for i, row in df_pts.iterrows():
                prob = float(row['probability'])
                color = 'red' if prob >= 0.7 else ('orange' if prob >= 0.4 else 'yellow')
                folium.CircleMarker(
                    location=[row['latitude'], row['longitude']],
                    radius=6,
                    color=color,
                    fill=True,
                    fill_opacity=0.7,
                    popup=f"prob={prob:.3f}<br>lat={row['latitude']:.5f}<br>lon={row['longitude']:.5f}"
                ).add_to(m)

        # Overlay FIRMS points if available and requested
        if show_firms:
            chosen, df_firms = load_firms_csv()
            if df_firms is not None:
                # Find latitude/longitude column names
                lat_cols = [c for c in df_firms.columns if c.lower() in ('latitude', 'lat', 'y')]
                lon_cols = [c for c in df_firms.columns if c.lower() in ('longitude', 'lon', 'x')]
                
                if lat_cols and lon_cols:
                    for _, rf in df_firms.head(500).iterrows():
                        try:
                            latf = float(rf[lat_cols[0]])
                            lonf = float(rf[lon_cols[0]])
                            folium.CircleMarker(
                                location=[latf, lonf], 
                                radius=4, 
                                color='blue', 
                                fill=True, 
                                fill_opacity=0.5, 
                                popup=str(rf.get('acq_date', ''))
                            ).add_to(m)
                        except Exception:
                            continue
                else:
                    st.warning("FIRMS CSV loaded but latitude/longitude columns not found.")
            else:
                st.info("No FIRMS CSV files found in data/firms/")

        st.subheader("Interactive map (folium)")
        st_folium(m, width=900, height=600)

        # Add CSV download button
        csv = df_pts.to_csv(index=False)
        st.download_button(
            "Download CSV with predicted points", 
            csv, 
            "predicted_points.csv", 
            "text/csv"
        )
        
    except Exception as e:
        st.error("Failed to display folium map: " + str(e))
        st.info("Make sure folium and streamlit_folium packages are installed in your venv.")