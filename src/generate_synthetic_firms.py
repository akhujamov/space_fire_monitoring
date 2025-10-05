#!/usr/bin/env python3
"""
generate_synthetic_firms.py
Автоматически генерирует data/firms/synthetic_firms.csv, сканируя SAR timeseries и отмечая
координаты тайлов с наибольшим приростом backscatter (эмуляция FIRMS).
"""
import os, glob, csv
import numpy as np
try:
    import rasterio
    from rasterio.transform import Affine
except Exception:
    rasterio = None

OUT = "data/firms/synthetic_firms.csv"

def approx_coords(transform, x, y):
    # transform: Affine(a, b, c, d, e, f) ; use c,f origin and a/e resolutions
    # pixel (x,y) -> lon = c + x*a ; lat = f + y*e
    c = transform.c; f = transform.f; a = transform.a; e = transform.e
    lon = c + x * a
    lat = f + y * e
    return lat, lon

def main(ts_dir="data/sar_timeseries", out_csv=OUT, top_k=10):
    if rasterio is None:
        raise SystemExit("rasterio not installed; install rasterio to auto-generate synthetic FIRMS.")
    paths = sorted([p for p in glob.glob(os.path.join(ts_dir, "*.tif"))])
    if len(paths) < 2:
        raise SystemExit("Need at least 2 SAR timesteps in " + ts_dir)
    # read rasters into array T x H x W
    arrs = []
    for p in paths:
        with rasterio.open(p) as src:
            arrs.append(src.read(1).astype('float32'))
            meta = src.meta.copy()
    arrs = np.stack(arrs, axis=0)
    T, H, W = arrs.shape

    # compute change between t and t+1: diff = previous - current (we treat decrease as burn),
    # but for synthetic FIRMS we will find large positive changes in (arr[t+1] - arr[t]) or simply peaks.
    records = []
    for t in range(T-1):
        diff = arrs[t+1] - arrs[t]
        # flatten and take top_k locations by absolute change
        flat = np.abs(diff).ravel()
        idx = np.argsort(flat)[-top_k:]
        for i in idx:
            y = i // W
            x = i % W
            lat, lon = approx_coords(meta['transform'], x, y)
            records.append({
                'latitude': float(lat),
                'longitude': float(lon),
                'acq_date': f"2025-09-{10+t+1}",
                'acq_time': 1200 + t,
                'time_index': t+1
            })
    # write CSV
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['latitude','longitude','acq_date','acq_time','time_index'])
        writer.writeheader()
        for r in records:
            writer.writerow(r)
    print("Wrote", out_csv, "with", len(records), "rows")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--ts_dir', default='data/sar_timeseries')
    parser.add_argument('--out', default=OUT)
    parser.add_argument('--top_k', type=int, default=10, help='top K pixels per timestep to mark')
    args = parser.parse_args()
    main(ts_dir=args.ts_dir, out_csv=args.out, top_k=args.top_k)
