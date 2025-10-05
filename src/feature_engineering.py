#!/usr/bin/env python3
"""src/feature_engineering.py
Build tile-level features from SAR time-series and FIRMS CSV.
Produces CSV ready for training a risk model.
"""
import os
import numpy as np
import pandas as pd
try:
    import rasterio
except Exception:
    rasterio = None

def build_dataset(ts_paths, firms_csv, tile=16, window=3, out_csv='data/synthetic_dataset.csv'):
    if rasterio is None:
        raise RuntimeError('rasterio is required to run feature engineering. Install dependencies.')
    firms = pd.read_csv(firms_csv)
    with rasterio.open(ts_paths[0]) as src:
        h = src.height; w = src.width
    tiles_x = w // tile; tiles_y = h // tile
    records = []
    T = len(ts_paths)
    for t in range(window-1, T-1):
        rasters = []
        for tt in range(t-window+1, t+1):
            with rasterio.open(ts_paths[tt]) as src:
                rasters.append(src.read(1).astype('float32'))
        rasters = np.stack(rasters, axis=0)
        for ix in range(tiles_x):
            for iy in range(tiles_y):
                x0 = ix*tile; x1 = x0+tile
                y0 = iy*tile; y1 = y0+tile
                tile_stack = rasters[:, y0:y1, x0:x1]
                means = tile_stack.mean(axis=(1,2))
                mean_now = float(means[-1])
                slope = float(np.polyfit(range(len(means)), means, 1)[0])
                std = float(tile_stack.std())
                prev = tile_stack[-2].mean() if tile_stack.shape[0]>=2 else tile_stack[-1].mean()
                lr = float(np.log(max(prev,1e-6)/max(tile_stack[-1].mean(),1e-6)))
                # bounding box approx (uses known transform)
                lon0 = -123.0 + x0*0.001; lon1 = -123.0 + (x1)*0.001
                lat0 = 45.0 - (y1)*0.001; lat1 = 45.0 - (y0)*0.001
                hits = firms[(firms['time_index']==(t+1)) & (firms['longitude']>=lon0) & (firms['longitude']<=lon1) & (firms['latitude']>=lat0) & (firms['latitude']<=lat1)]
                label = 1 if not hits.empty else 0
                records.append({'t':t,'ix':ix,'iy':iy,'mean_now':mean_now,'slope':slope,'std':std,'lr':lr,'label':label})
    pd.DataFrame.from_records(records).to_csv(out_csv, index=False)
    print('Saved dataset to', out_csv)

if __name__ == '__main__':
    import argparse, glob
    parser = argparse.ArgumentParser()
    parser.add_argument('--ts_dir', default='data/sar_timeseries')
    parser.add_argument('--firms', default='data/firms/synthetic_firms.csv')
    parser.add_argument('--out', default='data/synthetic_dataset.csv')
    parser.add_argument('--tile', type=int, default=16)
    parser.add_argument('--window', type=int, default=3)
    args = parser.parse_args()
    paths = sorted(glob.glob(os.path.join(args.ts_dir, '*.tif')))
    build_dataset(paths, args.firms, tile=args.tile, window=args.window, out_csv=args.out)
