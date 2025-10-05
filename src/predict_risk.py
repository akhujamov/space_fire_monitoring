#!/usr/bin/env python3
"""src/predict_risk.py - loads trained model and applies it to latest SAR timeseries window producing a GeoTIFF risk map.
"""
import os, pickle, numpy as np
try:
    import rasterio
except Exception:
    rasterio = None

def predict_latest(model_path='models/risk_model_rf.pkl', ts_dir='data/sar_timeseries', tile=16, window=3, out_tif='results/risk_map.tif'):
    if rasterio is None:
        raise RuntimeError('rasterio required to save risk GeoTIFF.')
    with open(model_path, 'rb') as f:
        clf = pickle.load(f)
    paths = sorted([os.path.join(ts_dir,p) for p in os.listdir(ts_dir) if p.endswith('.tif')])
    T = len(paths)
    t = T-1
    rasters = []
    for tt in range(t-window+1, t+1):
        with rasterio.open(paths[tt]) as src:
            rasters.append(src.read(1).astype('float32'))
            meta = src.meta.copy()
    rasters = np.stack(rasters, axis=0)
    h = meta['height']; w = meta['width']
    tiles_x = w//tile; tiles_y = h//tile
    risk_map = np.zeros((tiles_y, tiles_x), dtype='float32')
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
            feat = np.array([mean_now, slope, std, lr]).reshape(1,-1)
            risk_map[iy, ix] = clf.predict_proba(feat)[0,1] if hasattr(clf, 'predict_proba') else float(clf.predict(feat)[0])
    risk_full = np.kron(risk_map, np.ones((tile,tile)))
    out_meta = meta.copy()
    out_meta.update({'count':1,'dtype':'float32','driver':'GTiff','height':h,'width':w})
    os.makedirs(os.path.dirname(out_tif) or '.', exist_ok=True)
    with rasterio.open(out_tif, 'w', **out_meta) as dst:
        dst.write(risk_full.astype('float32')[None,...])
    print('Saved risk map to', out_tif)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/risk_model_rf.pkl')
    parser.add_argument('--ts_dir', default='data/sar_timeseries')
    parser.add_argument('--out', default='results/risk_map.tif')
    args = parser.parse_args()
    predict_latest(args.model, args.ts_dir, out_tif=args.out)
