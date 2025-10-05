#!/usr/bin/env python3
"""tools/create_demo_sar_tif.py
Generate synthetic SAR-like GeoTIFF for demo using rasterio.
Usage: python tools/create_demo_sar_tif.py --out data/pre_sar.tif
"""
import argparse, os, numpy as np
try:
    import rasterio
    from rasterio.transform import from_origin
except Exception:
    rasterio = None
    from_origin = None

def create_demo_sar(path='data/example_sar.tif', width=512, height=512, seed=0):
    if rasterio is None:
        print('rasterio not installed; please install dependencies to generate TIFFs.')
        open(path, 'wb').close()
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.random.seed(seed)
    background = np.random.rayleigh(scale=1.0, size=(height, width)).astype('float32') * 100.0
    for cx, cy, amp in [(120, 150, 400), (320, 200, 600), (200, 360, 500)]:
        rr = np.arange(height) - cy
        cc = np.arange(width) - cx
        r2 = rr[:, None]**2 + cc[None, :]**2
        mask = np.exp(-r2 / (2 * (10**2)))
        background += (mask * amp).astype('float32')
    meta = {
        'driver': 'GTiff',
        'dtype': 'float32',
        'count': 1,
        'height': height,
        'width': width,
        'transform': from_origin(-123.0, 45.0, 0.001, 0.001) if from_origin else None,
        'crs': 'EPSG:4326'
    }
    with rasterio.open(path, 'w', **meta) as dst:
        dst.write(background[np.newaxis, ...])
    print('Created demo SAR TIFF at', path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data/example_sar.tif')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    create_demo_sar(args.out, seed=args.seed)
