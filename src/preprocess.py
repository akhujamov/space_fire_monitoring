#!/usr/bin/env python3
"""preprocess.py
Пример предобработки: читает GeoTIFF через rasterio, нормализует и сохраняет numpy array.
"""
import argparse, rasterio, numpy as np, os

def normalize(arr):
    arr = arr.astype('float32')
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max - arr_min == 0:
        return np.zeros_like(arr)
    return (arr - arr_min) / (arr_max - arr_min)

def main(input_tif, out_tif):
    with rasterio.open(input_tif) as src:
        meta = src.meta.copy()
        arr = src.read().astype('float32')
    arr_norm = normalize(arr)
    # save as single-band float32 (example)
    meta.update(dtype='float32', count=arr_norm.shape[0])
    os.makedirs(os.path.dirname(out_tif) or '.', exist_ok=True)
    with rasterio.open(out_tif, 'w', **meta) as dst:
        dst.write(arr_norm)
    print('Saved preprocessed to', out_tif)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    main(args.input, args.out)
