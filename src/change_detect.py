#!/usr/bin/env python3
"""change_detect.py - log-ratio SAR change detection"""
import argparse, os, numpy as np, rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy.ndimage import gaussian_filter

def read_first_band(path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype('float32')
        meta = src.meta.copy()
    return arr, meta

def reproject_to(src_path, dst_meta):
    with rasterio.open(src_path) as src:
        data = src.read(1)
        dst = np.zeros((dst_meta['height'], dst_meta['width']), dtype='float32')
        reproject(
            source=data,
            destination=dst,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=dst_meta['transform'], dst_crs=dst_meta['crs'],
            resampling=Resampling.bilinear
        )
    return dst

def log_ratio(pre, post, eps=1e-6):
    pre = np.maximum(pre, eps)
    post = np.maximum(post, eps)
    return np.log(pre / post)

def save_mask(out_path, mask, meta):
    out_meta = meta.copy()
    out_meta.update({'count':1, 'dtype':'uint8', 'driver':'GTiff'})
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with rasterio.open(out_path, 'w', **out_meta) as dst:
        dst.write((mask.astype('uint8') * 255)[None, ...])

def main(pre_path, post_path, out_path, threshold=1.0, smooth=1.0):
    pre, pre_meta = read_first_band(pre_path)
    post, post_meta = read_first_band(post_path)

    # reproject if necessary
    if pre_meta.get('crs') != post_meta.get('crs') or pre_meta.get('transform') != post_meta.get('transform') or pre_meta.get('width') != post_meta.get('width') or pre_meta.get('height') != post_meta.get('height'):
        print('Reprojecting post to pre grid...')
        post = reproject_to(post_path, pre_meta)

    if smooth and smooth > 0:
        pre = gaussian_filter(pre, sigma=smooth)
        post = gaussian_filter(post, sigma=smooth)

    lr = log_ratio(pre, post)
    burn_score = -lr
    mask = (burn_score > threshold).astype('uint8')

    save_mask(out_path, mask, pre_meta)
    np.save(out_path.replace('.tif','.npy'), burn_score)
    print('Saved mask to', out_path)
    print('Saved continuous score to', out_path.replace('.tif','.npy'))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pre', required=True)
    parser.add_argument('--post', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--threshold', type=float, default=1.0)
    parser.add_argument('--smooth', type=float, default=1.0)
    args = parser.parse_args()
    main(args.pre, args.post, args.out, threshold=args.threshold, smooth=args.smooth)
