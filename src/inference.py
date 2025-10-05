#!/usr/bin/env python3
"""
inference.py
Поддерживает аргументы --model --input --out.
Читает GeoTIFF, нормализует каналы, ресайзит до размера модели (по умолчанию 128x128),
прогоняет UNet и сохраняет бинарную маску (GeoTIFF).
"""
import argparse
import os
import numpy as np
import rasterio
from rasterio.transform import from_origin
from skimage.transform import resize
import torch
from model import SimpleUNet

def normalize_band(b):
    b = b.astype('float32')
    mn, mx = b.min(), b.max()
    if mx - mn == 0:
        return np.zeros_like(b)
    return (b - mn) / (mx - mn)

def read_raster(path):
    with rasterio.open(path) as src:
        meta = src.meta.copy()
        arr = src.read()  # shape: (bands, H, W)
    return arr, meta

def write_mask_tif(path, mask, meta, out_width, out_height):
    # mask: 2D numpy (H_new, W_new) with 0/1 values
    # adjust meta
    out_meta = meta.copy()
    out_meta.update({
        'driver': 'GTiff',
        'height': out_height,
        'width': out_width,
        'count': 1,
        'dtype': 'uint8'
    })
    # compute new transform to keep georeference approx:
    tr = meta.get('transform', None)
    if tr is not None:
        # tr is Affine: tr.a = xres, tr.e = -yres, tr.c = xoff, tr.f = yoff
        try:
            old_width = meta['width']
            old_height = meta['height']
            old_xres = tr.a
            old_yres = abs(tr.e)
            scale_x = old_width / float(out_width)
            scale_y = old_height / float(out_height)
            new_xres = old_xres * scale_x
            new_yres = old_yres * scale_y
            ulx = tr.c
            uly = tr.f
            new_tr = from_origin(ulx, uly, new_xres, new_yres)
            out_meta['transform'] = new_tr
        except Exception:
            pass

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with rasterio.open(path, 'w', **out_meta) as dst:
        dst.write((mask.astype('uint8') * 255)[None, ...])

def main(model_path, input_tif, out_tif, model_size=128, device='cpu', threshold=0.5):
    # load raster
    arr, meta = read_raster(input_tif)
    bands, H, W = arr.shape
    # normalize per-band and resize to model size
    normalized = np.stack([normalize_band(arr[i]) for i in range(bands)], axis=0)
    # if bands < 3, pad with zeros to 3; if >3, take first 3
    if normalized.shape[0] < 3:
        pad = np.zeros((3 - normalized.shape[0], H, W), dtype='float32')
        normalized = np.concatenate([normalized, pad], axis=0)
    elif normalized.shape[0] > 3:
        normalized = normalized[:3]

    # resize each band to model_size
    resized = np.stack([resize(normalized[i], (model_size, model_size), preserve_range=True, anti_aliasing=True) for i in range(3)], axis=0)
    # to tensor
    x = torch.from_numpy(resized).unsqueeze(0).float().to(device)  # shape (1,3,H,W)
    # load model
    model = SimpleUNet(in_ch=3, out_ch=1)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    with torch.no_grad():
        pred = model(x).squeeze(0).squeeze(0).cpu().numpy()  # (model_size, model_size)
    # threshold
    mask = (pred >= threshold).astype('uint8')

    # save mask as GeoTIFF resized to model_size (with approx geotransform)
    write_mask_tif(out_tif, mask, meta, model_size, model_size)
    # also save numpy version
    np_out = os.path.splitext(out_tif)[0] + '.npy'
    np.save(np_out, pred)
    print("Saved mask TIFF:", out_tif)
    print("Saved raw prediction (numpy):", np_out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='path to model .pth')
    parser.add_argument('--input', required=True, help='input GeoTIFF')
    parser.add_argument('--out', default='results/mask.tif', help='output mask tiff')
    parser.add_argument('--size', type=int, default=128, help='model input size (square)')
    parser.add_argument('--threshold', type=float, default=0.5, help='binarization threshold')
    args = parser.parse_args()
    if not os.path.exists(args.model):
        raise SystemExit(f"Model file not found: {args.model}\nRun: python src/train.py --save {args.model} to create a sample model.")
    if not os.path.exists(args.input):
        raise SystemExit(f"Input file not found: {args.input}")
    main(args.model, args.input, args.out, model_size=args.size, threshold=args.threshold)
