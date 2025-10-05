#!/usr/bin/env python3
"""
tools/create_demo_tif.py
Создаёт синтетический GeoTIFF (3 канала) для тестирования pipeline.
Выход: data/example.tif
"""
import os
import numpy as np
import rasterio
from rasterio.transform import from_origin

def create_demo_tif(path="data/example.tif"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    width = 256
    height = 256
    transform = from_origin(-123.0, 45.0, 0.01, 0.01)  # простая геопривязка

    # Генерация трёх каналов: red, nir, thermal
    x = np.linspace(0, 1, width)
    y = np.linspace(0, 1, height)
    gx, gy = np.meshgrid(x, y)
    red = (gx * 1000 + gy * 100).astype('float32')
    nir = ((1.0 - gx) * 1000 + gy * 50).astype('float32')
    thermal = np.full((height, width), 280.0, dtype='float32')

    # добавляем "горячие точки" (имитация очагов)
    np.random.seed(42)
    hotspots = [(60, 70, 120), (150, 120, 200), (200, 40, 180)]
    for cx, cy, amp in hotspots:
        rr = np.arange(height) - cy
        cc = np.arange(width) - cx
        r2 = rr[:, None]**2 + cc[None, :]**2
        mask = np.exp(-r2 / (2 * (6**2)))
        thermal += (mask * amp).astype('float32')
        red += (mask * amp * 0.8).astype('float32')

    stack = np.stack([red, nir, thermal], axis=0)

    meta = {
        'driver': 'GTiff',
        'dtype': 'float32',
        'count': 3,
        'height': height,
        'width': width,
        'transform': transform,
        'crs': 'EPSG:4326'
    }

    with rasterio.open(path, 'w', **meta) as dst:
        dst.write(stack)

    print("Demo GeoTIFF created at:", path)

if __name__ == "__main__":
    create_demo_tif()
