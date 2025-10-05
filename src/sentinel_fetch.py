#!/usr/bin/env python3
# sentinel_fetch.py - STAC-based Sentinel-1 downloader (Planetary Computer)
import argparse, os, requests
from pystac_client import Client
import planetary_computer as pc

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"

def find_and_download(bbox, start, end, dest_dir, polarization_preference=('vv','vh')):
    os.makedirs(dest_dir, exist_ok=True)
    catalog = Client.open(PC_STAC)
    search = catalog.search(collections=['sentinel-1-grd'], bbox=bbox, datetime=f"{start}/{end}", limit=20)
    items = list(search.get_items())
    if not items:
        print('No Sentinel-1 items found for this bbox/time.')
        return None
    print(f'Found {len(items)} items; trying to download first matching asset.')
    for item in items:
        signed = pc.sign(item)
        for pol in polarization_preference:
            for asset_key, asset in signed.assets.items():
                if pol in asset_key.lower() or pol in asset.href.lower():
                    href = asset.href
                    fname = os.path.basename(href.split('?')[0])
                    out = os.path.join(dest_dir, fname)
                    print('Downloading', href)
                    try:
                        r = requests.get(href, stream=True, timeout=60)
                    except Exception as e:
                        print('Download request failed:', e); continue
                    if r.status_code == 200:
                        with open(out, 'wb') as f:
                            for chunk in r.iter_content(1024*1024):
                                if chunk:
                                    f.write(chunk)
                        print('Saved', out)
                        return out
                    else:
                        print('Failed download status', r.status_code)
    print('No preferred assets downloaded. Items exist but matching COG asset not found.')
    return None

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bbox', nargs=4, type=float, required=True)
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True)
    parser.add_argument('--out', default='data/sentinel')
    args = parser.parse_args()
    find_and_download(args.bbox, args.start, args.end, args.out)
