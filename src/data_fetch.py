#!/usr/bin/env python3
"""data_fetch.py — robust downloader for FIRMS CSV.
Tries several known FIRMS URLs. If all fail, copies bundled demo CSV (data/demo/firms_demo_sample.csv)
as a fallback so the project still runs for demo purposes.
"""
import argparse, os, requests, sys, time, shutil

CANDIDATE_URLS = [
    # current/common patterns (may change)
    "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_Global_24h.csv",
    "https://firms.modaps.eosdis.nasa.gov/active_fire/text/Global_24h.csv",
    "https://firms.modaps.eosdis.nasa.gov/active_fire/text/Global_7d.csv",
    "https://firms.modaps.eosdis.nasa.gov/active_fire/text/Global_48h.csv",
    "https://firms.modaps.eosdis.nasa.gov/active_fire/csv/VIIRS_SNPP_7d.csv",
]

HEADERS = {"User-Agent": "space-fire-monitor/1.0 (+https://example.org)"}

def try_download(url, dest_dir, timeout=30):
    try:
        print(f"Trying: {{url}} ...")
        r = requests.get(url, stream=True, timeout=timeout, headers=HEADERS)
    except requests.exceptions.RequestException as e:
        print("Request failed:", e)
        return None
    if r.status_code == 200:
        os.makedirs(dest_dir, exist_ok=True)
        local_name = os.path.join(dest_dir, os.path.basename(url.split("?")[0]))
        with open(local_name, 'wb') as f:
            for chunk in r.iter_content(1024*1024):
                if chunk:
                    f.write(chunk)
        print('Saved:', local_name)
        return local_name
    else:
        print('Status:', r.status_code)
        return None

def copy_demo(dest_dir):
    script_dir = os.path.dirname(__file__) or '.'
    demo_src = os.path.join(script_dir, '..', 'data', 'demo', 'firms_demo_sample.csv')
    demo_src = os.path.normpath(demo_src)
    if not os.path.exists(demo_src):
        print('Demo sample not found at', demo_src)
        return None
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, os.path.basename(demo_src))
    shutil.copyfile(demo_src, dest)
    print('Copied demo sample to', dest)
    return dest

def download_firms_csv(dest):
    # try known URLs
    for url in CANDIDATE_URLS:
        out = try_download(url, dest)
        if out:
            return out
        time.sleep(0.3)
    # fallback: copy bundled demo CSV
    print('\nAll automatic attempts failed. Using bundled demo sample to continue the demo.')
    return copy_demo(dest)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--download-firms', action='store_true')
    parser.add_argument('--out', default='data/firms')
    args = parser.parse_args()
    if args.download_firms:
        download_firms_csv(args.out)
    else:
        parser.print_help()
