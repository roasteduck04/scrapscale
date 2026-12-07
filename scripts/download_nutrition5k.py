"""Download the Nutrition5k subset this project uses: overhead RGB images, metadata and splits.

Nutrition5k (Google Research) is released under CC BY 4.0:
https://github.com/google-research-datasets/Nutrition5k

Usage:  python scripts/download_nutrition5k.py [--out data/nutrition5k] [--workers 16]
Re-running skips files that are already complete, so it is safe to resume.
"""

import argparse
import json
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "nutrition5k_dataset"
ROOT = "nutrition5k_dataset/"
LIST_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
FILE_URL = f"https://storage.googleapis.com/{BUCKET}/"

# (prefix under ROOT, filename filter). None = take every file under the prefix.
WANTED = [
    ("metadata/", None),
    ("dish_ids/", None),
    ("imagery/realsense_overhead/", "rgb.png"),
]


def list_objects(prefix):
    token = None
    while True:
        query = {"prefix": ROOT + prefix, "fields": "items(name,size),nextPageToken", "maxResults": "1000"}
        if token:
            query["pageToken"] = token
        with urllib.request.urlopen(f"{LIST_API}?{urllib.parse.urlencode(query)}", timeout=60) as r:
            page = json.load(r)
        for item in page.get("items", []):
            yield item["name"], int(item["size"])
        token = page.get("nextPageToken")
        if not token:
            return


def fetch(name, size, out_dir):
    dest = out_dir / name[len(ROOT):]
    if dest.exists() and dest.stat().st_size == size:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = FILE_URL + urllib.parse.quote(name)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
            if tmp.stat().st_size != size:
                raise OSError(f"size mismatch for {name}")
            tmp.replace(dest)
            return size
        except OSError:
            if attempt == 2:
                raise
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/nutrition5k")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out_dir = Path(args.out)

    jobs = []
    for prefix, suffix in WANTED:
        for name, size in list_objects(prefix):
            if name.endswith("/") or (suffix and not name.endswith(suffix)):
                continue
            jobs.append((name, size))
    total = sum(s for _, s in jobs)
    print(f"{len(jobs)} files, {total / 1e9:.2f} GB to check", flush=True)

    done_bytes, failed = 0, []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, n, s, out_dir): n for n, s in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                done_bytes += fut.result()
            except Exception as e:  # keep going; report at the end
                failed.append((futures[fut], str(e)))
            if i % 500 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} files, {done_bytes / 1e9:.2f} GB downloaded this run", flush=True)

    if failed:
        print(f"{len(failed)} files failed, re-run to retry:", file=sys.stderr)
        for n, e in failed[:20]:
            print(f"  {n}: {e}", file=sys.stderr)
        sys.exit(1)
    print("done")


if __name__ == "__main__":
    main()
