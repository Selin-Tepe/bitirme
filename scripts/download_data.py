"""Download the Colorado experiment data into data/raw/.

Usage:  python scripts/download_data.py [--only inputs|validation|comparison_models]
Skips files that already exist. Unzips .zip archives next to the download.
"""
import argparse, sys, zipfile
from pathlib import Path
import requests, yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def fetch(url, dest):
    if dest.exists():
        print(f"  skip   {dest.name}")
        return
    print(f"  get    {url}")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.rename(dest)
    if dest.suffix == ".zip":
        with zipfile.ZipFile(dest) as z:
            z.extractall(dest.parent)


def urls(section):
    for name, v in section.items():
        if "url" in v:
            yield name, v["url"], v.get("alt")
        else:  # comparison models: G / Q
            for kind, u in v.items():
                yield f"{name}_{kind}", u, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["inputs", "validation", "comparison_models"])
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs" / "data_sources.yaml"))
    RAW.mkdir(parents=True, exist_ok=True)
    failed = []
    for sec in ["inputs", "validation", "comparison_models"]:
        if args.only and sec != args.only:
            continue
        print(f"[{sec}]")
        for name, url, alt in urls(cfg[sec]):
            for u in [url] + ([alt] if alt else []):
                try:
                    fetch(u, RAW / Path(u).name)
                    break
                except Exception as e:  # try the alternative mirror
                    print(f"  FAIL   {u}: {e}")
            else:
                failed.append(name)
    if failed:
        print("Failed:", ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
