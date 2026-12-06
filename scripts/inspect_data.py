"""Print a compact report of the downloaded files (formats, headers, ranges).

Needs only the standard library, plus openpyxl for the GSVS17 workbook:
    pip install openpyxl
    python scripts/inspect_data.py
"""
import glob
import math
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def head(path, n):
    with open(path, "r", errors="replace") as f:
        return [next(f).rstrip("\n") for _ in range(n)]


def isg_header(path):
    out, on = [], False
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.lower().startswith("begin_of_head"):
                on = True
                continue
            if s.lower().startswith("end_of_head"):
                break
            if on:
                out.append(s)
    return out


def col_ranges(path, cols, sep=None, skip=0, limit=None):
    mins, maxs, n = [math.inf] * len(cols), [-math.inf] * len(cols), 0
    with open(path, "r", errors="replace") as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            p = line.replace(",", " ").split() if sep is None else line.split(sep)
            try:
                v = [float(p[c]) for c in cols]
            except (ValueError, IndexError):
                continue
            n += 1
            for k, x in enumerate(v):
                mins[k], maxs[k] = min(mins[k], x), max(maxs[k], x)
            if limit and n >= limit:
                break
    return n, mins, maxs


def main():
    print("=== ISG headers ===")
    for p in sorted(glob.glob(str(RAW / "*.isg"))):
        print(f"--- {Path(p).name}")
        for l in isg_header(p):
            print("  ", l)

    print("\n=== xGEOID17RefB.gfc (header) ===")
    p = RAW / "xGEOID17RefB.gfc"
    with open(p, "r", errors="replace") as f:
        for i, line in enumerate(f):
            print("  ", line.rstrip())
            if line.strip().lower().startswith("end_of_head") or i > 60:
                break
        for _ in range(3):
            print("  ", next(f).rstrip())

    print("\n=== Terrestrial gravity (lat lon h g id year) ===")
    n, mn, mx = col_ranges(RAW / "Colorado_gravity_data.dat", [0, 1, 2, 3])
    print(f"  points={n}\n  min={mn}\n  max={mx}")

    print("\n=== GPS/levelling (lat lon h_ell h_ortho) ===")
    n, mn, mx = col_ranges(RAW / "Colorado_GPSBM_v2.2_08Feb18.txt", [1, 2, 3, 4], sep=",", skip=1)
    print(f"  marks={n}\n  min={mn}\n  max={mx}")

    print("\n=== GRAV-D (lat lon h g) ===")
    n, mn, mx = col_ranges(RAW / "GRAVD_ms05_median_debiased_1hz.txt", [3, 4, 5, 6], sep=",", skip=1)
    print(f"  records={n}\n  min={mn}\n  max={mx}")

    print("\n=== DEM (first lines) ===")
    for l in head(RAW / "Colorado_dem.grd", 3):
        print("  ", l[:200])

    print("\n=== GSVS17_FieldData.xlsx ===")
    try:
        import openpyxl
    except ImportError:
        print("  openpyxl missing: pip install openpyxl")
        return
    wb = openpyxl.load_workbook(RAW / "GSVS17_FieldData.xlsx", read_only=True, data_only=True)
    for ws in wb.worksheets:
        print(f"--- sheet '{ws.title}' rows={ws.max_row} cols={ws.max_column}")
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i >= 8:
                break
            print("  ", [c for c in row if c is not None][:14])


if __name__ == "__main__":
    main()
