"""Glue shared by the scripts: configuration, device choice, region geometry, run ids."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_region(name="colorado"):
    return load_yaml(ROOT / "configs" / "region" / f"{name}.yaml")


def pick_device(prefer=None):
    """cuda > cpu. MPS only when explicitly requested (it aborts uncatchably on some Macs; float32 only)."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    if prefer:
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def device_mem_mb(device):
    import torch
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 2 ** 20
    if device == "mps":
        try:
            return torch.mps.driver_allocated_memory() / 2 ** 20
        except Exception:
            return float("nan")
    return float("nan")


def run_id(cfg: dict):
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:10]


def region_geometry(rcfg):
    """centre/span of the ECEF bounding box of the region (corners, lowest to highest height) for the
    fixed input normalisation of the network."""
    from .coords import geodetic_to_ecef
    pts = []
    for la in rcfg["lat"]:
        for lo in rcfg["lon"]:
            for h in (rcfg["levels"]["h_min"], rcfg["collocation"]["h_hi"]):
                pts.append(geodetic_to_ecef(la, lo, h))
    pts = np.array(pts)
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    pad = 0.05 * (mx - mn)
    return dict(centre=(mn + mx) / 2, span=(mx - mn) / 2 + pad)
