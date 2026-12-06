"""One interface for every model: validation code only ever sees a Predictor."""
from typing import Optional, Protocol

import numpy as np

from .isg import IsgGrid, read_isg


class Predictor(Protocol):
    name: str
    tide_system: Optional[str]

    def zeta(self, lat, lon, h) -> np.ndarray: ...     # height anomaly [m]
    def geoid(self, lat, lon, h) -> np.ndarray: ...    # geoid height [m] (supplementary)


class GridPredictor:
    """A ready-made ISG grid (quasi-geoid 'Q' -> zeta, geoid 'G' -> geoid). The other quantity is not derived."""

    def __init__(self, grid: IsgGrid, kind: str, name: str):
        if kind not in ("Q", "G"):
            raise ValueError("kind must be 'Q' (quasi-geoid) or 'G' (geoid)")
        self.grid, self.kind, self.name = grid, kind, name
        self.tide_system = grid.header.get("tide system")
        self.ellipsoid = grid.header.get("ref ellipsoid")

    @classmethod
    def from_file(cls, path, kind, name):
        return cls(read_isg(path), kind, name)

    def zeta(self, lat, lon, h=None):
        if self.kind != "Q":
            raise NotImplementedError(f"{self.name}: a geoid grid does not give zeta; use the Q grid")
        return self.grid.sample(lat, lon)

    def geoid(self, lat, lon, h=None):
        if self.kind != "G":
            raise NotImplementedError(f"{self.name}: a quasi-geoid grid does not give N; use the G grid")
        return self.grid.sample(lat, lon)


class NetPredictor:
    """Trained residual-potential network + reference field: zeta = (T_res + T_ref) / gamma  (Bruns)."""

    def __init__(self, model, centre, field=None, name="net", tide_system=None, device="cpu"):
        self.model, self.centre, self.field = model, np.asarray(centre, float), field
        self.name, self.device = name, device
        self.tide_system = tide_system if tide_system is not None else (field.tide_system if field else None)

    def zeta(self, lat, lon, h):
        import torch
        from . import conventions as C
        from .coords import geodetic_to_ecef
        lat, lon, h = (np.atleast_1d(np.asarray(v, float)) for v in (lat, lon, h))
        x, y, z = geodetic_to_ecef(lat, lon, h)
        dt = next(self.model.parameters()).dtype
        rel = torch.as_tensor(np.column_stack([x, y, z]) - self.centre, dtype=dt, device=self.device)
        with torch.no_grad():
            t_res = self.model(rel).reshape(-1).double().cpu().numpy()
        t_ref = self.field.eval(lat, lon, h)[0] if self.field is not None else 0.0
        return (t_res + t_ref) / C.normal_gravity_at_height(lat, h)

    def geoid(self, lat, lon, h):
        raise NotImplementedError("the network predicts zeta; N needs the separation term (see io/gsvs.py)")
