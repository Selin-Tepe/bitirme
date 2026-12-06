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
