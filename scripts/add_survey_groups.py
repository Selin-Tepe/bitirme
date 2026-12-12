"""Add the survey group column `grp` to a processed observations.parquet (terrestrial rows come first, in the order of
Colorado_gravity_data.dat). Idempotent.  python scripts/add_survey_groups.py data/processed/v4 data/processed/n1080v2"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pinngeoid.io.gravity import read_terrestrial   # noqa: E402
from pinngeoid.surveys import assign_groups         # noqa: E402

t = read_terrestrial(ROOT / "data" / "raw" / "Colorado_gravity_data.dat")
for d in sys.argv[1:]:
    p = Path(d) / "observations.parquet"
    o = pd.read_parquet(p)
    assert np.allclose(o["lat"].iloc[:len(t)].to_numpy(), t["lat"].to_numpy()), "row order differs"
    sv = np.full(len(o), -1); sv[:len(t)] = t["survey"].to_numpy()
    o["grp"] = assign_groups(sv, (o["kind"] == "terrestrial").to_numpy(), o["outlier"].to_numpy())
    o.to_parquet(p, index=False)
    print(d, "groups:", int(o["grp"].max()) + 1, "big surveys;", int(((o["grp"] == -1)).sum()), "terrestrial rows in small surveys")
