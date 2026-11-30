"""Model inputs for the level-2 environment designs from env features (env.py join output), one parquet per bird.

Kept: wind (u, v, speed at 10 and 100 m), boundary-layer height, upward sensible heat flux, w*, elevation, slope,
relief, height above ground, orographic uplift; aspect as sin and cos (circular); two missing indicators
(meteorology missing, terrain missing). Dropped: pos_source and pos_dt_s (how the position was found: recording
structure, not environment), era5t and env_flag (bookkeeping). Rows and order are unchanged; NaN stays NaN (seq.py
sets it to 0 after standardisation, and the indicators carry the missingness).

    python scripts/env_model_inputs.py --features ENV/features_v1 --out ENV/model_v1
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MET = ["u10_ms", "v10_ms", "u100_ms", "v100_ms", "ws10_ms", "ws100_ms", "blh_m", "shf_up_wm2", "wstar_ms"]
TERRAIN = ["elev_m", "slope_deg", "relief_m", "hag_m", "wo_ms"]


def model_inputs(d: pd.DataFrame) -> pd.DataFrame:
    out = d[MET + TERRAIN].astype(np.float32).copy()
    a = np.deg2rad(d["aspect_deg"].to_numpy(np.float64))
    out["aspect_sin"] = np.sin(a).astype(np.float32)
    out["aspect_cos"] = np.cos(a).astype(np.float32)
    out["met_missing"] = d[MET].isna().any(axis=1).astype(np.float32)
    out["terrain_missing"] = d[TERRAIN].isna().any(axis=1).astype(np.float32)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty: refusing")
    a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(a.features.glob("*.parquet"))
    for f in files:
        model_inputs(pd.read_parquet(f)).to_parquet(a.out / f.name, index=False)
    print(f"wrote {len(files)} birds to {a.out}")


if __name__ == "__main__":
    main()
