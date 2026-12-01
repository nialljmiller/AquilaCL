"""Per-bird table of the final behaviour outputs of one run (no new modelling; reads existing stage outputs).

Columns: reference fields (demography birds.csv); daily hours from the time budgets (bird mean over qualifying
bird-days: flight incl. bout time, quiet ground = ground sub-state 0.0, active ground = sub-state 0.1 incl. bout
time; sub-state ids as in the budgets run's SUBSTATES); window shares of the rule-chosen states (analysis
m6_bird_summary.csv); anomaly counts (scored days, top-1 % days, scored bouts, top-1 % bouts by content and by
sequence) and the bird-among-birds score. Writes OUT/birds.csv; OUT must be new or empty. Bird IDs stay on the cluster.

    python scripts/final_pack.py --budgets B --analysis A --demography D --anomaly N --run-name sc_seqcat_s0 --out OUT
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def per_bird(budgets: Path, analysis: Path, demography: Path, anomaly: Path, run: str) -> pd.DataFrame:
    ref = pd.read_csv(demography / "birds.csv")[["bird", "sex", "tagged_young", "migrant", "cohort", "track_days",
                                                 "n_kept", "cont_share", "gps_share"]]
    D = pd.read_csv(budgets / "birddays.csv")
    Q = D[D["qualifies"]].copy()
    Q["d_active_ground"] = Q["d_sub_0.1"] + Q["d_sub_bout_0.1"]
    g = Q.groupby("bird")
    bud = pd.DataFrame({"qualifying_days": g.size(), "flight_h_per_day": g["d_flight"].mean(),
                        "quiet_ground_h_per_day": g["d_sub_0.0"].mean(),
                        "active_ground_h_per_day": g["d_active_ground"].mean(),
                        "months_with_days": g["month"].nunique()}).reset_index()
    summ = pd.read_csv(analysis / "m6_bird_summary.csv")
    share = summ[["bird"] + [c for c in summ.columns if c.startswith("share_state_")]
                 + ["state_entropy_bits"]].rename(columns=lambda c: c.replace("share_state_", "window_share_state_"))
    days = pd.read_csv(anomaly / f"beh_days_{run}.csv")
    bouts = pd.read_csv(anomaly / f"beh_bouts_{run}.csv")
    an = pd.DataFrame({
        "days_scored": days.groupby("bird").size(),
        "days_top1pct": days.groupby("bird")["top1pct"].sum(),
        "bouts_scored": bouts.groupby("bird").size(),
        "bouts_top1pct_content": bouts.groupby("bird")["top1pct_content"].sum(),
        "bouts_top1pct_sequence": bouts.groupby("bird")["top1pct_seq"].sum()}).reset_index()
    l2 = pd.read_csv(anomaly / f"l2_birds_{run}.csv").rename(columns={"l2_score": "bird_among_birds_score",
                                                                      "n_cells": "bird_among_birds_cells"})
    out = ref
    for t in (bud, share, an, l2):
        out = out.merge(t, on="bird", how="left")
    return out.sort_values("bird")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("budgets", "analysis", "demography", "anomaly", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--run-name", required=True)
    a = ap.parse_args(argv)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty: refusing")
    a.out.mkdir(parents=True, exist_ok=True)
    t = per_bird(a.budgets, a.analysis, a.demography, a.anomaly, a.run_name)
    t.to_csv(a.out / "birds.csv", index=False)
    print(f"wrote {len(t)} birds to {a.out / 'birds.csv'}")


if __name__ == "__main__":
    main()
