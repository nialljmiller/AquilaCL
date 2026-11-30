"""One-seed screen of design variants against a baseline scorecard (declared before results, 2026-11-30).

For each variant card: every selection row (kind "S" in both cards) counts +1 when the variant is better than the
baseline by at least the row's minimum effect, -1 when it is worse by that much; screen score = the sum. Any guard
rail target (G10) that drops by more than the guard tolerance disqualifies the variant. One seed has no spread and no
paired bootstrap, so this ranks variants for the five-seed comparison; it never decides adoption
(scripts/compare_scorecards.py does).

    python scripts/screen_scorecards.py --baseline SC/sc_seqcat_s0_v22 SC/sc_seqL256cat_s0_v22 SC/...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from aquilacl import scorecard as sc

from compare_scorecards import _num, check_same, load_cards


def screen(v: dict, b: dict) -> dict:
    rows = {}
    for r in sc.ROWS:
        if r not in v["rows"] or r not in b["rows"] or not (v["rows"][r]["kind"] == b["rows"][r]["kind"] == "S"):
            continue
        ent = b["rows"][r]
        sign = 1.0 if ent["better"] == "up" else -1.0
        d = sign * (_num(v["rows"][r]["model"]) - _num(ent["model"]))
        mine = ent["min_effect"]
        rows[r] = {"diff_better": d, "min_effect": mine,
                   "count": int(np.isfinite(d) and d >= mine) - int(np.isfinite(d) and d <= -mine)}
    guard = {}
    for t in sc.G10_TARGETS:
        a = _num((v["rows"].get("G10", {}).get("model") or {}).get(t))
        c = _num((b["rows"].get("G10", {}).get("model") or {}).get(t))
        guard[t] = a - c
    drops = [t for t, d in guard.items() if not np.isfinite(d) or d < -sc.GUARD_TOL]
    return {"rows": rows, "guard_diff": guard, "disqualified": drops,
            "score": None if drops else sum(x["count"] for x in rows.values())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("variants", type=Path, nargs="+")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    b = load_cards([a.baseline])[0]
    vs = load_cards(a.variants)
    check_same([b, *vs])
    res = {}
    for v in vs:
        res[v["run"]] = s = screen(v, b)
        rows = "  ".join(f"{r} {x['diff_better']:+.3f}{'+' if x['count'] > 0 else '-' if x['count'] < 0 else ''}"
                         for r, x in s["rows"].items())
        g = "  ".join(f"{t} {d:+.3f}" for t, d in s["guard_diff"].items())
        print(f"{Path(v['run']).name}: score {s['score'] if s['score'] is not None else 'DISQUALIFIED ' + str(s['disqualified'])}"
              f"\n  {rows}\n  guards {g}")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
