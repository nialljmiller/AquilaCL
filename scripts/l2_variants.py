"""Derived level-2 designs and controls built from a trained seq run (no training).

concat:  [parent h / s_p, contextual h / s_c] as its own design. s_p and s_c are the mean row norms of each block
         over the training birds, so both blocks weigh the same in distance-based rows. Writes embeddings and a
         design.json {level 2, parent_run, l2_run, concat: [s_p, s_c]}; the scorecard re-runs the level-2 model of
         l2_run for the rows that change the input (G6, G9b, G7) and concatenates in the same way. A seq run with
         h_notime (time or env inputs) also gets h_notime = [parent h / s_p, contextual h_notime / s_c]. CPU only.
shuffle: the parent h stream with windows permuted at random within each (bird, local day, window format) group,
         run through the level-2 model, and returned to the original rows. Order inside the day is destroyed;
         the day's content, the format and time structure and each window's own h are kept.
blank:   every parent h replaced by the bird's mean parent h, run through the level-2 model. Only the format and
         time structure remains, which measures how much of a row comes from recording structure alone.
shuffle and blank are controls (design.json "control"), level 1 without a checkpoint, for --rows G2 G3 only.

    python scripts/l2_variants.py concat  --seq-run runs/sc_seq_s0 --windows W --split S --out runs/sc_seqcat_s0
    python scripts/l2_variants.py shuffle --seq-run runs/sc_seq_s0 --windows W --out runs/sc_seq_s0_shuf --device cuda
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from aquilacl import seq


def within_group_perm(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Index p with p[i] in the same group as i, a random permutation inside each group."""
    p = np.arange(len(groups))
    _, inv = np.unique(groups, return_inverse=True)
    for g in np.unique(inv):
        ix = np.flatnonzero(inv == g)
        p[ix] = rng.permutation(ix)
    return p


def control_input(kind: str, h: np.ndarray, m: pd.DataFrame, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(input h, perm): the control's input stream and the permutation applied (identity for blank)."""
    if kind == "blank":
        return np.repeat(h.astype(np.float32).mean(0, keepdims=True), len(h), 0), np.arange(len(h))
    ts = pd.to_datetime(m["t_start"]).reset_index(drop=True)
    day = seq.local_days(ts, m["local_solar_hour"].to_numpy(float))[0]
    fmt = seq.window_format(m["sensitivity_k"].to_numpy(), m["acc_samples"].to_numpy())
    p = within_group_perm(np.asarray(day, np.int64) * 4 + fmt, rng)
    return h[p], p


def load(parent: Path, windows: Path) -> tuple[dict, dict]:
    H, M = {}, {}
    for f in sorted((parent / "embeddings").glob("*.npz")):
        m = pd.read_parquet(windows / f.stem / "meta.parquet", columns=seq.META_COLS)
        if len(m):
            H[f.stem], M[f.stem] = np.load(f)["h"], m
    return H, M


def new_dir(out: Path, seq_run: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: refusing")
    (out / "embeddings").mkdir(parents=True, exist_ok=True)
    for f in ("holdout.json", "locked.json", "orientation.json", "orientation.csv"):  # h stays in the parent's frame
        if (seq_run / f).exists():
            shutil.copy(seq_run / f, out / f)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["concat", "shuffle", "blank"])
    ap.add_argument("--seq-run", type=Path, required=True)
    ap.add_argument("--windows", type=Path, required=True)
    ap.add_argument("--split", type=Path, help="split.json (concat: scales from its training birds)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    seq_run = a.seq_run.resolve()
    d = json.loads((seq_run / "design.json").read_text())
    parent = Path(d["parent_run"])
    parent = parent if parent.is_absolute() else seq_run.parent / parent
    if a.kind == "concat":
        if a.split is None:
            raise SystemExit("concat needs --split")
        train = set(json.loads(a.split.read_text())["train"])
        birds = sorted(f.stem for f in (seq_run / "embeddings").glob("*.npz"))
        P = {b: np.load(parent / "embeddings" / f"{b}.npz")["h"].astype(np.float32) for b in birds}
        E = {b: np.load(seq_run / "embeddings" / f"{b}.npz") for b in birds}
        C = {b: E[b]["h"].astype(np.float32) for b in birds}
        tr = [b for b in birds if b in train]
        sp = float(np.mean(np.concatenate([np.linalg.norm(P[b], axis=1) for b in tr])))
        sc_ = float(np.mean(np.concatenate([np.linalg.norm(C[b], axis=1) for b in tr])))
        new_dir(a.out, seq_run)
        for b in birds:
            if len(P[b]) != len(C[b]):
                raise SystemExit(f"{b}: parent and level-2 rows differ")
            extra = {}
            if "h_notime" in E[b].files:  # side-input-free path of a time or env design
                extra["h_notime"] = np.hstack([P[b] / sp, E[b]["h_notime"].astype(np.float32) / sc_]).astype(np.float16)
            np.savez(a.out / "embeddings" / f"{b}.npz", row=np.arange(len(P[b])),
                     h=np.hstack([P[b] / sp, C[b] / sc_]).astype(np.float16), **extra)
        design = {**d, "level": 2, "parent_run": str(parent), "l2_run": str(seq_run), "concat": [sp, sc_]}
    else:
        H, M = load(parent, a.windows)
        rng = np.random.default_rng([a.seed, 7])
        X, perm = {}, {}
        for b in sorted(H):
            X[b], perm[b] = control_input(a.kind, H[b], M[b], rng)
        res = seq.contextual_embed(seq_run, X, M, a.device)
        new_dir(a.out, seq_run)
        for b, r in res.items():
            back = np.empty_like(r)
            back[perm[b]] = r  # output at position i belongs to input window perm[i]
            np.savez(a.out / "embeddings" / f"{b}.npz", row=np.arange(len(back)), h=back.astype(np.float16))
        design = {"uses_time": False, "uses_env": False, "level": 1, "parent_run": None,
                  "control": a.kind, "seed": a.seed, "from": str(seq_run)}
    (a.out / "design.json").write_text(json.dumps(design, indent=1))
    print(f"{a.kind}: wrote {a.out}")


if __name__ == "__main__":
    main()
