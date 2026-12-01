import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("l2v", Path(__file__).parents[1] / "scripts" / "l2_variants.py")
l2v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l2v)


def test_shuffle_stays_within_day_and_format():
    t = pd.date_range("2025-06-01 06:00", periods=300, freq="10min", tz="UTC")
    m = pd.DataFrame({"t_start": t, "sensitivity_k": np.r_[np.zeros(150, int), np.ones(150, int)],
                      "acc_samples": np.where(np.arange(300) % 3 == 0, 200, 40), "local_solar_hour": np.nan})
    h = np.arange(300, dtype=np.float32)[:, None]
    x, p = l2v.control_input("shuffle", h, m, np.random.default_rng(0))
    assert sorted(p) == list(range(300)) and (p != np.arange(300)).any()
    assert np.array_equal(x[:, 0], p)
    day = np.asarray(l2v.seq.local_days(pd.Series(t), m["local_solar_hour"].to_numpy(float))[0])
    assert len(np.unique(day)) > 1 and (day[p] == day).all()
    fmt = 2 * m["sensitivity_k"].to_numpy() + (m["acc_samples"].to_numpy() >= 190)
    assert (fmt[p] == fmt).all()
    b, _ = l2v.control_input("blank", h, m, np.random.default_rng(0))
    assert np.allclose(b, h.mean())


def test_concat_keeps_parent_frame_files(tmp_path):
    import json
    parent, seq_run, out = tmp_path / "base", tmp_path / "seq", tmp_path / "cat"
    for d in (parent, seq_run):
        (d / "embeddings").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for b in ("a", "b"):
        np.savez(parent / "embeddings" / f"{b}.npz", h=rng.normal(size=(4, 3)).astype(np.float16))
        np.savez(seq_run / "embeddings" / f"{b}.npz", h=rng.normal(size=(4, 3)).astype(np.float16))
    (seq_run / "design.json").write_text(json.dumps({"parent_run": str(parent), "level": 2}))
    (seq_run / "orientation.json").write_text("[]")
    (seq_run / "holdout.json").write_text('["b"]')
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["a"], "search": ["b"], "locked": []}))
    l2v.main(["concat", "--seq-run", str(seq_run), "--windows", str(tmp_path), "--split", str(split), "--out", str(out)])
    assert (out / "orientation.json").read_text() == "[]" and (out / "holdout.json").exists()
    assert np.load(out / "embeddings" / "a.npz")["h"].shape == (4, 6)
