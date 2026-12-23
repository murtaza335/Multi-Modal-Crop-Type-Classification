"""Exercise recovery with real CPU fits and isolated output folders."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from crop import runs

SPEC = runs.RunSpec("Rabi", "lightgbm", tuned=True, n_configs=2, tune_fraction=0.25)


@pytest.fixture
def sample(tmp_path, monkeypatch):
    # Small independent districts for testing without the private handoff data.
    rng = np.random.default_rng(42)
    n = 600
    cols = runs.feature_sets.columns("Rabi", "fused", "series")
    table = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)
    districts = np.arange(n) // 30
    table = table.assign(
        point_id=np.arange(n).astype(str),
        district=districts,
        province="P",
        label=np.where(table.iloc[:, 0] > 0, "A", "B"),
    )
    labels = tmp_path / "labels.parquet"
    pd.DataFrame({"season": ["Rabi"] * 43834}).to_parquet(labels)
    monkeypatch.setattr(runs, "LABELS", labels)
    return table, pd.DataFrame({"district_fold": districts % 5})


def interrupt(monkeypatch, folder, sample, piece):
    save = runs._save_piece

    def stop_after(path, data):
        save(path, data)
        if path.stem == piece:
            raise InterruptedError(piece)

    with monkeypatch.context() as patch:
        patch.setattr(runs, "_save_piece", stop_after)
        with pytest.raises(InterruptedError, match=piece):
            runs.execute(SPEC, dev=True, table_and_folds=sample, out=folder)
    assert not (folder / "config.json").exists()


def compare_resume(tmp_path, monkeypatch, sample):
    # Only freeze the runner's clock so fit_seconds is comparable across independent fits.
    monkeypatch.setattr(runs, "time", SimpleNamespace(time=lambda: 1.0))
    full = runs.execute(SPEC, dev=True, table_and_folds=sample, out=tmp_path / "full")
    out = tmp_path / "resume"
    out.mkdir()
    (out / "config.json").write_text("{}")
    interrupt(monkeypatch, out, sample, "fold2")
    runs.execute(SPEC, dev=True, table_and_folds=sample, out=out)
    assert json.loads((out / "config.json").read_text())["resumed_folds"] == [0, 1, 2]
    assert not (out / ".partial").exists()
    for name in ("folds.csv", "per_class.csv", "tuning.csv", "confusion.csv"):
        assert (full / name).read_bytes() == (out / name).read_bytes()
    pd.testing.assert_frame_equal(
        pd.read_parquet(full / "predictions.parquet"),
        pd.read_parquet(out / "predictions.parquet"),
        check_exact=True,
    )


def test_resume(tmp_path, monkeypatch, sample):
    compare_resume(tmp_path, monkeypatch, sample)


def test_resume_dev(tmp_path, monkeypatch):
    if not (runs.PROCESSED / "dev_Rabi.parquet").exists():
        pytest.skip("requires the Rabi development sample")
    compare_resume(tmp_path, monkeypatch, runs.load_table("Rabi", True))


def test_damage(tmp_path, monkeypatch, sample, capsys):
    interrupt(monkeypatch, tmp_path, sample, "fold1_tune01")
    partial = tmp_path / ".partial"
    (partial / "fold0.json").write_bytes(b"truncated")
    (partial / "fold1_tune01.json").write_bytes(b"{}")
    runs.execute(SPEC, dev=True, table_and_folds=sample, out=tmp_path)
    log = capsys.readouterr().out
    assert "fold0_tune00 resumed from checkpoint" in log
    assert "fold1_tune00 resumed from checkpoint" in log
    assert "fold1_tune01 resumed" not in log
    assert json.loads((tmp_path / "config.json").read_text())["resumed_folds"] == []
    assert len(pd.read_csv(tmp_path / "tuning.csv")) == 10


def test_signature_change(tmp_path, monkeypatch, sample, capsys):
    interrupt(monkeypatch, tmp_path, sample, "fold0")
    runs.execute(replace(SPEC, n_configs=1), dev=True, table_and_folds=sample, out=tmp_path)
    assert "resumed from checkpoint" not in capsys.readouterr().out
    assert len(pd.read_csv(tmp_path / "tuning.csv")) == 5
