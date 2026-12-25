from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_pca_kmeans.py"


def prepare(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    subprocess.run(
        [sys.executable, str(ROOT / "examples/generate_smoke_panel.py"), "--output-dir", str(data)],
        check=True,
        text=True,
        capture_output=True,
    )
    return data


def run_cli(tmp_path: Path, output_name: str, *extra_args: str) -> Path:
    data = prepare(tmp_path)
    output = tmp_path / output_name
    command = [
        sys.executable,
        str(SCRIPT),
        "--panel",
        str(data / "panel.csv"),
        "--manifest",
        str(data / "manifest.json"),
        "--output-dir",
        str(output),
        "--train-start",
        "2022-12-20",
        "--train-end",
        "2023-01-12",
        "--n-clusters",
        "2",
        "--min-cross-section",
        "3",
        "--random-state",
        "7",
        *extra_args,
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    return output


def test_smoke_is_deterministic_and_emits_ranked_envelope(tmp_path: Path) -> None:
    first = run_cli(tmp_path / "first", "out")
    second = run_cli(tmp_path / "second", "out")
    first_output = first / "."
    second_output = second / "."
    envelope_a = json.loads((first_output / "ranked_factor_set.json").read_text(encoding="utf-8"))
    envelope_b = json.loads((second_output / "ranked_factor_set.json").read_text(encoding="utf-8"))
    assert envelope_a["$contract"]["profile"] == "ranked-factor-set"
    stable_a = [
        {key: value for key, value in record.items() if key != "lineage"}
        for record in envelope_a["payload"]["records"]
    ]
    stable_b = [
        {key: value for key, value in record.items() if key != "lineage"}
        for record in envelope_b["payload"]["records"]
    ]
    assert stable_a == stable_b
    assignments_a = pd.read_csv(first_output / "cluster_assignments.csv")
    assignments_b = pd.read_csv(second_output / "cluster_assignments.csv")
    pd.testing.assert_frame_equal(assignments_a, assignments_b)
    assert assignments_a["representative"].sum() == 2
    order = json.loads((first_output / "factor_order.json").read_text(encoding="utf-8"))
    corr = np.load(first_output / "daily_correlation.npy", allow_pickle=False)
    eigenvalues = np.load(first_output / "eigenvalues.npy", allow_pickle=False)
    cumulative = np.load(first_output / "cumulative_explained_variance.npy", allow_pickle=False)
    embedding = np.load(first_output / "train_embedding.npy", allow_pickle=False)
    centers = np.load(first_output / "cluster_centers.npy", allow_pickle=False)
    assert corr.shape == (len(order), len(order))
    assert np.isfinite(corr).all()
    assert np.allclose(corr, corr.T)
    assert np.allclose(np.diag(corr), 1.0)
    assert (eigenvalues >= -1e-12).all()
    assert np.all(np.diff(cumulative) >= -1e-12)
    assert np.isclose(cumulative[-1], 1.0)
    metadata = json.loads((first_output / "method_metadata.json").read_text(encoding="utf-8"))
    params = metadata["parameters"]
    assert params["target_variance"] == 0.9
    assert params["achieved_variance"] >= 0.9
    by_factor = assignments_a.set_index("factor").loc[order]
    for cluster in sorted(by_factor["cluster"].unique()):
        members = np.flatnonzero(by_factor["cluster"].to_numpy() == cluster)
        nearest = members[np.linalg.norm(embedding[members] - centers[cluster], axis=1).argmin()]
        assert by_factor.iloc[nearest]["representative"]


def test_invalid_target_variance_and_duplicate_keys_fail(tmp_path: Path) -> None:
    data = prepare(tmp_path)
    common = [
        sys.executable, str(SCRIPT), "--panel", str(data / "panel.csv"),
        "--manifest", str(data / "manifest.json"), "--train-start", "2022-12-20",
        "--train-end", "2023-01-12", "--n-clusters", "2", "--min-cross-section", "3",
    ]
    invalid = subprocess.run(
        common + ["--output-dir", str(tmp_path / "invalid"), "--target-variance", "1.1"],
        text=True, capture_output=True)
    assert invalid.returncode == 2
    assert "target-variance must be finite and in (0, 1]" in invalid.stderr
    panel = pd.read_csv(data / "panel.csv")
    duplicate = pd.concat([panel, panel.iloc[[0]]], ignore_index=True)
    duplicate.to_csv(data / "duplicate.csv", index=False)
    repeated = subprocess.run([
        sys.executable, str(SCRIPT), "--panel", str(data / "duplicate.csv"),
        "--manifest", str(data / "manifest.json"), "--output-dir", str(tmp_path / "duplicate"),
        "--train-start", "2022-12-20", "--train-end", "2023-01-12",
        "--n-clusters", "2", "--min-cross-section", "3",
    ], text=True, capture_output=True)
    assert repeated.returncode == 2
    assert "Duplicate (date, ticker) keys" in repeated.stderr
