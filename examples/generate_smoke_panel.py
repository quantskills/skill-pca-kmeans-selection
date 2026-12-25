#!/usr/bin/env python3
"""Generate a deterministic stock/factor panel for PCA loading smoke tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    dates = pd.date_range("2022-12-20", periods=12, freq="D")
    tickers = ["A", "B", "C", "D"]
    factors = ["f1", "f2", "f3", "f4", "f5", "f6"]
    base = {name: rng.normal(size=len(dates)) for name in factors}
    rows = []
    for day, date in enumerate(dates):
        for ticker in tickers:
            row = {"date": date.date().isoformat(), "ticker": ticker}
            for name in factors:
                row[name] = float(base[name][day] + rng.normal(scale=0.3))
            rows.append(row)
    pd.DataFrame(rows).to_csv(args.output_dir / "panel.csv", index=False)
    (args.output_dir / "manifest.json").write_text(
        json.dumps({"factors": factors}, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(args.output_dir / "panel.csv")


if __name__ == "__main__":
    main()
