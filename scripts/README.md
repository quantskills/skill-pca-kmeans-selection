# Scripts

Install dependencies with `python -m pip install -r requirements.txt`. Run `run_pca_kmeans.py` from the repository root:

```bash
python scripts/run_pca_kmeans.py \
  --panel /path/to/train_panel.parquet \
  --manifest /path/to/factors.json \
  --n-clusters 20 \
  --min-cross-section 20 \
  --target-variance 0.90 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31
```

The command writes a registered ranked factor set, assignments, metadata and receipts. Daily correlation, eigenvalues/vectors, cumulative variance, loading embedding and cluster centers are saved; skipped dates remain in the cross-section audit. Outputs belong outside the repository or under an ignored directory.
