# PCA K-Means Factor Selection

[Simplified Chinese](README.md) | English

`skill-pca-kmeans-selection` builds an equal-date-weighted Train cross-sectional factor correlation matrix, represents original factors with a PCA loading embedding, clusters that embedding with K-Means, and retains the real factor nearest each centroid.

## Scope

- Use with a stock-level wide factor panel when redundancy should follow cross-sectional correlation structure.
- Correlation, PCA dimension, embedding, K-Means, and representatives are Train-only.
- Principal components and centroids remain diagnostics, never selected factors.
- The method models factor covariance structure and does not prove OOS efficacy.

## Pipeline

```mermaid
flowchart LR
 A[Frozen manifest] --> B[Train stock panel]
 B --> C[Daily complete-row audit]
 C --> D[Daily ddof=0 scaling]
 D --> E[Equal-date mean correlation]
 E --> F[Symmetric PSD eigendecomposition]
 F --> G[Target-variance loading embedding]
 G --> H[Seeded K-Means]
 H --> I[Nearest real factor]
 I --> J[Ranked set and receipts]
```

## Input and daily correlation

The CSV/Parquet panel requires `date`, `ticker`, and every factor named by a required JSON manifest. Keys must be unique and tickers nonempty. For each Train date, retain stocks with all factor values finite. Dates with too few complete stocks or a constant factor are audited and skipped.

```text
Z[t,s,j] = (X[t,s,j] - mean_s X[t,s,j]) / std_s(X[t,s,j], ddof=0)
R_t = Z_t^T Z_t / n_t
R = equal-date mean of eligible R_t
```

The final correlation must be finite, symmetric, unit-diagonal, and numerically positive semidefinite.

## PCA loading embedding

Keep the smallest D reaching frozen target variance:

```text
sum_{k<=D} lambda_k / sum_k lambda_k >= target_variance
embedding[j,k] = eigenvector[j,k] * sqrt(lambda_k)
```

Signs are fixed by making each component's largest absolute loading positive. K-Means uses Lloyd, `n_init=20`, `max_iter=500`, and the declared seed. Each representative is the original factor nearest its cluster centroid.

## Parameters and artifacts

Key parameters are panel, manifest, repeatable K, minimum cross-section, target variance in `(0,1]`, seed, Train bounds, and output directory.

Artifacts include `ranked_factor_set.json`, `cluster_assignments.csv`, `daily_correlation.npy`, `eigenvalues.npy`, `eigenvectors.npy`, `cumulative_explained_variance.npy`, `train_embedding.npy`, `cluster_centers.npy`, `daily_cross_section_audit.csv`, metadata, receipts, and factor order.

## Failure policy, complexity, and limitations

Missing/duplicate manifest entries, missing columns, duplicate keys, empty tickers, invalid target variance, no eligible dates, invalid correlation geometry, invalid K, and unsafe output paths are hard failures. Correlation costs approximately `O(TSP²)`; eigendecomposition costs `O(P³)`. Complete-row filtering can materially shrink the stock sample, and equal-date weighting gives small and large eligible cross-sections equal influence.

See [algorithm details](references/algorithm.md).

## Research disclosure

Record data provenance, universe, time semantics, complete-row policy, target variance, K, seed, skipped dates, assumptions, limitations, and hashes. Outputs are for quantitative research and education only.

## Runnable implementation

```bash
python -m pip install -r requirements.txt
python scripts/run_pca_kmeans.py \
  --panel /path/to/train_panel.parquet \
  --manifest /path/to/factors.json \
  --n-clusters 20 \
  --min-cross-section 20 \
  --target-variance 0.90 \
  --output-dir /path/to/output \
  --train-start 2020-01-01 \
  --train-end 2023-12-31 \
  --random-state 7
python -m pytest -q
```

## Entrypoints and status

- `SKILL.md`: canonical instructions and QuantSkills frontmatter.
- `references/algorithm.md`: daily correlation, PCA loading, mapping, complexity.
- `references/protocol.md`: temporal, input-audit, and output contract.
- Catalog `02.factor-selection`; validation `runnable`; license `GPL-3.0-only`.

