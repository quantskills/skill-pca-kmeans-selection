# PCA loading K-Means algorithm

## 1. Train-only panel contract

The JSON manifest freezes the factor order. The panel contains one row per `(date,ticker)` and one column per manifest factor. Duplicate keys, missing columns, empty tickers, invalid dates, and fewer than two factors are hard failures. No Valid/OOS row contributes to correlations, PCA, K-Means, or representatives.

## 2. Equal-date correlation

For each Train date, retain stocks for which every manifest factor is finite. If the complete cross-section has fewer than `min_cross_section` stocks or any factor is constant, audit and skip the complete date. Otherwise standardize each factor with population standard deviation:

```text
Z[t,s,j] = (X[t,s,j] - mean_s X[t,s,j]) / std_s(X[t,s,j], ddof=0)
R_t = Z_t^T Z_t / n_t
R = mean_t R_t over eligible dates
```

Thus every eligible date has equal weight regardless of stock count. `R` must be finite, symmetric, unit-diagonal, and positive semidefinite up to numerical tolerance.

## 3. PCA loading embedding

Let eigenvalues be descending `lambda_1 >= ... >= lambda_P` with eigenvectors `v_k`. Keep the smallest `D` whose cumulative variance reaches frozen `target_variance`:

```text
sum_{k<=D} lambda_k / sum_k lambda_k >= target_variance
embedding[j,k] = v_k[j] * sqrt(lambda_k)
```

Eigenvector signs are fixed by requiring each component's largest absolute loading to be positive. This makes saved arrays deterministic without changing geometry.

## 4. K-Means and real representatives

K-Means uses Lloyd iterations, `n_init=20`, `max_iter=500`, and the declared seed. Each component cluster maps to the original factor nearest its centroid. Principal components and centroids remain diagnostics and are never emitted as selected factors.

## 5. Outputs, complexity, and limitations

Outputs preserve daily-average correlation, eigenvalues/vectors, cumulative variance, embedding, cluster centers, assignments, skipped-date audit, hashes, and ranked factor set. Panel reading is `O(TSP)`; correlation is approximately `O(TSP^2)`; eigendecomposition is `O(P^3)`. Complete-row correlation can discard many stocks when factor missingness is broad.

## 6. Implementation map

| File | Responsibility |
|---|---|
| `scripts/run_pca_kmeans.py` | CLI and frozen manifest |
| `scripts/panel_methods.py` | daily correlation, PCA embedding, K-Means, representatives |
| `scripts/curve_runtime.py` | shared output envelope and receipts |
| `tests/test_smoke.py` | determinism, spectral invariants, nearest-member mapping, failures |
