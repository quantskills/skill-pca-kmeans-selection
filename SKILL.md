---
name: skill-pca-kmeans-selection
description: Select original representative factors by clustering a train-only PCA embedding with K-Means. Use when
  an agent needs PCA-based dimensionality reduction followed by centroid clustering for factor redundancy control.
  Do not return synthetic principal components as selected factors or use OOS data to choose the embedding dimension.
quantSkills:
  schema_version: 2.0.0
  organization: quantskills
  organization_url: https://github.com/quantskills
  repository: skill-pca-kmeans-selection
  repository_url: https://github.com/quantskills/skill-pca-kmeans-selection
  project_type: skill
  license: GPL-3.0-only
  maintainer: X-Tech-group
  collection: factor-research
  catalog:
    category: '02'
    subcategory: 02.factor-selection
  workflow:
    primary_stage: factor-screening
    workflow_stages:
    - factor-screening
    - evaluation
  tags:
  - factor-selection
  - pca
  - kmeans
  - representative-factor
  requires: []
  summary_zh: 使用训练期 PCA loading embedding 和 KMeans 选择真实原始代表因子的技能。
  summary_en: Train-only PCA loading embedding and KMeans selection of original factor representatives.
  status: active
  validation_level: runnable
  maintainer_type: community
  platforms:
  - cursor
  - claude-code
  - codex
  - hermes
  - openclaw
  interface:
    mode: hybrid
    envelope:
      name: quantskills-envelope
      version: 1.0.0
    inputs: []
    outputs:
    - profile: ranked-factor-set
      version: 1.0.0
    adapters: []
---
# PCA K-Means Factor Selection

Select original representative factors by clustering a train-only PCA embedding with K-Means.

## Use This Skill When

- Use when an agent needs PCA-based dimensionality reduction followed by centroid clustering for factor redundancy control.
- Do not return synthetic principal components as selected factors or use OOS data to choose the embedding dimension.
- Treat all outputs as quantitative research artifacts, not investment advice or production approval.

## Inputs

- A wide CSV or Parquet Train panel with `date`, `ticker`, and every frozen manifest factor as a column.
- A required JSON manifest with stable factor IDs.
- Explicit Train boundaries, target explained variance, cluster counts, minimum cross-section, seed, and an empty output directory.

Read `references/protocol.md` before preparing inputs or interpreting outputs. Read
`references/algorithm.md` when auditing daily correlations, PCA loadings, or representative mapping.

## Method Decisions

- Build an equal-date-weighted daily cross-section correlation matrix with ddof=0 z-scoring on complete rows.
- Keep the fewest components reaching the frozen target variance, embed each factor as eigenvector times sqrt(eigenvalue), and select the original factor nearest each K-Means centroid.

## Workflow

1. Validate the factor panel, candidate manifest, keys, finite values, and non-overlapping time boundaries.
2. Freeze candidate identifiers, parameters, preprocessing, seed, and failure policy before computation.
3. Fit preprocessing, similarities, distances, embeddings, or graphs on Train only.
4. Run the declared method and record convergence, outliers, exclusions, and assignments.
5. Select real candidate representatives with a deterministic score and tie-break.
6. Freeze the ranked factor set before any OOS access.
7. Use Valid only for a predeclared comparison; keep OOS diagnostic and non-confirmatory.

## Output Contract

- Emit a QuantSkills `quantskills-envelope` with profile `ranked-factor-set` version `1.0.0`.
- Preserve a resolved configuration, candidate outcomes, method diagnostics, date boundaries, seed, and input/output SHA256 receipts.
- Never silently drop failed factors, non-finite distances, outliers, disconnected nodes, or non-converged runs.

## Research Invariants

- Train may determine preprocessing, structure, clustering, and representatives.
- Valid may be used only by a comparison or selection rule declared before it is read.
- OOS data must not influence construction, tuning, selection, stopping, or method choice.
- Every selected representative must be a traceable member of the original candidate pool.
- Record data provenance, assumptions, limitations, and all deviations from the declared protocol.

## Research Disclosure

- Data source: use only public data, user-provided local data, or material the user has the right to use; record provenance.
- Assumptions: document time semantics, universe construction, factor direction, missing-value handling, and label availability.
- Parameters: persist every threshold, seed, split boundary, preprocessing option, and method setting.
- Limitations: disclose sample dependence, instability, approximation, missingness, and any untested operating regime.
- Risk boundary: outputs are research evidence only and are not investment advice, promised returns, or production approval.

## Runnable Implementation

Install dependencies with `python -m pip install -r requirements.txt` and run:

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

The CLI writes `ranked_factor_set.json` using the registered `ranked-factor-set` 1.0.0 profile together with method-specific audit artifacts. Generate synthetic smoke inputs from `examples/` and run `python -m pytest -q` before release.

## Optional qsh-form

```json qsh-form
{"version": 1, "task": {"placeholder": "Describe the PCA K-Means Factor Selection research task and attach the required local inputs", "required": true}, "fields": [], "prompt_template": "Handle this task: {{task}}. Attachments: {{#attachments}}"}
```

## References

- `references/algorithm.md`: daily correlation, PCA loading embedding, centroid mapping, complexity, and implementation map.
- `references/protocol.md`: input, temporal, output, and validation contract.
- `references/source_boundary.md`: source, licensing, privacy, and research boundaries.
