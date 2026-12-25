"""Train-only cross-sectional panel processing, PCA loadings and bulk curve runs."""
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from curve_runtime import (Result, dates, emit, load_curves, output_allowed, read_table,
                           train_slice)


def panel_days(path, names, args, require_returns=False):
    frame = read_table(path)
    required = {'date', 'ticker'}
    if require_returns:
        required.update(('forward_return', 'return_end_date'))
    if set(names) & {'date', 'ticker', 'forward_return', 'return_end_date'}:
        raise ValueError('Factor IDs collide with reserved panel columns')
    missing = (required | set(names)) - set(frame)
    if missing:
        raise ValueError(f'Panel is missing columns: {sorted(missing)}')
    frame = train_slice(frame, args.train_start, args.train_end)
    if frame['ticker'].isna().any() or frame['ticker'].astype(str).str.strip().eq('').any():
        raise ValueError('Ticker must be nonempty')
    if frame.duplicated(['date', 'ticker']).any():
        raise ValueError('Duplicate (date, ticker) keys in Train')
    for date, day in frame.sort_values(['date', 'ticker']).groupby('date', sort=True):
        yield (date, day[names].apply(pd.to_numeric, errors='coerce').to_numpy(float), day)


def pca_loadings(path, names, args):
    p = len(names)
    if p < 2 or args.min_cross_section < 2:
        raise ValueError('PCA requires at least two factors and min-cross-section >= 2')
    if not np.isfinite(args.target_variance) or not 0 < args.target_variance <= 1:
        raise ValueError('target-variance must be finite and in (0, 1]')
    corr = np.zeros((p, p))
    daily = []
    for date, x, _ in panel_days(path, names, args):
        complete = x[np.isfinite(x).all(axis=1)]
        reason = ''
        if len(complete) < args.min_cross_section:
            reason = 'insufficient_complete_cross_section'
        else:
            centered = complete - complete.mean(axis=0)
            std = centered.std(axis=0, ddof=0)
            if (std <= 1e-12).any():
                reason = 'constant_factor_on_complete_cross_section'
            else:
                z = centered / std
                corr += z.T @ z / len(z)
        daily.append(dict(date=str(date.date()), stocks=len(x), complete_stocks=len(complete), reason=reason))
    accepted = sum(not row['reason'] for row in daily)
    if not accepted:
        raise ValueError('No eligible daily cross-section: check missing and constant factors')
    corr /= accepted
    if not np.isfinite(corr).all():
        raise ValueError('Mean daily correlation contains nonfinite values')
    if not np.allclose(corr, corr.T, atol=1e-12, rtol=0):
        raise ValueError('Mean daily correlation must be symmetric')
    if not np.allclose(np.diag(corr), 1.0, atol=1e-10, rtol=0):
        raise ValueError('Mean daily correlation diagonal must be one')
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    eigenvalues, eigenvectors = eigenvalues[::-1].copy(), eigenvectors[:, ::-1].copy()
    if eigenvalues.min() < -1e-8:
        raise ValueError('Mean daily correlation is not positive semidefinite')
    eigenvalues = eigenvalues.clip(0)
    if eigenvalues.sum() <= 1e-12:
        raise ValueError('Mean daily correlation has no positive eigenvalue mass')
    signs = np.sign(eigenvectors[np.abs(eigenvectors).argmax(axis=0), np.arange(p)])
    eigenvectors *= signs
    cumulative = np.cumsum(eigenvalues) / eigenvalues.sum()
    components = int(np.searchsorted(cumulative, args.target_variance)) + 1
    embedding = eigenvectors[:, :components] * np.sqrt(eigenvalues[:components])
    return embedding, dict(daily_correlation=corr, eigenvalues=eigenvalues, eigenvectors=eigenvectors,
                           cumulative_explained_variance=cumulative), pd.DataFrame(daily), accepted


def run_loading(args, names, ks, hashes):
    x, arrays, daily, accepted = pca_loadings(args.panel, names, args)
    audit = dict(input_factor_count=len(names), train_days_observed=len(daily), eligible_days=accepted,
                 min_cross_section=args.min_cross_section, missing_policy='common finite stocks within each day',
                 degenerate_day_policy='audit and skip date; never remove a manifest factor')
    for k in ks:
        model = KMeans(n_clusters=k, n_init=20, max_iter=500, algorithm='lloyd', random_state=args.random_state).fit(x)
        labels = model.labels_
        nearest = {}
        for c in np.unique(labels):
            indices = np.flatnonzero(labels == c)
            nearest[int(c)] = int(indices[np.linalg.norm(x[indices] - model.cluster_centers_[c], axis=1).argmin()])
        result = Result(labels, dict(target_variance=args.target_variance, actual_components=x.shape[1],
                                     achieved_variance=float(arrays['cumulative_explained_variance'][x.shape[1] - 1]),
                                     row_normalization=False,
                                     eigen_loading='eigenvector * sqrt(eigenvalue)', date_weight='equal', ddof=0,
                                     n_init=20, max_iter=500, algorithm='lloyd'), embedding=x, forced=nearest,
                        rule='nearest member to K-Means centroid; ties by factor ID',
                        arrays=dict(arrays, cluster_centers=model.cluster_centers_))
        out = args.output_dir / f'k_{k}' if len(ks) > 1 else args.output_dir
        emit(out, 'pca_loading_kmeans', args, names, np.zeros(len(names)), audit, result, k, hashes,
             aliases=True, extras={'daily_cross_section_audit': daily})


def build_panel_curves(path, names, args):
    if args.min_cross_section < 2:
        raise ValueError('min-cross-section must be at least 2')
    n = len(names)
    records, by_date = [], []
    stock_count = 0
    finite_total = np.zeros(n, dtype=int)
    seen_dates = np.zeros(n, dtype=int)
    min_valid = np.full(n, np.iinfo(np.int64).max)
    for date, x, day in panel_days(path, names, args, require_returns=True):
        stock_count += len(x)
        valid = np.isfinite(x)
        counts = valid.sum(axis=0)
        finite_total += counts
        seen_dates += counts > 0
        min_valid = np.minimum(min_valid, counts)
        end_dates = dates(day['return_end_date'])
        returns = pd.to_numeric(day['forward_return'], errors='coerce').to_numpy(float)
        finite_return = np.isfinite(returns)
        if (finite_return & (end_dates.isna() | (end_dates <= date)).to_numpy()).any():
            raise ValueError(f'Missing or invalid forward-return end date on {date.date()}')
        eligible = (end_dates.notna() & (end_dates > date) & (end_dates <= pd.Timestamp(args.train_end))).to_numpy()
        mature = finite_return & eligible
        usable_pairs = valid & mature[:, None]
        complete_counts = usable_pairs.sum(axis=0)
        for j, name in enumerate(names):
            by_date.append(dict(date=str(date.date()), factor=name, panel_stocks=len(x), finite_factor_stocks=int(counts[j]),
                                missing_factor_fraction=float(1 - counts[j] / len(x)), mature_return_stocks=int(mature.sum()),
                                usable_pairs=int(complete_counts[j])))
        if not mature.any():
            continue
        for j, name in enumerate(names):
            record = dict(date=date, factor=name, ic=np.nan, layer_spread=np.nan)
            use = usable_pairs[:, j]
            if complete_counts[j] >= max(10, args.min_cross_section):
                a, b = x[use, j], returns[use]
                if a.std() > 1e-12 and b.std() > 1e-12:
                    record['ic'] = np.corrcoef(a, b)[0, 1]
                    ordered_returns = b[np.argsort(a, kind='stable')]
                    layers = [chunk.mean() for chunk in np.array_split(ordered_returns, 10)]
                    record.update({f'layer_{i+1}': v for i, v in enumerate(layers)})
                    record['layer_spread'] = layers[-1] - layers[0]
            records.append(record)
    if not records:
        raise ValueError('No available forward returns whose horizon ends within Train')
    curves = pd.DataFrame(records)
    daily = pd.DataFrame(by_date)
    factor = pd.DataFrame(dict(factor=names, panel_rows=stock_count, finite_rows=finite_total,
                               missing_fraction=1 - finite_total / stock_count, observed_dates=seen_dates,
                               date_coverage=seen_dates / daily['date'].nunique(), min_daily_finite_stocks=min_valid))
    factor['high_missing'] = factor['missing_fraction'] >= args.high_missing_fraction
    return curves, {'daily_panel_audit': daily, 'factor_panel_audit': factor}


def run_large(args, names, hashes):
    from hierarchical_methods import LARGE_METHODS, CurveMethods
    from curve_runtime import sizes

    started = perf_counter()
    output_allowed(args.output_dir)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('Large pool run requires an empty output directory')
    if not 0 < args.high_missing_fraction <= 1:
        raise ValueError('high-missing-fraction must be in (0, 1]')
    if args.panel:
        frame, extras = build_panel_curves(args.panel, names, args)
        day_policy = ('mature labels only; Pearson IC; decile means from sorted factor values; '
                      'ties by ticker; no raw panel imputation')
    else:
        frame, extras = read_table(args.curves), {}
        day_policy = 'precomputed curves from user; upstream stock coverage not available'
    try:
        data = load_curves(frame, args.train_start, args.train_end, names, args.impute_missing,
                           args.high_missing_fraction)
    except ValueError as exc:
        # Preserve raw Train audit even when no curves survive quality checks.
        if extras:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            for name, table in extras.items():
                table.to_csv(args.output_dir / f'{name}.csv', index=False)
        raise exc
    data.audit['source_policy'] = day_policy
    data.audit['high_missing_fraction'] = args.high_missing_fraction
    rejected = [row for row in data.audit['factor_audit'] if row['reason']]
    if rejected and not args.allow_exclusions:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(data.audit['factor_audit']).to_csv(args.output_dir / 'factor_curve_audit.csv', index=False)
        for name, table in extras.items():
            table.to_csv(args.output_dir / f'{name}.csv', index=False)
        raise ValueError(f'{len(rejected)} factors failed the Train audit; see output, or explicitly --allow-exclusions')
    extras['factor_curve_audit'] = pd.DataFrame(data.audit['factor_audit'])
    data.audit['allow_exclusions'] = args.allow_exclusions
    prep = perf_counter() - started
    engine = CurveMethods(data, args)
    ks = sizes(args.n_clusters, len(data.names))
    methods = args.method or LARGE_METHODS
    if len(set(methods)) != len(methods):
        raise ValueError('Repeated large-pool method')
    for method in methods:
        for k in ks:
            started = perf_counter()
            result = engine.fit(method, k)
            meta = dict(data.audit, resources=dict(preprocess_seconds=prep, fit_seconds=perf_counter() - started,
                                                   curve_array_bytes=data.values.nbytes,
                                                   dense_pairwise_bytes=len(data.names)**2 * 8,
                                                   numerical_library_threads=1))
            emit(args.output_dir / method / f'k_{k}', method, args, data.names, data.scores, meta,
                 result, k, hashes, extras=extras)
