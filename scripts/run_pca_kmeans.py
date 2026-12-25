#!/usr/bin/env python3
from pathlib import Path
from threadpoolctl import threadpool_limits

from curve_runtime import cli_base, manifest_names, output_allowed, sha256, sizes
from panel_methods import run_loading


def main():
    parser = cli_base('Train-only pca_loading_kmeans')
    parser.add_argument('--panel', required=True, type=Path)
    parser.add_argument('--min-cross-section', type=int, default=20)
    parser.add_argument('--target-variance', type=float, default=0.90)
    parser.add_argument('--n-clusters', type=int, action='append')
    args = parser.parse_args()
    if not args.manifest:
        parser.error('--manifest is required')
    try:
        with threadpool_limits(limits=1):
            output_allowed(args.output_dir)
            names = manifest_names(args.manifest)
            hashes = {str(p.resolve()): sha256(p) for p in (args.panel, args.manifest)}
            run_loading(args, names, sizes(args.n_clusters, len(names), (64, 96, 128, 160)), hashes)
    except (ValueError, OSError, ImportError, KeyError) as exc:
        parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__':
    main()
