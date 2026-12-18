"""Write the multi-group model's AUC-PR figures and their source data."""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from shutil import copyfile

import matplotlib
import numpy as np
import pandas as pd

from src.analysis.aggregate_allpairs_results import (
    PROTEINS,
    _load_run_manifests,
    _pair_labels,
    lower_triangle_matrix,
    plot_lower_triangle,
    write_report_info,
)
from src.utils.experiment_utils import file_sha256
from src.utils.plot_utils import annotated_heatmap, numbered_row_labels

# Keep the saved score table's keys in the order of the supplementary count table.
COLUMNS = (
    'Human H1N1', 'Human H3N2', 'Swine H1N1', 'Swine H3N2', 'Chicken H5N1',
    'Duck H1N1', 'Duck H3N2', 'Duck H5N1', 'Overall',
)
AUC_PR_CMAP = 'Blues'
AUC_PR_TICKS = (0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
SUMMARY_CSV = 'auc_pr_by_host_subtype.csv'
PAIR_LABELS = [f'{a}-{b}' for a, b in combinations(PROTEINS, 2)]
NUMBERED_PAIRS = dict(zip(PAIR_LABELS, numbered_row_labels(PAIR_LABELS)))


def overall_pair_order(summary: pd.DataFrame) -> list[str]:
    """Order Figures 6–8 by unrounded mean AUC-PR on all test pairs.

    Args:
        summary: Figure 6 scores indexed by schema pair and host–subtype combination.

    Returns:
        Schema pairs in decreasing score order, breaking exact ties by original ID.
    """
    means = summary.xs('Overall', level='host_subtype')['auc_pr_mean'].loc[PAIR_LABELS]
    return means.sort_values(ascending=False, kind='stable').index.tolist()


def pair_separator(pairs) -> int | None:
    """Find the first row of the lower block when M1 and NS1 pairs form a separate block.

    Args:
        pairs: schema pairs in display order.

    Returns:
        Zero-based row index, or None when the two groups are interleaved.
    """
    group = [bool({'M1', 'NS1'}.intersection(pair.split('-'))) for pair in pairs]
    boundaries = np.flatnonzero(np.diff(group))
    return int(boundaries[0]) + 1 if len(boundaries) == 1 else None


def read_overall_auc_pr(run_manifest: dict, labels: dict) -> tuple[pd.DataFrame, list[int]]:
    """Read the saved overall test AUC-PR values and training seeds.

    Args:
        run_manifest: training run manifest with one model directory per pair and fold.
        labels: schema pair and population labels for each manifest pair token.

    Returns:
        A table of schema pairs, folds, and AUC-PR scores, and the distinct training seeds.
    """
    rows = []
    seeds = set()
    for token, plan in run_manifest['pairs'].items():
        pair, _ = labels[token]
        for fold, fit in plan['folds'].items():
            model_dir = Path(fit['model_dir'])
            saved = json.loads((model_dir / 'metrics_summary.json').read_text())
            info = json.loads((model_dir / 'training_info.json').read_text())
            rows.append({'pair': pair, 'fold': fold, 'auc_pr': saved['test']['auc_pr']})
            seeds.add(info['seed'])
    scores = pd.DataFrame(rows)
    return scores, sorted(seeds)


def summarize_auc_pr(metrics: pd.DataFrame, overall: pd.DataFrame,
                     n_folds: int) -> pd.DataFrame:
    """Summarize AUC-PR across folds and count the test pairs in each figure cell.

    Args:
        metrics: fold scores and counts from the metadata report.
        overall: saved fold AUC-PR scores across all retained groups.
        n_folds: expected number of folds per schema pair.

    Returns:
        Mean AUC-PR, sample SD, fold count and total test-pair count for each cell.

    Raises:
        ValueError: a cell has missing, duplicate or invalid fold scores.
    """
    from src.analysis.metadata_group_report import HOST_SUBTYPE_GROUPING, fold_summary

    pooled = metrics.loc[metrics['group_by'] == HOST_SUBTYPE_GROUPING].copy()
    pooled['row'] = pooled['host'] + ' ' + pooled['hn_subtype']
    overall_counts = pooled.groupby(['pair', 'fold'], as_index=False)[['n_pos', 'n_neg']].sum()
    overall = overall.merge(overall_counts, on=['pair', 'fold'], how='outer',
                            validate='one_to_one').assign(row='Overall')
    scores = pd.concat([pooled, overall], ignore_index=True)

    pairs = [f'{a}-{b}' for a, b in combinations(PROTEINS, 2)]
    fold_ids = [str(i) for i in range(n_folds)]
    keys = ['pair', 'row', 'fold']
    expected = pd.MultiIndex.from_product([pairs, COLUMNS, fold_ids], names=keys)
    actual = pd.MultiIndex.from_frame(scores[keys])
    missing = expected.difference(actual)
    extra = actual.difference(expected)
    if not actual.is_unique or len(missing) or len(extra):
        raise ValueError(f'Expected one row per schema pair, column and fold. '
                         f'Missing examples: {missing[:3].tolist()}. '
                         f'Unexpected examples: {extra[:3].tolist()}. '
                         f'Duplicate rows: {actual.duplicated().sum()}.')
    if not np.isfinite(scores['auc_pr']).all() or not (scores[['n_pos', 'n_neg']] > 0).all().all():
        raise ValueError('Every cell needs a finite AUC-PR and both classes in every fold.')

    mean, sd, folds = fold_summary(scores, 'auc_pr')
    scores['n_test_pairs'] = scores['n_pos'] + scores['n_neg']
    counts = scores.groupby(['row', 'pair'])['n_test_pairs'].sum()
    summary = pd.DataFrame({'auc_pr_mean': mean.stack(), 'auc_pr_sd': sd.stack(),
                            'n_folds': folds.stack(), 'n_test_pairs': counts})
    order = pd.MultiIndex.from_product([pairs, COLUMNS], names=['pair', 'host_subtype'])
    summary = summary.swaplevel().reindex(order)
    return summary


def plot_auc_pr(summary: pd.DataFrame, output_path: Path) -> None:
    """Draw the pair-level AUC-PR means and SDs and a median row across pairs.

    Args:
        summary: ordered table returned by `summarize_auc_pr` or read from its CSV.
        output_path: PNG to write.

    Returns:
        None. Writes the heatmap to `output_path`.
    """
    pair_order = overall_pair_order(summary)
    mean = summary['auc_pr_mean'].unstack().reindex(index=pair_order, columns=COLUMNS)
    sd = summary['auc_pr_sd'].unstack().reindex(index=pair_order, columns=COLUMNS)
    values = mean.to_numpy()
    deviations = sd.to_numpy()
    cell_text = [[f'{value:.3f}\n± {deviation:.3f}'
                  for value, deviation in zip(row, sd_row)]
                 for row, sd_row in zip(values, deviations)]
    medians = mean.median().to_numpy()
    cell_text.append([f'{median:.3f}' for median in medians])
    values = np.vstack((values, medians))
    column_labels = [label.replace(' ', '\n') for label in COLUMNS]
    column_labels[COLUMNS.index('Overall')] = 'All test\npairs'
    row_labels = [NUMBERED_PAIRS[pair] for pair in pair_order]
    row_labels.append('Median')
    separators = {len(pair_order): 2.5}
    boundary = pair_separator(pair_order)
    if boundary is not None:
        separators[boundary] = 1.2
    annotated_heatmap(values, row_labels=row_labels, col_labels=column_labels,
                      out_png=output_path, title='Test AUC-PR by host and HN subtype',
                      ylabel='Schema pair', cbar_label='Mean test AUC-PR', cmap=AUC_PR_CMAP,
                      vmin=AUC_PR_TICKS[0], vmax=AUC_PR_TICKS[-1], cbar_ticks=AUC_PR_TICKS,
                      cell_text=cell_text, figsize=(8.1, 10.5), dpi=300,
                      cell_fontsize=7, row_fontsize=8, left_align_rows=True,
                      separator_before_column=COLUMNS.index('Overall'),
                      separator_before_row=separators)


def plot_overall_auc_pr(summary: pd.DataFrame, output_path: Path) -> None:
    """Draw the Overall scores as a lower-triangle matrix of schema pairs.

    Args:
        summary: table returned by `summarize_auc_pr` or read from its CSV.
        output_path: PNG to write.

    Returns:
        None. Writes the matrix to `output_path`.
    """
    overall = summary.xs('Overall', level='host_subtype')
    expected_pairs = set(PAIR_LABELS)
    if not overall.index.is_unique or set(overall.index) != expected_pairs:
        raise ValueError('Expected one Overall score per schema pair.')
    if not np.isfinite(overall[['auc_pr_mean', 'auc_pr_sd']]).all().all():
        raise ValueError('Each Overall score needs a finite mean and sample SD.')

    mean = lower_triangle_matrix(overall['auc_pr_mean'].to_dict())
    sd = lower_triangle_matrix(overall['auc_pr_sd'].to_dict())
    plot_lower_triangle(mean, sd, '', 'Mean test AUC-PR', output_path,
                        cmap=AUC_PR_CMAP, cbar_ticks=AUC_PR_TICKS)


def read_auc_pr_summary(path: Path) -> pd.DataFrame:
    """Read the saved score table and check that every figure cell has a valid score.

    Args:
        path: CSV previously written by this report.

    Returns:
        Summary scores indexed in schema-pair and column order.
    """
    summary = pd.read_csv(path, index_col=['pair', 'host_subtype'],
                          dtype={'n_folds': int}, float_precision='round_trip')
    expected = pd.MultiIndex.from_product([PAIR_LABELS, COLUMNS], names=['pair', 'host_subtype'])
    if not summary.index.is_unique or set(summary.index) != set(expected):
        raise ValueError('Expected one score per schema pair and column.')
    if not np.isfinite(summary[['auc_pr_mean', 'auc_pr_sd']]).all().all():
        raise ValueError('Every score needs a finite mean and sample SD.')
    folds = summary['n_folds']
    if folds.nunique(dropna=False) != 1 or not (folds >= 2).all():
        raise ValueError('All scores need the same fold count of at least two.')
    ordered = summary.reindex(expected)
    return ordered


def archive_plot_sources(output_dir: Path) -> dict:
    """Save the exact local plotting sources alongside the figures.

    Args:
        output_dir: fresh report directory.

    Returns:
        SHA-256 digests keyed by path relative to the report directory.
    """
    root = Path(__file__).resolve().parents[2]
    source_paths = (
        'src/analysis/host_subtype_performance.py',
        'src/analysis/aggregate_allpairs_results.py',
        'src/utils/plot_utils.py',
        'src/utils/plot_config.py',
    )
    hashes = {}
    for path in source_paths:
        relative = Path('plot_sources') / path
        snapshot = output_dir / relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        copyfile(root / path, snapshot)
        hashes[relative.as_posix()] = file_sha256(snapshot)
    return hashes


def main() -> None:
    """Build the figures and source tables in a fresh report directory.

    Returns:
        None. Exits non-zero when inputs are missing, invalid, or the output directory exists.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run_manifest', type=Path)
    source.add_argument('--summary_csv', type=Path, help='render both figures from a saved score table')
    parser.add_argument('--out_dir', required=True, type=Path, help='new report directory')
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error(f'output directory already exists: {args.out_dir}')

    if args.summary_csv is not None:
        summary_path = args.summary_csv.resolve()
        summary = read_auc_pr_summary(summary_path)
        inputs = {'summary_csv': {'path': str(summary_path), 'sha256': file_sha256(summary_path)}}
        source_report = summary_path.with_name('report_info.json')
        if source_report.is_file():
            source_info = json.loads(source_report.read_text())
            inputs['source_report'] = {'path': str(source_report), 'sha256': file_sha256(source_report)}
            inputs['source_training_seeds'] = source_info.get('inputs', {}).get('source_training_seeds')
        args.out_dir.mkdir(parents=True)
        copyfile(summary_path, args.out_dir / SUMMARY_CSV)
    else:
        from src.analysis.metadata_group_report import test_metrics_by_metadata

        manifest_path = args.run_manifest.resolve()
        run_manifest, dataset_manifest = _load_run_manifests(manifest_path)
        n_folds = dataset_manifest['n_folds']
        labels = _pair_labels(dataset_manifest)
        overall, seeds = read_overall_auc_pr(run_manifest, labels)
        metrics = test_metrics_by_metadata(manifest_path)
        summary = summarize_auc_pr(metrics, overall, n_folds)
        inputs = {
            'training_run_manifest': {'path': str(manifest_path), 'sha256': file_sha256(manifest_path)},
            'dataset_manifest': run_manifest['dataset_manifest'],
            'source_training_seeds': seeds,
        }
        args.out_dir.mkdir(parents=True)
        metrics.to_csv(args.out_dir / 'test_metrics_by_metadata.csv', index=False)
        summary.to_csv(args.out_dir / SUMMARY_CSV)

    host_subtype_figure = args.out_dir / 'auc_pr_by_host_subtype.png'
    overall_figure = args.out_dir / 'auc_pr_overall_matrix.png'
    plot_auc_pr(summary, host_subtype_figure)
    plot_overall_auc_pr(summary, overall_figure)
    inputs.update({
        'working_directory': str(Path.cwd()),
        'plot_sources': archive_plot_sources(args.out_dir),
        'figure_sha256': {path.name: file_sha256(path) for path in (host_subtype_figure, overall_figure)},
        'settings': {
            'metric': 'auc_pr', 'n_folds': int(summary['n_folds'].iat[0]),
            'pair_order': overall_pair_order(summary),
            'column_order': COLUMNS, 'cmap': AUC_PR_CMAP, 'colorbar_ticks': AUC_PR_TICKS,
        },
        'environment': {'python': sys.version.split()[0], 'numpy': np.__version__,
                        'pandas': pd.__version__, 'matplotlib': matplotlib.__version__,
                        'matplotlib_backend': matplotlib.get_backend()},
    })
    command = [sys.executable, '-m', 'src.analysis.host_subtype_performance', *sys.argv[1:]]
    write_report_info(args.out_dir, inputs, command=command)
    print(f'Wrote {len(summary)} heatmap cells and their source scores to {args.out_dir}')


if __name__ == '__main__':
    main()
