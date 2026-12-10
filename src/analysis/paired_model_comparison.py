"""Plot the two models' AUC-PR on the shared Human/H3N2/2024 test pairs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.aggregate_allpairs_results import _load_run_manifests, _pair_labels, write_report_info
from src.analysis.host_subtype_performance import AUC_PR_TICKS, read_overall_auc_pr
from src.analysis.metadata_group_report import pair_columns, read_pairs
from src.utils.experiment_utils import file_sha256
from src.utils.plot_utils import left_align_y_tick_labels, numbered_row_labels, savefig

FOLD_SCORES = 'task1a_paired_folds.csv'
MEAN_SCORES = 'task1a_paired_summary.csv'
METADATA_SCORES = 'test_metrics_by_metadata.csv'
DIFFERENCE_LIMITS = (-0.17, 0.05)


def load_paired_scores(report_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate the saved fold scores and summarize the paired AUC-PR comparison.

    Args:
        report_dir: directory with the saved paired fold and summary CSVs.

    Returns:
        The fold scores and the summary in canonical schema-pair order.

    Raises:
        ValueError: a fold or score is missing, invalid, or inconsistent with the saved summary.
    """
    folds = read_pairs(report_dir / FOLD_SCORES)[
        ['pair', 'fold', 'n_test', 'narrow_auc_pr', 'wide_auc_pr', 'diff_auc_pr']
    ].rename(columns={'n_test': 'n_test_pairs', 'narrow_auc_pr': 'single_group_auc_pr',
                      'wide_auc_pr': 'multi_group_auc_pr', 'diff_auc_pr': 'paired_auc_pr_difference'})
    folds['fold'] = folds['fold'].astype(str)
    pairs = pair_columns(folds['pair'].unique())
    expected = pd.MultiIndex.from_product([pairs, list('01234')], names=['pair', 'fold'])
    actual = pd.MultiIndex.from_frame(folds[['pair', 'fold']])
    if len(pairs) != 28 or not actual.is_unique or len(actual.symmetric_difference(expected)):
        raise ValueError('The comparison requires one score per fold for all 28 schema pairs.')
    scores = ['single_group_auc_pr', 'multi_group_auc_pr', 'paired_auc_pr_difference']
    if not np.isfinite(folds[scores]).all().all() or not folds['n_test_pairs'].gt(0).all():
        raise ValueError('Every fold needs finite scores and a nonempty shared test set.')
    differences = folds['single_group_auc_pr'] - folds['multi_group_auc_pr']
    if not np.allclose(differences, folds['paired_auc_pr_difference'], rtol=0, atol=1e-12):
        raise ValueError('The fold differences do not equal single-group minus multi-group AUC-PR.')
    folds = folds.set_index(['pair', 'fold']).reindex(expected).reset_index()
    summary = folds.groupby('pair', sort=False).agg(
        n_test_pairs=('n_test_pairs', 'sum'),
        single_group_mean=('single_group_auc_pr', 'mean'),
        single_group_sd=('single_group_auc_pr', 'std'),
        multi_group_mean=('multi_group_auc_pr', 'mean'),
        multi_group_sd=('multi_group_auc_pr', 'std'),
        difference_mean=('paired_auc_pr_difference', 'mean'),
        difference_sd=('paired_auc_pr_difference', 'std'),
    )
    saved = read_pairs(report_dir / MEAN_SCORES).set_index('pair').reindex(summary.index)
    saved_columns = ['narrow_auc_pr_mean', 'narrow_auc_pr_sd', 'wide_auc_pr_mean', 'wide_auc_pr_sd',
                     'diff_auc_pr_mean', 'diff_auc_pr_sd']
    if not saved['n_folds'].eq(5).all() or not np.allclose(
        summary.iloc[:, 1:], saved[saved_columns], rtol=0, atol=1e-12,
    ):
        raise ValueError('The fold summaries disagree with the saved paired AUC-PR summary.')
    return folds, summary


def verify_model_sources(folds: pd.DataFrame, report_dir: Path,
                         single_manifest: Path, multi_manifest: Path) -> dict:
    """Check the model assignments against the source scores and record their provenance.

    Args:
        folds: paired scores returned by `load_paired_scores`.
        report_dir: directory with the multi-group metadata report.
        single_manifest: manifest for the single-group training run.
        multi_manifest: manifest for the multi-group training run.

    Returns:
        Input manifests, their hashes and the source training seeds.

    Raises:
        ValueError: a model's AUC-PR or the shared test counts disagree with a source report.
    """
    single_run, single_dataset = _load_run_manifests(single_manifest)
    single, single_seeds = read_overall_auc_pr(single_run, _pair_labels(single_dataset))
    multi_run, multi_dataset = _load_run_manifests(multi_manifest)
    _, multi_seeds = read_overall_auc_pr(multi_run, _pair_labels(multi_dataset))
    metadata = read_pairs(report_dir / METADATA_SCORES)
    multi = metadata.loc[
        metadata['group_by'].eq('joint') & metadata['host'].eq('Human')
        & metadata['hn_subtype'].eq('H3N2') & metadata['year'].eq(2024)
    ].copy()
    multi['fold'] = multi['fold'].astype(str)
    paired = folds.set_index(['pair', 'fold'])
    single = single.set_index(['pair', 'fold']).reindex(paired.index)
    multi = multi.set_index(['pair', 'fold']).reindex(paired.index)
    if not np.allclose(single['auc_pr'], paired['single_group_auc_pr'], rtol=0, atol=1e-12):
        raise ValueError('The narrow scores disagree with the single-group test scores.')
    if not np.allclose(multi['auc_pr'], paired['multi_group_auc_pr'], rtol=0, atol=1e-12):
        raise ValueError('The wide scores disagree with the multi-group Human/H3N2/2024 test scores.')
    if not (multi['n_pos'] + multi['n_neg']).eq(paired['n_test_pairs']).all():
        raise ValueError('The shared test-pair counts disagree with the metadata report.')

    inputs = {
        'single_group': {'manifest': str(single_manifest), 'sha256': file_sha256(single_manifest),
                         'source_training_seeds': single_seeds},
        'multi_group': {'manifest': str(multi_manifest), 'sha256': file_sha256(multi_manifest),
                        'source_training_seeds': multi_seeds},
    }
    return inputs


def plot_paired_auc_pr(folds: pd.DataFrame, summary: pd.DataFrame, output_path: Path) -> None:
    """Draw the mean scores and fold differences with shared, numbered schema-pair rows.

    Args:
        folds: validated fold scores and differences.
        summary: mean AUC-PR and mean paired differences in display order.
        output_path: PNG to write.

    Returns:
        None. Writes the figure to output_path.
    """
    pairs = summary.index.tolist()
    positions = np.arange(len(pairs))
    fold_positions = folds['pair'].map(dict(zip(pairs, positions)))
    sg = summary['single_group_mean']
    mg = summary['multi_group_mean']
    differences = folds['paired_auc_pr_difference']
    limits = (AUC_PR_TICKS[0], AUC_PR_TICKS[-1])
    if min(sg.min(), mg.min()) < limits[0] or max(sg.max(), mg.max()) > limits[1]:
        raise ValueError('A model score lies outside the plotted AUC-PR range.')
    if differences.min() < DIFFERENCE_LIMITS[0] or differences.max() > DIFFERENCE_LIMITS[1]:
        raise ValueError('A fold difference lies outside the plotted difference range.')

    fig, (left, right) = plt.subplots(1, 2, sharey=True, figsize=(8.4, 8.2))
    fig.suptitle('Human/H3N2/2024 test pairs', fontsize=11)
    left.hlines(positions, np.minimum(sg, mg), np.maximum(sg, mg), color='#9da5ad', lw=1.0)
    left.scatter(mg, positions, s=23, marker='D', color='#235789', label='Multi-group', zorder=3)
    left.scatter(sg, positions, s=38, facecolors='none', edgecolors='#ac4b25', linewidths=1.1,
                 label='Single-group', zorder=4)
    left.set_title('(a) Model scores', fontsize=10)
    left.set_xlabel('Mean test AUC-PR')
    left.set_xticks(AUC_PR_TICKS)
    left.set_xlim(*limits)
    left.set_yticks(positions, labels=numbered_row_labels(pairs), fontsize=8)
    left.set_ylim(len(pairs) - 0.5, -0.5)

    right.axvline(0, color='#9da5ad', lw=1.0, zorder=1)
    right.scatter(differences, fold_positions, s=17, facecolors='none', edgecolors='#4c6980',
                  linewidths=0.8, label='Fold difference', zorder=3)
    right.scatter(summary['difference_mean'], positions, s=22, marker='D', color='#253340',
                  label='Mean difference', zorder=4)
    right.set_title('(b) Paired differences', fontsize=10)
    right.set_xlabel('Single-group minus multi-group AUC-PR')
    right.set_xticks([-0.15, -0.10, -0.05, 0, 0.05])
    right.set_xlim(*DIFFERENCE_LIMITS)
    right.tick_params(axis='y', left=False, labelleft=False)

    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#e7eaed', linewidth=0.6)
        ax.tick_params(axis='x', labelsize=8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.075), ncol=2, fontsize=8,
                  frameon=False)
    left_align_y_tick_labels(left)
    fig.tight_layout(w_pad=1.4)
    savefig(output_path)


def main() -> None:
    """Write the paired comparison figure and its source summary in a fresh directory.

    Returns:
        None. Exits non-zero when inputs are invalid or the output directory exists.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paired_dir', required=True, type=Path)
    parser.add_argument('--single_group_run_manifest', required=True, type=Path)
    parser.add_argument('--multi_group_run_manifest', required=True, type=Path)
    parser.add_argument('--out_dir', required=True, type=Path)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error(f'output directory already exists: {args.out_dir}')

    report_dir = args.paired_dir.resolve()
    folds, summary = load_paired_scores(report_dir)
    inputs = verify_model_sources(folds, report_dir, args.single_group_run_manifest.resolve(),
                                  args.multi_group_run_manifest.resolve())
    inputs['reports'] = {str(report_dir / name): file_sha256(report_dir / name)
                         for name in (FOLD_SCORES, MEAN_SCORES, METADATA_SCORES)}
    inputs['settings'] = {'metric': 'auc_pr', 'difference': 'single_group minus multi_group',
                          'n_folds': 5, 'auc_pr_limits': [AUC_PR_TICKS[0], AUC_PR_TICKS[-1]],
                          'difference_limits': DIFFERENCE_LIMITS}

    args.out_dir.mkdir(parents=True)
    plot_paired_auc_pr(folds, summary, args.out_dir / 'paired_auc_pr.png')
    summary.to_csv(args.out_dir / 'paired_auc_pr.csv')
    write_report_info(args.out_dir, inputs)
    print(f'Wrote paired AUC-PR for {len(summary)} schema pairs to {args.out_dir}')


if __name__ == '__main__':
    main()
