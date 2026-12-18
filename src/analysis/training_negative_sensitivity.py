"""Plot variation in test AUC-PR across draws for the human H3N2 datasets from 2024."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

from src.analysis.aggregate_allpairs_results import write_report_info
from src.analysis.host_subtype_performance import (
    NUMBERED_PAIRS,
    PAIR_LABELS,
    overall_pair_order,
    pair_separator,
    read_auc_pr_summary,
)
from src.analysis.metadata_group_report import read_pairs
from src.utils.experiment_utils import file_sha256
from src.utils.plot_utils import left_align_y_tick_labels, savefig

FOLDS = list(range(5))
DRAWS = 10


def figure_rows(folds: pd.DataFrame, pairs: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Validate the two redraw tables and attach the original SD from Figure 7.

    Args:
        folds: redraw_by_pair_fold.csv, one row per schema pair and fold.
        pairs: redraw_by_pair.csv, one row per schema pair.
        reference: paired_auc_pr.csv from the paired comparison.

    Returns:
        Numbered rows in descending order of mean test AUC-PR, with all five fold SDs.
    """
    expected = pd.MultiIndex.from_product([PAIR_LABELS, FOLDS], names=['Schema pair', 'fold'])
    folds = folds.set_index(['Schema pair', 'fold'], verify_integrity=True)
    if len(folds.index.symmetric_difference(expected)) or not folds['n_draws'].eq(DRAWS).all():
        raise ValueError('Expected five folds with ten draws each for all 28 schema pairs.')
    rows = pairs.set_index('Schema pair', verify_integrity=True)
    original = reference.set_index('pair', verify_integrity=True)
    for table in (rows, original):
        if len(table.index.symmetric_difference(PAIR_LABELS)):
            raise ValueError('The report must contain exactly the 28 original schema pairs.')
    rows = rows.loc[PAIR_LABELS, ['auc_pr_mean', 'auc_pr_mean_within_fold_sd']].copy()
    rows['single_group_sd'] = original['single_group_sd']
    folds = folds.loc[expected, ['auc_pr_mean_draws', 'auc_pr_sd_draws']]
    for table in (rows, folds):
        if not np.isfinite(table).all().all() or (table < 0).any().any() or (table > 1).any().any():
            raise ValueError('Expected finite AUC-PR means and SDs in [0, 1].')
    means = folds.groupby(level=0, sort=False).mean()
    if not np.allclose(means, rows[['auc_pr_mean', 'auc_pr_mean_within_fold_sd']], rtol=0, atol=1e-12):
        raise ValueError('The reported pair means disagree with the five fold rows.')
    rows.insert(0, 'pair_id', np.arange(1, len(rows) + 1))
    fold_sd = folds['auc_pr_sd_draws'].unstack('fold').add_prefix('fold_sd_')
    return rows.join(fold_sd).sort_values('auc_pr_mean', ascending=False, kind='stable')


def marker_offsets(values: np.ndarray, spacing: float) -> np.ndarray:
    """Separate nearby markers vertically while keeping the measured SDs unchanged.

    Args:
        values: five fold SDs and the reference SD for one row.
        spacing: horizontal separation below which markers overlap.

    Returns:
        Vertical offsets in row units, in the original order.
    """
    offsets = np.zeros(len(values))
    order = np.argsort(values)
    for group in np.split(order, np.flatnonzero(np.diff(values[order]) >= spacing) + 1):
        # Reuse a vertical position once its last marker is far enough to the left.
        ends = []
        for index in group:
            lane = next((i for i, end in enumerate(ends) if values[index] - end >= spacing), len(ends))
            if lane == len(ends):
                ends.append(values[index])
            else:
                ends[lane] = values[index]
            offsets[index] = lane
        if len(ends) > 1:
            height = min(0.34, 0.15 * (len(ends) - 1))
            offsets[group] = np.linspace(-height, height, len(ends))[offsets[group].astype(int)]
    return offsets


def plot_sensitivity(rows: pd.DataFrame, out_dir: Path, align_markers: bool = True) -> None:
    """Draw the five within-fold SDs and one original across-fold SD per row.

    Args:
        rows: sorted output of figure_rows.
        out_dir: directory for the PNG and PDF.
        align_markers: keep markers on each row's center line and shade overlapping circles.

    Returns:
        None. Writes both formats from the same figure.
    """
    fig, ax = plt.subplots(figsize=(7.1, 8.6))
    fig.subplots_adjust(left=0.19, right=0.87, top=0.91, bottom=0.09)
    y = np.arange(len(rows))
    sd = rows[[f'fold_sd_{f}' for f in FOLDS]].to_numpy()
    limit = np.ceil((max(sd.max(), rows['single_group_sd'].max()) + 0.002) * 100) / 100
    ax.set_xlim(0, limit)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.xaxis.set_major_locator(MultipleLocator(0.01))
    ax.set_xlabel('SD of test AUC-PR', fontsize=10)
    ax.set_yticks(y, [NUMBERED_PAIRS[name] for name in rows.index])
    ax.tick_params(axis='both', labelsize=8, length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#d7dee4', linewidth=0.6)
    ax.grid(axis='y', color='#e7eaed', linewidth=0.55)
    boundary = pair_separator(rows.index)
    if boundary is not None:
        ax.axhline(boundary - 0.5, color='#93a4b3', linewidth=0.85)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['bottom', 'left']].set_color('#99a7b4')
    left_align_y_tick_labels(ax)

    values = np.column_stack([sd, rows['single_group_sd']])
    if align_markers:
        offsets = np.zeros_like(values)
        circles = dict(facecolors='#235789', edgecolors='#235789', alpha=0.5, lw=0.5)
    else:
        spacing = limit * 5.5 / (ax.get_window_extent().width * 72 / fig.dpi)
        offsets = np.array([marker_offsets(row, spacing) for row in values])
        circles = dict(facecolors='none', edgecolors='#235789', lw=0.9)
    ax.scatter(sd, y[:, None] + offsets[:, :-1], marker='o', s=17, **circles,
               label='Across 10 draws within a fold', zorder=3)
    ax.scatter(rows['single_group_sd'], y + offsets[:, -1], marker='D', s=19, color='#ac4b25',
               lw=0, label='Across 5 original folds', zorder=4)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False,
              fontsize=8.5, handletextpad=0.3, columnspacing=1.2)
    fig.suptitle('Human/H3N2/2024 test pairs', fontsize=11, y=0.985)
    ax.text(-0.02, 1.015, 'Schema pair', transform=ax.transAxes, ha='right', fontsize=8.5)
    ax.text(1.09, 1.015, 'Mean\nAUC-PR', transform=ax.transAxes, ha='center', fontsize=8.5)
    for pos, mean in enumerate(rows['auc_pr_mean']):
        ax.text(1.09, pos, f'{mean:.3f}', transform=ax.get_yaxis_transform(),
                ha='center', va='center', fontsize=8)
    savefig(out_dir / 'auc_pr_sensitivity.pdf', close=False)
    savefig(out_dir / 'auc_pr_sensitivity.png')


def main() -> None:
    """Write Figure 8 and its source values in a new report directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--redraw_dir', required=True, type=Path)
    parser.add_argument('--paired_csv', required=True, type=Path)
    parser.add_argument('--out_dir', required=True, type=Path)
    parser.add_argument('--order_csv', type=Path, help='Use the All test pairs order from the Figure 6 CSV.')
    parser.add_argument('--align_markers', action=argparse.BooleanOptionalAction, default=True,
                        help='Center all markers on each row and use translucent blue circles.')
    args = parser.parse_args()
    paths = [args.redraw_dir / 'redraw_by_pair_fold.csv', args.redraw_dir / 'redraw_by_pair.csv',
             args.paired_csv]
    rows = figure_rows(*(read_pairs(path) for path in paths))
    if args.order_csv:
        order = overall_pair_order(read_auc_pr_summary(args.order_csv))
        rows = rows.loc[order]
        paths.append(args.order_csv)
    fold_sds = rows[[f'fold_sd_{f}' for f in FOLDS]]
    n_lower = fold_sds.lt(rows['single_group_sd'], axis='index').sum(axis=1)
    higher = n_lower >= 4
    inputs = {
        'reports': {str(path.resolve()): file_sha256(path) for path in paths},
        'script_sha256': file_sha256(Path(__file__)),
        'settings': {'metric': 'auc_pr', 'folds': FOLDS, 'draws_per_fold': DRAWS,
                     'reference': 'single_group_sd', 'pair_order': rows.index.tolist(),
                     'order': 'Figure 6' if args.order_csv else 'descending auc_pr_mean',
                     'align_markers': args.align_markers},
        'n_across_fold_sd_above_at_least_four_within_fold_sds': int(higher.sum()),
    }
    args.out_dir.mkdir(parents=True, exist_ok=False)
    rows.to_csv(args.out_dir / 'auc_pr_sensitivity.csv')
    plot_sensitivity(rows, args.out_dir, align_markers=args.align_markers)
    write_report_info(args.out_dir, inputs)
    print(f'Across-fold SD exceeds at least four within-fold SDs for {higher.sum()} of {len(rows)} pairs.')


if __name__ == '__main__':
    main()
