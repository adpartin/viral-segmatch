"""Render Figure 9 v2 and Figure S1 from the saved Figure 9 report.

Run from the repository root with the original report directory and a new output
directory as arguments. The report's paired_auc_pr.png is Figure 9 v1.
"""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

SINGLE, MULTI = '#B0481A', '#145D95'
INK, MUTED, RULE = '#182D40', '#506373', '#DDE5EB'
# Match both the diameter and stroke in the legend and both main panels.
MARKER = dict(marker='o', markersize=4.6, markeredgewidth=0.95, linestyle='none')


def load_scores(report):
    """Use the archived display order and verify the unrounded pairs against both means."""
    meta = json.loads((report / 'report_info.json').read_text())
    summary = pd.read_csv(report / 'paired_auc_pr.csv', index_col='pair')
    path, = (Path(key) for key in meta['inputs']['reports']
             if Path(key).name == 'task1a_paired_folds.csv')
    folds = report.parent / path.parent.name / path.name
    if sha256(folds.read_bytes()).hexdigest() != meta['inputs']['reports'][str(path)]:
        raise ValueError('Fold scores differ from the original Figure 9 report.')
    data = pd.read_csv(folds)
    pairs = summary.index
    if len(data) != 140 or pairs.nunique() != 28 or list(pairs) != meta['inputs']['settings']['pair_order']:
        raise ValueError('Expected the 28 pairs in the original display order.')
    scores = []
    for field, mean in [('narrow_auc_pr', 'single_group_mean'), ('wide_auc_pr', 'multi_group_mean')]:
        values = data.pivot(index='pair', columns='fold', values=field).loc[pairs, range(5)].to_numpy()
        np.testing.assert_allclose(values.mean(axis=1), summary[mean], rtol=0, atol=1e-12)
        if not np.all((values >= .60) & (values <= .97)):
            raise ValueError('A fold score is missing or outside the plotted range.')
        scores.append(values)
    single, multi = scores
    if np.any(single == multi):
        raise ValueError('A tied fold requires a distinct symbol.')
    # Use the manuscript numbering even though the chart is sorted as in Figure 8.
    table = (Path(__file__).resolve().parents[2] / 'paper.md').read_text().split('### S4.')[1].split('### S5.')[0]
    ids = {row[3].strip(): int(row[1]) for row in (line.split('|') for line in table.splitlines())
           if len(row) > 4 and row[1].strip().isdigit()}
    return pairs, [ids[pair] for pair in pairs], single, multi


def text(fig, x, y, label, size=8, color=INK, weight='normal', align='left'):
    fig.text(x, y, label, fontsize=size, color=color, fontweight=weight, va='center', ha=align)


def header(fig, y, supplement=False):
    text(fig, .022, y, 'Human H3N2 test pairs from 2024', 10.3, INK, 'bold')
    for x, color, name in [(.589, SINGLE, 'Single-group'), (.797, MULTI, 'Multi-group')]:
        style = MARKER.copy()
        if supplement and color == MULTI:
            style.update(markersize=3, markeredgewidth=.3)
        fig.add_artist(Line2D([x], [y], transform=fig.transFigure, color=color,
                              markerfacecolor='white' if color == SINGLE else color, **style))
        text(fig, x + .017, y, name, 8.5, color, 'bold')


def higher(ax, x, y, multi_higher, **style):
    for mask, color in [(multi_higher, MULTI), (~multi_higher, SINGLE)]:
        ax.plot(x[mask], y[mask], color=color, markerfacecolor='white' if color == SINGLE else color,
                **{**MARKER, **style})


def main_figure(pairs, ids, single, multi):
    fig = plt.figure(figsize=(6.5, 6.55))
    header(fig, .97)
    text(fig, .023, .913, 'Pair', 8, MUTED, 'bold')
    text(fig, .174, .916, '(a)  Mean test AUC-PR', 9, INK, 'bold')
    text(fig, .633, .916, '(b)  Higher AUC-PR by fold', 9, INK, 'bold')
    left = fig.add_axes([.174, .082, .434, .781])
    right = fig.add_axes([.628, .082, .349, .781], sharey=left)
    rows = np.arange(len(pairs))
    lower = [bool({'M1', 'NS1'}.intersection(pair.split('-'))) for pair in pairs]
    boundary, = np.flatnonzero(np.diff(lower))
    for ax in [left, right]:
        ax.set(ylim=(len(pairs) - .5, -.5), yticks=[])
        for row in rows[1::2]:
            ax.axhspan(row - .5, row + .5, color='#F3F6F9', ec='none', zorder=-2)
        ax.axhline(boundary + .5, color='#758D9E', lw=.9)
        ax.xaxis.tick_top()
        ax.tick_params(axis='x', colors=MUTED, labelsize=7.35, pad=4)
    for i, pair in enumerate(pairs):
        y = .082 + .781 * (1 - (i + .5) / len(pairs))
        text(fig, .043, y, str(ids[i]), 7.25, MUTED, align='right')
        text(fig, .059, y, pair.replace('-', '–'), 7.9)

    left.set(xlim=(.60, .96), xticks=np.arange(.60, .951, .05))
    left.grid(axis='x', lw=.55, color=RULE)
    # A fixed offset keeps both circles visible even for nearly equal means.
    sg, mg = single.mean(axis=1), multi.mean(axis=1)
    above, below = rows - .215, rows + .215
    left.plot([sg, mg], [above, below], color='#879BAB', lw=1, zorder=1)
    left.plot(sg, above, color=SINGLE, markerfacecolor='white', **MARKER)
    left.plot(mg, below, color=MULTI, **MARKER)

    right.set(xlim=(-.5, 6.15), xticks=range(5))
    right.axvline(4.58, lw=.6, color=RULE)
    y, x = np.indices(single.shape)
    higher(right, x, y, multi > single)
    right.text(5.38, -.99, 'MG', ha='center', va='center', color=MULTI, fontsize=7.3, fontweight='bold')
    for i, n in enumerate((multi > single).sum(axis=1)):
        right.text(5.38, i, f'{n}/5', va='center', ha='center', fontsize=7.8, color=MULTI,
                   fontweight='bold' if n == 5 else 'normal')
    text(fig, .022, .049, 'MG counts the folds in which the multi-group model scored higher.', 7.45, MUTED)
    text(fig, .022, .025, 'Panel (b) shows only which score was higher. Figure S1 shows both scores and the gap between them.', 7.45, MUTED)
    return fig


def supplementary_figure(pairs, ids, single, multi):
    fig = plt.figure(figsize=(6.5, 8.26))
    header(fig, .978, supplement=True)
    text(fig, .022, .949, 'Test AUC-PR by fold', 8.5, INK, 'bold')
    text(fig, .255, .949, 'Lines join scores on the same test pairs. The last column marks the higher score.', 7.25, MUTED)
    for i, pair in enumerate(pairs):
        row, col = divmod(i, 4)
        x, y = .022 + col * .246, .821 - row * .1273
        text(fig, x, y + .099, str(ids[i]), 7.3, MUTED)
        text(fig, x + .031, y + .099, pair.replace('-', '–'), 8.4, INK, 'bold')
        text(fig, x + .206, y + .099, 'Higher', 6.35, MUTED, align='center')
        ax = fig.add_axes([x + .018, y, .201, .086])
        ax.set(xlim=(.595, 1.043), ylim=(4.52, -.52), yticks=range(5), xticks=[.6, .7, .8, .9])
        ax.tick_params(axis='both', labelsize=6.4, pad=1.6, colors=MUTED)
        folds = np.arange(5)
        ax.hlines(folds, .60, .97, color=RULE, lw=.55, zorder=0)
        ax.vlines([.60, .70, .80, .90], -.46, 4.46, color=RULE, lw=.55, zorder=0)
        ax.axvline(.984, color='#98ACBA', lw=.45)
        ax.hlines(folds, single[i], multi[i], color='#879BAB', lw=1.2, zorder=1)
        # The smaller filled dot fits inside the open circle when the scores nearly coincide.
        ax.plot(single[i], folds, color=SINGLE, markerfacecolor='white', **MARKER)
        ax.plot(multi[i], folds, 'o', color=MULTI, ms=3, mew=.3)
        higher(ax, np.full(5, 1.015), folds, multi[i] > single[i], markersize=3.6, markeredgewidth=.8)
    text(fig, .022, .023, 'Rows show folds 0–4. All plots share the same AUC-PR scale. Pair numbers match Table S4.', 7.45, MUTED)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = load_scores(args.report)
    args.output.mkdir(parents=True)
    plt.rcParams.update({'pdf.fonttype': 42, 'font.family': 'DejaVu Sans',
                         'xtick.major.size': 0, 'ytick.major.size': 0,
                         **{f'axes.spines.{edge}': False for edge in ('top', 'right', 'left', 'bottom')}})
    for name, draw in [('paired_auc_pr_v2', main_figure), ('fold-pairs', supplementary_figure)]:
        figure = draw(*data)
        figure.savefig(args.output / f'{name}.pdf', metadata={'CreationDate': None})
        figure.savefig(args.output / f'{name}.png', dpi=300)
        plt.close(figure)

