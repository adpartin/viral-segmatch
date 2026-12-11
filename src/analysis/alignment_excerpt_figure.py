"""Draw the protein alignment excerpts together with the codon features built from them.

Each panel shows two gap patterns of one protein: three aligned protein sequences per pattern
above the codon feature row of one coding sequence per pattern. Both layers share a column
ruler, so one alignment column can be followed from the residue letters into the features.
The alignment fixes which column a codon goes in, and the coding sequence fixes which codon
goes there. The panels are drawn from the same alignment directories and the same selection
rule as the FASTA excerpts written by `alignment_excerpts`.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from shutil import copyfile

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Rectangle

from src.analysis.aggregate_allpairs_results import write_report_info
from src.analysis.alignment_excerpts import (
    PANELS,
    SEQUENCES_PER_PATTERN,
    SITE_CONFIG,
    choose_proteins,
    load_records,
    read_alignment,
)
from src.utils.experiment_utils import file_sha256
from src.utils.plot_utils import savefig, setup_plot_style

# Feature columns each panel shows, inclusive. A window may reach one column past the
# alignment, because that is where the stop codon of a full-width sequence goes.
PANEL_WINDOWS = {
    'ha_equal_length_internal_gaps': (65, 88),
    'ns1_trailing_gaps': (210, 231),
}
STOP_CODONS = ('TAA', 'TAG', 'TGA')
CATEGORY_ORDER = ('codon', 'stop codon', 'GAP', 'AFTER_STOP')
CATEGORY_COLORS = {
    'codon': '#ffffff',
    'stop codon': '#3a3a3a',
    'GAP': '#e8a33d',
    'AFTER_STOP': '#f7dfb4',
}
IDENTITY_COLORMAP = 'Blues'
IDENTITY_FLOOR = 0.06
IDENTITY_RANGE = 0.40

# Every length is in inches, so that cells come out square whatever the panel widths are.
FIGURE_WIDTH = 7.5
LAYER_LABEL_WIDTH = 0.30
ROW_LABEL_WIDTH = 1.25
RIGHT_PAD = 0.08
TITLE_HEIGHT = 0.30
RULER_HEIGHT = 0.26
LAYER_SPLIT = 0.05
PANEL_GAP = 0.34
LEGEND_HEIGHT = 0.30
EDGE_PAD = 0.10
BLOCK_GAP_CELLS = 0.55


def read_codon_features(alignment_dir: Path, protein: str) -> tuple[list[list[str]], dict, dict]:
    """Read one protein's aligned codon features and decode them back to codon strings.

    Args:
        alignment_dir: final alignment directory for the protein.
        protein: short protein name, used in the feature file names.

    Returns:
        The decoded codon strings for every stored row, the feature row index of each
        `cds_dna_hash`, and the feature metadata.
    """
    stem = f'site_features_codon_{protein}_aligned'
    metadata = json.loads((alignment_dir / f'{stem}_metadata.json').read_text())
    codes = np.load(alignment_dir / f'{stem}.npz')['codes']
    index = pd.read_parquet(alignment_dir / f'{stem}_index.parquet')
    names = {code: name for name, code in metadata['code_map'].items()}
    names.setdefault(metadata['other_code'], 'unk')
    decoded = [[names[int(code)] for code in row] for row in codes]
    rows = dict(zip(index['cds_dna_hash'], index['row'].astype(int)))
    return decoded, rows, metadata


def classify_codons(codons: list[str], aligned_seq: str, label: str) -> list[str]:
    """Label every feature column of one record and check the labels against the features.

    The label of a column follows from the aligned protein sequence alone: the column after
    the last residue holds the stop codon, the columns past it hold `AFTER_STOP`, a column
    without a residue holds `GAP`, and the rest hold the codon of a residue. Each label is
    then compared with the stored feature, so a disagreement stops the figure.

    Args:
        codons: decoded codon strings for one record, one per feature column.
        aligned_seq: that record's aligned protein sequence, gaps included.
        label: the record's panel label, used in the error message.

    Returns:
        One of `CATEGORY_ORDER` for each feature column.

    Raises:
        ValueError: a column's stored feature disagrees with the aligned sequence.
    """
    residue_columns = [i + 1 for i, residue in enumerate(aligned_seq) if residue != '-']
    stop_column = residue_columns[-1] + 1
    if stop_column > len(codons):
        raise ValueError(f'{label}: stop column {stop_column} is past the '
                         f'{len(codons)} feature columns.')
    categories = []
    for column, codon in enumerate(codons, start=1):
        if column == stop_column:
            expected = 'stop codon'
            agrees = codon in STOP_CODONS
        elif column > stop_column:
            expected = 'AFTER_STOP'
            agrees = codon == 'AFTER_STOP'
        elif aligned_seq[column - 1] == '-':
            expected = 'GAP'
            agrees = codon == 'GAP'
        else:
            expected = 'codon'
            agrees = codon not in ('GAP', 'AFTER_STOP') and codon not in STOP_CODONS
        if not agrees:
            raise ValueError(f'{label}: column {column} holds {codon!r}, but the alignment '
                             f'makes it a {expected}.')
        categories.append(expected)
    return categories


def build_block(records: pd.DataFrame, alignment: dict, decoded: list[list[str]],
                feature_rows: dict, panel: dict, pattern: str) -> dict:
    """Collect one gap pattern's alignment rows and its codon feature row.

    Args:
        records: rows returned by `load_records` for the panel's protein.
        alignment: aligned sequence of each protein hash.
        decoded: decoded codon strings for every feature row.
        feature_rows: feature row index of each `cds_dna_hash`.
        panel: a `PANELS` entry.
        pattern: the gap pattern this block shows.

    Returns:
        The pattern name, one entry per aligned sequence, and the codon strings and column
        categories of the representative coding sequence.

    Raises:
        ValueError: the block's sequences do not share one set of column categories.
    """
    selected = choose_proteins(records, pattern, panel['filters'], SEQUENCES_PER_PATTERN,
                               panel.get('exclude', ()))
    sequences, categories = [], []
    for number, row in enumerate(selected.itertuples(index=False), start=1):
        aligned_seq = alignment[row.prot_hash]
        residues = len(aligned_seq) - aligned_seq.count('-')
        label = f'{residues}aa {row.hn_subtype} {number:02d}'
        codons = decoded[feature_rows[row.cds_dna_hash]]
        categories.append(classify_codons(codons, aligned_seq, label))
        sequences.append({'label': label, 'aligned_seq': aligned_seq, 'codons': codons,
                          'prot_hash': row.prot_hash, 'cds_dna_hash': row.cds_dna_hash,
                          'isolates': int(row.isolates)})
    if any(other != categories[0] for other in categories[1:]):
        raise ValueError(f'{panel["name"]} {pattern}: the chosen sequences do not share one '
                         f'set of column categories.')
    return {'pattern': pattern, 'sequences': sequences, 'categories': categories[0],
            'codons': sequences[0]['codons']}


def identity_fractions(blocks: list[dict], window: tuple[int, int]) -> list[float]:
    """The share of a panel's rows that carry the most common residue, column by column.

    Gaps count against identity, as they do in Jalview's percentage identity colouring: the
    most common residue is taken over the rows that have one, and divided by every row.

    Args:
        blocks: the panel's blocks, as returned by `build_block`.
        window: first and last feature column the panel shows.

    Returns:
        One fraction per column in the window.
    """
    sequences = [row['aligned_seq'] for block in blocks for row in block['sequences']]
    fractions = []
    for column in range(window[0], window[1] + 1):
        residues = [sequence[column - 1] for sequence in sequences
                    if column <= len(sequence) and sequence[column - 1] != '-']
        common = Counter(residues).most_common(1)
        fractions.append(common[0][1] / len(sequences) if common else 0.0)
    return fractions


def ruler_columns(window: tuple[int, int]) -> list[int]:
    """The columns the ruler labels: every fifth column, and always the last one.

    A multiple of five within two columns of the last one is dropped, so the two labels
    cannot overlap.

    Args:
        window: first and last feature column the panel shows.

    Returns:
        The columns to label, in order.
    """
    low, high = window
    marks = [column for column in range(low, high + 1) if column % 5 == 0]
    if high not in marks:
        marks = [column for column in marks if high - column > 2] + [high]
    if low not in marks and all(column - low > 2 for column in marks):
        marks.insert(0, low)
    return marks


def panel_height(blocks: list[dict], cell: float) -> float:
    """How tall one panel is, title and ruler included.

    Args:
        blocks: the panel's blocks.
        cell: cell side length in inches.

    Returns:
        The panel's height in inches.
    """
    block_height = SEQUENCES_PER_PATTERN * cell + LAYER_SPLIT + cell
    gaps = (len(blocks) - 1) * BLOCK_GAP_CELLS * cell
    return TITLE_HEIGHT + RULER_HEIGHT + len(blocks) * block_height + gaps


def draw_cell(ax, x: float, y: float, cell: float, facecolor: str, edgecolor: str) -> None:
    """Add one square cell to the axes.

    Args:
        ax: the figure's single axes, in inches.
        x: left edge in inches.
        y: top edge in inches.
        cell: side length in inches.
        facecolor: fill colour.
        edgecolor: outline colour.

    Returns:
        None.
    """
    ax.add_patch(Rectangle((x, y), cell, cell, facecolor=facecolor, edgecolor=edgecolor,
                           linewidth=0.3))


def draw_panel(ax, panel: dict, blocks: list[dict], window: tuple[int, int], cell: float,
               letter: str, top: float) -> float:
    """Draw one panel's title, ruler, alignment rows and codon feature rows.

    Args:
        ax: the figure's single axes, in inches.
        panel: a `PANELS` entry.
        blocks: the panel's blocks.
        window: first and last feature column to show.
        cell: cell side length in inches.
        letter: the panel letter.
        top: the panel's top edge in inches.

    Returns:
        The panel's bottom edge in inches.
    """
    low, high = window
    left = LAYER_LABEL_WIDTH + ROW_LABEL_WIDTH
    colormap = plt.get_cmap(IDENTITY_COLORMAP)
    identity = identity_fractions(blocks, window)
    title = f'{panel["protein"]}   ' + ', '.join(str(value) for value in panel['filters'].values())
    ax.text(0, top + TITLE_HEIGHT * 0.55, f'{letter}   {title}', ha='left', va='center',
            fontsize=9, fontweight='bold')

    ruler_top = top + TITLE_HEIGHT
    for column in ruler_columns(window):
        x = left + (column - low + 0.5) * cell
        ax.text(x, ruler_top + RULER_HEIGHT * 0.32, str(column), ha='center', va='center',
                fontsize=6)
        ax.plot([x, x], [ruler_top + RULER_HEIGHT * 0.70, ruler_top + RULER_HEIGHT],
                color='#555555', linewidth=0.6)

    y = ruler_top + RULER_HEIGHT
    for block in blocks:
        rows = block['sequences']
        for number, row in enumerate(rows):
            row_top = y + number * cell
            ax.text(left - 0.06, row_top + cell / 2, row['label'], ha='right', va='center',
                    fontsize=6.5)
            for position, column in enumerate(range(low, high + 1)):
                if column > len(row['aligned_seq']):
                    continue
                residue = row['aligned_seq'][column - 1]
                face = ('white' if residue == '-'
                        else colormap(IDENTITY_FLOOR + IDENTITY_RANGE * identity[position]))
                x = left + position * cell
                draw_cell(ax, x, row_top, cell, face, '#cccccc')
                ax.text(x + cell / 2, row_top + cell / 2, residue, ha='center', va='center',
                        fontsize=7, color='#222222', family='monospace')
        ax.text(LAYER_LABEL_WIDTH * 0.42, y + len(rows) * cell / 2, 'Protein\nalignment',
                rotation=90, ha='center', va='center', fontsize=6, color='#333333',
                linespacing=0.95)

        strip_top = y + len(rows) * cell + LAYER_SPLIT
        ax.text(left - 0.06, strip_top + cell / 2, 'Codon features', ha='right', va='center',
                fontsize=6.5, color='#333333')
        for position, column in enumerate(range(low, high + 1)):
            category = block['categories'][column - 1]
            x = left + position * cell
            draw_cell(ax, x, strip_top, cell, CATEGORY_COLORS[category], '#999999')
            if category == 'stop codon':
                ax.text(x + cell / 2, strip_top + cell / 2, block['codons'][column - 1],
                        ha='center', va='center', fontsize=5.5, color='white',
                        rotation=90, family='monospace')
        y = strip_top + cell + BLOCK_GAP_CELLS * cell

    width = len(blocks[0]['sequences'][0]['aligned_seq'])
    if high > width:
        x = left + (width - low + 1) * cell
        ax.plot([x, x], [ruler_top + RULER_HEIGHT, y - BLOCK_GAP_CELLS * cell],
                color='#777777', linewidth=0.7, linestyle=(0, (2, 2)))
    return y - BLOCK_GAP_CELLS * cell


def draw_legend(ax, cell: float, top: float) -> None:
    """Draw the one legend shared by both panels.

    Args:
        ax: the figure's single axes, in inches.
        cell: cell side length in inches.
        top: the legend's top edge in inches.

    Returns:
        None.
    """
    x = LAYER_LABEL_WIDTH + ROW_LABEL_WIDTH
    side = cell * 0.8
    for category in CATEGORY_ORDER:
        draw_cell(ax, x, top, side, CATEGORY_COLORS[category], '#999999')
        ax.text(x + side * 1.25, top + side / 2, category, ha='left', va='center', fontsize=6.5)
        x += side * 1.25 + 0.60


def draw_figure(panels: list[tuple[dict, list[dict], tuple[int, int]]], path: Path) -> Path:
    """Draw every panel and the legend into one figure and save it.

    Args:
        panels: one `(panel, blocks, window)` triple per panel, in drawing order.
        path: PNG to write.

    Returns:
        The written path.
    """
    columns = max(window[1] - window[0] + 1 for _, _, window in panels)
    cell = (FIGURE_WIDTH - LAYER_LABEL_WIDTH - ROW_LABEL_WIDTH - RIGHT_PAD) / columns
    heights = [panel_height(blocks, cell) for _, blocks, _ in panels]
    # One gap after every panel, the last of which separates the legend from the panels.
    total = EDGE_PAD + sum(heights) + len(panels) * PANEL_GAP + LEGEND_HEIGHT + EDGE_PAD

    setup_plot_style(use_seaborn_palette=False)
    figure = plt.figure(figsize=(FIGURE_WIDTH, total))
    ax = figure.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, FIGURE_WIDTH)
    ax.set_ylim(total, 0)
    ax.set_aspect('equal')
    ax.axis('off')

    top = EDGE_PAD
    for letter, (panel, blocks, window) in zip('ABCDEF', panels):
        top = draw_panel(ax, panel, blocks, window, cell, letter, top) + PANEL_GAP
    draw_legend(ax, cell, top)
    return savefig(path)


def cell_table(panels: list[tuple[dict, list[dict], tuple[int, int]]]) -> pd.DataFrame:
    """The value behind every cell the figure draws.

    Args:
        panels: one `(panel, blocks, window)` triple per panel.

    Returns:
        One row per drawn cell, with its panel, layer, label, column and value.
    """
    rows = []
    for panel, blocks, window in panels:
        identity = identity_fractions(blocks, window)
        for block in blocks:
            for sequence in block['sequences']:
                for position, column in enumerate(range(window[0], window[1] + 1)):
                    if column > len(sequence['aligned_seq']):
                        continue
                    rows.append({
                        'panel': panel['name'], 'protein': panel['protein'],
                        'gap_pattern': block['pattern'], 'layer': 'protein alignment',
                        'label': sequence['label'], 'column': column,
                        'value': sequence['aligned_seq'][column - 1],
                        'identity_fraction': round(identity[position], 4),
                        'prot_hash': sequence['prot_hash'],
                        'cds_dna_hash': sequence['cds_dna_hash'],
                    })
            for column in range(window[0], window[1] + 1):
                rows.append({
                    'panel': panel['name'], 'protein': panel['protein'],
                    'gap_pattern': block['pattern'], 'layer': 'codon features',
                    'label': 'codon features', 'column': column,
                    'value': block['codons'][column - 1],
                    'category': block['categories'][column - 1],
                    'cds_dna_hash': block['sequences'][0]['cds_dna_hash'],
                })
    return pd.DataFrame(rows)


def archive_plot_sources(output_dir: Path) -> dict:
    """Save the exact local plotting sources alongside the figure.

    Args:
        output_dir: fresh report directory.

    Returns:
        SHA-256 digests keyed by path relative to the report directory.
    """
    root = Path(__file__).resolve().parents[2]
    source_paths = (
        'src/analysis/alignment_excerpt_figure.py',
        'src/analysis/alignment_excerpts.py',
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
    """Build the alignment excerpt figure and the table of values behind it.

    Returns:
        None. Exits non-zero when an input is missing or the output directory exists.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out_dir', required=True, type=Path, help='new report directory')
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error(f'output directory already exists: {args.out_dir}')

    site = yaml.safe_load(SITE_CONFIG.read_text())
    alignment_dirs = site['alignment_dirs']
    drawn, inputs = [], {}
    for panel in PANELS:
        if panel['name'] not in PANEL_WINDOWS:
            continue
        alignment_dir = Path(alignment_dirs[panel['protein']])
        alignment = read_alignment(alignment_dir / 'aligned_proteins.fasta')
        records = load_records(alignment_dir)
        decoded, feature_rows, metadata = read_codon_features(alignment_dir, panel['protein'])
        blocks = [build_block(records, alignment, decoded, feature_rows, panel, pattern)
                  for pattern in panel['patterns']]
        window = PANEL_WINDOWS[panel['name']]
        drawn.append((panel, blocks, window))
        stem = f'site_features_codon_{panel["protein"]}_aligned'
        inputs[panel['name']] = {
            'alignment_dir': str(alignment_dir),
            'aligned_proteins_sha256': file_sha256(alignment_dir / 'aligned_proteins.fasta'),
            'selected_cds_sha256': file_sha256(alignment_dir / 'selected_cds.parquet'),
            'codon_features_sha256': file_sha256(alignment_dir / f'{stem}.npz'),
            'filters': panel['filters'],
            'patterns': list(panel['patterns']),
            'excluded_prot_hashes': list(panel.get('exclude', ())),
            'window': list(window),
            'alignment_width': len(next(iter(alignment.values()))),
            'n_sites': metadata['n_sites'],
            'stop_codon_placement_rule': metadata['stop_codon_placement_rule'],
            'drawn_cds_dna_hashes': [sequence['cds_dna_hash'] for block in blocks
                                     for sequence in block['sequences']],
        }
    if not drawn:
        parser.error('no panel in PANELS has a window in PANEL_WINDOWS')

    args.out_dir.mkdir(parents=True)
    figure_path = args.out_dir / 'alignment_excerpts.png'
    draw_figure(drawn, figure_path)
    cells = cell_table(drawn)
    cells.to_csv(args.out_dir / 'alignment_excerpt_cells.csv', index=False)
    inputs.update({
        'working_directory': str(Path.cwd()),
        'site_config': {'path': str(SITE_CONFIG), 'sha256': file_sha256(SITE_CONFIG)},
        'plot_sources': archive_plot_sources(args.out_dir),
        'figure_sha256': {figure_path.name: file_sha256(figure_path)},
        'settings': {'sequences_per_pattern': SEQUENCES_PER_PATTERN,
                     'category_colors': CATEGORY_COLORS,
                     'identity_colormap': IDENTITY_COLORMAP,
                     'figure_width_inches': FIGURE_WIDTH},
        'environment': {'python': sys.version.split()[0], 'numpy': np.__version__,
                        'pandas': pd.__version__, 'matplotlib': matplotlib.__version__,
                        'matplotlib_backend': matplotlib.get_backend()},
    })
    command = [sys.executable, '-m', 'src.analysis.alignment_excerpt_figure', *sys.argv[1:]]
    write_report_info(args.out_dir, inputs, command=command)
    print(f'Wrote {len(drawn)} panels and {len(cells)} cell values to {args.out_dir}')


if __name__ == '__main__':
    main()
