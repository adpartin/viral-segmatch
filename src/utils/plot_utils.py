"""
Shared plotting utilities for viral-segmatch project.
"""

from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from .plot_config import SEGMENT_COLORS, SEGMENT_ORDER, apply_default_style


def setup_plot_style(
    use_seaborn_palette: bool = True,
    palette: str = 'Set2') -> None:
    """Apply a consistent plot style across scripts.

    This is a thin wrapper around `plot_config.apply_default_style()` with optional seaborn palette.
    It's safe to call multiple times.
    """
    apply_default_style()
    if use_seaborn_palette:
        try:
            import seaborn as sns
            sns.set_palette(palette)
        except Exception:
            # seaborn is optional for many workflows; don't hard-fail here
            pass


def savefig(
    path: Union[str, Path],
    dpi: int = 300,
    bbox_inches: str = 'tight',
    facecolor: Optional[str] = 'white',
    close: bool = True,
    ) -> Path:
    """Save the current matplotlib figure with standardized defaults."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(p, dpi=dpi, bbox_inches=bbox_inches, facecolor=facecolor)
    if close:
        plt.close()
    return p


def savefig_to_dirs(
    filename: str,
    output_dirs: Sequence[Union[str, Path]],
    dpi: int = 300,
    bbox_inches: str = 'tight',
    facecolor: Optional[str] = 'white',
    close: bool = True,
    ) -> list[Path]:
    """Save the current figure to multiple directories (same filename)."""
    saved: list[Path] = []
    for d in output_dirs:
        out_path = Path(d) / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=dpi, bbox_inches=bbox_inches, facecolor=facecolor)
        saved.append(out_path)
    if close:
        plt.close()
    return saved


def plot_sequence_length_distribution(
    df, seq_column='prot_seq',
    segment_column='canonical_segment', 
    title='Sequence Length Distribution by Segment',
    show_esm2_limit=False, esm2_max_residues=None,
    save_path=None, show_plot=True, figsize=(10, 6)):
    """
    Create a standardized sequence length distribution plot by segment.
    
    Args:
        df: DataFrame containing protein data
        seq_column: Column name containing protein sequences
        segment_column: Column name containing segment assignments
        title: Plot title
        show_esm2_limit: Whether to show ESM-2 sequence limit line
        esm2_max_residues: ESM-2 maximum residues limit
        save_path: Path to save the plot (optional)
        show_plot: Whether to display the plot
        figsize: Figure size tuple
    
    Returns:
        fig: matplotlib figure object
    """
    # Calculate sequence lengths
    seq_lengths = df[seq_column].str.len()
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    
    # Plot histogram for each segment in standard order [S, M, L]
    available_segments = set(df[segment_column].dropna().unique())
    segment_data = []
    segment_labels = []
    segment_colors_used = []
    
    for segment in SEGMENT_ORDER:  # Use standard order S, M, L
        if segment in available_segments:
            seg_lengths = df[df[segment_column] == segment][seq_column].str.len()
            if not seg_lengths.empty:
                segment_data.append(seg_lengths)
                segment_labels.append(f'{segment} (n={len(seg_lengths)})')
                segment_colors_used.append(SEGMENT_COLORS[segment])
    
    # Create overlapping histograms
    if segment_data:
        ax.hist(segment_data, bins=50, alpha=0.7, 
               color=segment_colors_used, label=segment_labels, 
               edgecolor='black', linewidth=0.5)
    
    # Add ESM-2 limit line if requested
    if show_esm2_limit and esm2_max_residues is not None:
        ax.axvline(x=esm2_max_residues, color='red', linestyle='--', linewidth=2,
                  label=f'ESM-2 limit ({esm2_max_residues})')
    
    # Styling
    ax.set_xlabel('Sequence Length (amino acids)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save if requested
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    # Show if requested
    if show_plot:
        plt.show()
    else:
        plt.close()
    
    return fig


def barplot_title(
    label: str,
    alphabet: str,
    threshold_id: str,
    line2: str,
    *,
    descriptor: str = '',
    note: str = '',
    ) -> str:
    """Two-line title for any mmseqs identity-threshold-keyed plot -- not CC-specific.

    `label` is whatever the plot is about: a single protein ('HA') for 1D cluster plots or a slot
    pair ('HA-NA') for 2D CC plots. The head is the canonical `{label} — {alphabet} — {tXXX}
    (id=0.XX)` (id via `threshold_decimal`), optionally suffixed ` — {descriptor}`; `line2` is the
    caller's stats line (e.g. 'top 12 of 3,350 CCs  ·  ...') and an optional `note` becomes a third
    line. Callers: the CC-size and CC-composition barplots; the same convention fits the 1D
    cluster-size barplot (`plot_clusters`), a candidate to adopt it.
    """
    from .clustering_utils import threshold_decimal
    head = f'{label} — {alphabet} — {threshold_id} (id={threshold_decimal(threshold_id):.2f})'
    if descriptor:
        head += f' — {descriptor}'
    title = f'{head}\n{line2}'
    if note:
        title += f'\n{note}'
    return title


def size_barplot(
    sizes: Union[pd.Series, Sequence[int]],
    *,
    top_n: int,
    out_png: Union[str, Path],
    title: str,
    xlabel: str,
    ylabel: str,
    xticklabels: Optional[Sequence] = None,
    bar_color: str = '#4c72b0',
    rotation: int = 45,
    dpi: int = 180,
    ) -> None:
    """Top-N ranked-size barplot shared by the 1D cluster and 2D CC size figures.

    Draws the `top_n` largest values as bars (rank-ordered, largest first), each
    labeled with its raw count and its % of the total (summed over ALL `sizes`, not
    just the drawn top-N). The caller supplies the text that distinguishes the two
    views: `title`, `xlabel`, `ylabel`, `xticklabels`.

    Args:
        sizes: bar heights in DESCENDING order (Series or sequence); the full set
            sets the % denominator and the total, only the first `top_n` are drawn.
        top_n: number of leading values to draw.
        out_png: output PNG path (parent dirs created).
        title: figure title (caller-composed).
        xlabel: x-axis label.
        ylabel: y-axis label.
        xticklabels: labels for the drawn bars (default: the Series index).
        bar_color: single bar fill color.
        dpi: raster resolution.
    """
    if not isinstance(sizes, pd.Series):
        sizes = pd.Series(list(sizes))
    total = float(sizes.sum())
    top = sizes.head(top_n)
    heights = top.to_numpy()
    pcts = heights / total * 100.0 if total else np.zeros(len(heights))
    labels = list(xticklabels) if xticklabels is not None else list(top.index)
    labels = [str(x) for x in labels[:len(top)]]

    fig, ax = plt.subplots(figsize=(max(9.0, len(top) * 0.55), 5.6))
    xs = np.arange(len(top))
    ax.bar(xs, heights, color=bar_color, edgecolor='black', linewidth=0.5)
    for x, c, p in zip(xs, heights, pcts):
        ax.annotate(f'{int(c):,}\n{p:.1f}%', xy=(x, c), xytext=(0, 2),
                    textcoords='offset points', ha='center', va='bottom',
                    fontsize=7, color='#222')
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=rotation, ha='right' if rotation else 'center', fontsize=7)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_ylim(0, heights.max() * 1.18 if len(heights) else 1.0)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def _share_pct(frac: float) -> int:
    """Integer percent for a within-bar share; a share < 1.0 never rounds up to 100 (caps at 99),
    so a near-pure bar reads 99% rather than a misleading 100%."""
    return 100 if frac >= 1.0 else min(99, round(frac * 100))


def stacked_composition_barplot(
    comp: pd.DataFrame,
    *,
    item_col: str,
    category_col: str,
    value_col: str,
    item_order: Sequence,
    out_png: Union[str, Path],
    title: str,
    xlabel: str,
    ylabel: str,
    top_k: int = 4,
    item_labels: Optional[Sequence] = None,
    normalize: bool = False,
    label_min_frac: float = 0.06,
    rotation: int = 45,
    dpi: int = 180,
    ) -> None:
    """One bar per item (in `item_order`), stacked by that item's top-`top_k` categories +
    a gray 'Others' block, colored by within-bar rank -- so a color marks rank, not a fixed
    category (each bar's blue is *that* item's largest category). Exposes concentration: a
    hub-dominated item is one solid block, a spread item is many thin segments.

    With `normalize=True` every bar is scaled to 1.0 so items of very different total size stay
    comparable (needed when one mega-CC dwarfs the tail); the y-axis then reads as share-of-item.
    Each top-`top_k` segment at least `label_min_frac` of its bar is labeled in place with its
    category id and within-bar share (white on the colored blocks, dark on the gray 'Others'; a share
    < 1.0 never rounds up to 100%). The bar's total + its share of the full set is annotated above it
    (matching `size_barplot`); the y-axis is scaled to the tallest bar with headroom for that label.

    `comp` is long-form (`item_col`, `category_col`, `value_col`); it is filtered per item and
    sorted by `value_col` desc. Generic -- shared by the CC cluster-composition figures and
    (later) the per-CC metadata figures; nothing here is alphabet- or field-specific.
    """
    palette = plt.get_cmap('tab10')
    grand_total = float(comp[value_col].sum())  # denominator for the above-bar % (over ALL items)
    fig, ax = plt.subplots(figsize=(max(9.0, len(item_order) * 0.6), 5.8))
    xs = np.arange(len(item_order))
    max_total = 0.0
    for x, item in zip(xs, item_order):
        g = comp[comp[item_col] == item].sort_values(value_col, ascending=False)
        vals = g[value_col].to_numpy(dtype=float)
        cats = g[category_col].astype(str).tolist()
        total = float(vals.sum())
        if total <= 0:
            continue
        max_total = max(max_total, total)
        bottom = 0.0
        for r in range(min(top_k, len(vals))):
            frac = vals[r] / total
            h = frac if normalize else vals[r]
            ax.bar(x, h, bottom=bottom, color=palette(r % 10), edgecolor='white', linewidth=0.4)
            if frac >= label_min_frac:
                ax.text(x, bottom + h / 2.0, f'{cats[r]}\n{_share_pct(frac)}%', ha='center',
                        va='center', fontsize=6, color='white')
            bottom += h
        other_raw = float(vals[top_k:].sum()) if len(vals) > top_k else 0.0
        if other_raw > 0:
            other_frac = other_raw / total
            other_h = other_frac if normalize else other_raw
            ax.bar(x, other_h, bottom=bottom, color='#d9d9d9', edgecolor='white', linewidth=0.4)
            if other_frac >= label_min_frac:
                ax.text(x, bottom + other_h / 2.0, f'Others\n{_share_pct(other_frac)}%',
                        ha='center', va='center', fontsize=6, color='#222')
            bottom += other_h
        # above-bar: the item's real total + its share of the full set (matches size_barplot).
        ax.annotate(f'{int(round(total)):,}\n{100.0 * total / grand_total:.1f}%', xy=(x, bottom),
                    xytext=(0, 2), textcoords='offset points', ha='center', va='bottom',
                    fontsize=7, color='#222')
    labels = list(item_labels) if item_labels is not None else list(item_order)
    labels = [str(v) for v in labels]
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=rotation, ha='right' if rotation else 'center', fontsize=7)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    if normalize:
        ax.set_ylim(0, 1.18)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    else:
        ax.set_ylim(0, max_total * 1.18 if max_total else 1.0)
    ax.grid(axis='y', linestyle=':', alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches='tight')
    plt.close(fig)


def select_categories_with_others(
    labels: Sequence,
    *,
    min_share: float = 0.01,
    cap: int = 12,
    palette='tab20',
    category_colors: Optional[dict] = None,
    ) -> dict:
    """Split per-point categories into 'colored distinctly' vs a single 'Others'.

    A category is colored distinctly if its share of `labels` is >= `min_share`, keeping at
    most `cap` of them (largest first); every other point folds into 'Others'. Colors are
    assigned by size rank from `palette`. One shared definition of the 'top categories +
    gray Others' rule, so `umap_scatter` (and any other categorical scatter) agree.

    `category_colors` pins named categories to fixed colors, for labels that carry meaning
    ('test', 'H3N2') rather than an arbitrary id: rank-assigned color would otherwise move with
    the counts, so the same category could read differently between two figures meant to be
    compared. Categories absent from the mapping still take a palette color by rank.

    Returns a dict:
      'selected': list of (category, color_rgba, count, share), largest first (len <= cap);
      'is_selected': bool ndarray aligned to `labels` (True where a point's category is
                     colored distinctly);
      'others_count' / 'others_share': the folded remainder.
    """
    labels = np.asarray(labels)
    n = int(len(labels))
    total = float(n) if n else 1.0
    vc = pd.Series(labels).value_counts()  # largest first
    chosen = [c for c in vc.index if vc[c] / total >= min_share][:cap]
    if isinstance(palette, str):
        cmap = plt.get_cmap(palette)
        colors = [cmap(i % cmap.N) for i in range(max(1, len(chosen)))]
    else:
        colors = list(palette)  # explicit list of color specs
    pinned = category_colors or {}
    selected = [(c, pinned.get(c, colors[i % len(colors)]), int(vc[c]), int(vc[c]) / total)
                for i, c in enumerate(chosen)]
    is_selected = np.isin(labels, chosen)
    others_count = n - int(is_selected.sum())
    return {
        'selected': selected,
        'is_selected': is_selected,
        'others_count': others_count,
        'others_share': others_count / total,
    }


def _draw_categories(ax, xy, categories, sel: dict, shape_of, *, point_size: float,
                     other_size: float, others_color: str, alpha, cat_label, oth_label) -> None:
    """Draw one category scatter into an existing axes.

    Shared by `umap_scatter` and `umap_panels` so both place and label points identically, and a
    panel grid can hold the same drawing a single-axes figure would.

    Args:
      ax: the axes to draw into.
      xy: (N, 2) coordinates.
      categories: per-point color category.
      sel: from `select_categories_with_others`.
      shape_of: (mask, marker, label) per shape, one entry when the shape channel is unused.
      point_size / other_size: marker sizes for a colored point and for an 'Others' point.
      others_color: color for the folded remainder.
      alpha: point opacity.
      cat_label / oth_label: legend text builders.

    Returns:
      None. Draws into `ax`, leaving the legend and the title to the caller.
    """
    other = ~sel['is_selected']
    for shape_mask, shape, _ in shape_of:
        m = other & shape_mask
        if m.any():
            ax.scatter(xy[m, 0], xy[m, 1], s=other_size, c=others_color, linewidths=0, marker=shape,
                       rasterized=True, alpha=alpha,
                       label=oth_label(sel['others_count'], sel['others_share']) if shape == 'o' else None)
    for cat, color, cnt, share in sel['selected']:
        for shape_mask, shape, _ in shape_of:
            m = (categories == cat) & shape_mask
            if m.any():
                ax.scatter(xy[m, 0], xy[m, 1], s=point_size, color=color, linewidths=0, marker=shape,
                           rasterized=True, alpha=alpha,
                           label=cat_label(cat, cnt, share) if shape == shape_of[0][1] else None)


def umap_scatter(
    X,
    categories: Sequence,
    *,
    out_png: Union[str, Path],
    title: str,
    min_share: float = 0.01,
    cap: int = 12,
    palette='tab20',
    metric: str = 'cosine',
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    seed: int = 42,
    others_color: str = '#4d4d4d',
    point_size: float = 12.0,
    other_size: float = 6.0,
    alpha: Optional[float] = None,
    legend_title: Optional[str] = None,
    category_labeler=None,
    others_labeler=None,
    category_colors: Optional[dict] = None,
    markers: Optional[Sequence] = None,
    marker_shapes: Sequence[str] = ('o', '^', 's', 'D', 'v', 'P'),
    title_fontsize: int = 10,
    dpi: int = 200,
    ) -> dict:
    """Generic 2-D category scatter shared by the ESM-2 cluster UMAP and the CC / k-mer UMAPs.

    Reduces `X` (N, D) to 2-D with UMAP unless it is already 2-D (D == 2, used as coordinates),
    colors the categories with share >= `min_share` (<= `cap`, largest first) each distinctly,
    folds the rest into one dark-gray 'Others', adds a legend ('<cat> <share>%', overridable via
    `category_labeler(cat, count, share)` / `others_labeler(count, share)`) and title, and
    saves. `categories` is the length-N per-point label (cluster_id, fragment, ...). The
    representation-specific step (ESM-2 vs k-mer, any pre-SVD/PCA) is the caller's; this function
    is representation-agnostic. Extracted from `plot_clusters.plot_cluster_umap`.

    `markers` is an optional SECOND length-N label drawn as point shape, independent of the color
    channel, for showing two categoricals at once (e.g. color = positive/negative, shape =
    train/test). Its distinct values take `marker_shapes` in sorted order and get their own legend;
    'Others' keeps one entry per shape. Leave it None for the single-channel scatter.

    Returns {'n_points', 'n_categories', 'n_selected', 'others_share'}.
    """
    from .dim_reduction_utils import compute_umap_reduction  # lazy: pulls in umap/numba

    X = np.asarray(X)
    categories = np.asarray(categories)
    xy = X if (X.ndim == 2 and X.shape[1] == 2) else compute_umap_reduction(
        X, n_components=2, n_neighbors=n_neighbors, min_dist=min_dist,
        metric=metric, random_state=seed)[0]

    sel = select_categories_with_others(categories, min_share=min_share, cap=cap, palette=palette,
                                        category_colors=category_colors)

    def _cat_label(cat, cnt, share):
        return f'{cat} {share:.0%}'

    def _oth_label(cnt, share):
        return f'Others {share:.1%} (n={cnt:,})'

    cat_label = category_labeler or _cat_label
    oth_label = others_labeler or _oth_label

    # One shape per distinct `markers` value; a single unlabeled shape when the channel is unused,
    # so both paths run the same draw loop.
    if markers is None:
        shape_of = [(np.ones(len(xy), dtype=bool), 'o', None)]
    else:
        markers = np.asarray(markers)
        values = sorted(pd.unique(markers))
        if len(values) > len(marker_shapes):
            raise ValueError(f'umap_scatter: {len(values)} marker values exceeds the '
                             f'{len(marker_shapes)} shapes available; pass more marker_shapes.')
        shape_of = [(markers == v, marker_shapes[i], str(v)) for i, v in enumerate(values)]

    fig, ax = plt.subplots(figsize=(9, 8))
    _draw_categories(ax, xy, categories, sel, shape_of, point_size=point_size,
                     other_size=other_size, others_color=others_color, alpha=alpha,
                     cat_label=cat_label, oth_label=oth_label)
    color_legend = ax.legend(loc='best', fontsize=7, framealpha=0.9, title=legend_title)
    if markers is not None:
        # Shape is a second, independent channel, so it needs its own key -- drawn in neutral gray
        # so the swatch reads as "shape only" and is not mistaken for a color category.
        handles = [Line2D([], [], linestyle='none', marker=shape, color='#4d4d4d', markersize=5,
                          label=f'{label} (n={int(mask.sum()):,})') for mask, shape, label in shape_of]
        ax.add_artist(color_legend)
        ax.legend(handles=handles, loc='lower right', fontsize=7, framealpha=0.9, title='shape')
    ax.set_xlabel('UMAP-1')
    ax.set_ylabel('UMAP-2')
    ax.set_title(title, fontsize=title_fontsize)
    savefig(out_png, dpi=dpi)
    return {'n_points': int(len(categories)),
            'n_categories': int(pd.Series(categories).nunique()),
            'n_selected': len(sel['selected']), 'others_share': sel['others_share']}


def histogram_panels(
    values_by_label: dict,
    *,
    out_png: Union[str, Path],
    title: str,
    xlabel: str,
    ylabel: str = 'isolates',
    xlim: Optional[tuple] = None,
    xtick_step: Optional[float] = None,
    bins=None,
    label_colors: Optional[dict] = None,
    palette: Sequence[str] = ('#4c72b0', '#dd8452', '#d43d51', '#55a868'),
    dpi: int = 180,
    ) -> dict:
    """One numeric distribution per label, as stacked panels sharing an x-axis.

    The shared axis is what makes the panels comparable: a series that occupies a different part
    of the range sits visibly apart from the others rather than being rescaled to fill its own
    panel. Counts are per panel (not normalized), with each panel's n in its title.

    Args:
        values_by_label: {label: 1-D numeric values}; the panel order follows the dict. Empty
            series still get a panel, labeled as empty, so the layout matches across figures.
        out_png / title / xlabel / ylabel: figure destination and labels.
        xlim: `(min, max)` for every panel; either end may be None to keep the data's own bound.
        xtick_step: tick spacing along x (e.g. 5 for a year axis); None leaves matplotlib's.
        bins: bin edges or count for `numpy.histogram`; default is one bin per integer unit over
            the pooled range, which suits year data.
        label_colors: optional {label: color}; labels not present fall back to `palette` in order.

    Returns:
        {'labels': [...], 'n_by_label': {label: n}, 'bins': n_bins}.
    """
    series = {k: np.asarray(v, dtype=float) for k, v in values_by_label.items()}
    series = {k: v[~np.isnan(v)] for k, v in series.items()}
    pooled = np.concatenate([v for v in series.values() if len(v)]) if any(
        len(v) for v in series.values()) else None
    if pooled is None:
        raise ValueError('histogram_panels: every series is empty.')

    if bins is None:
        lo, hi = np.floor(pooled.min()), np.ceil(pooled.max())
        bins = np.arange(lo, hi + 2) - 0.5   # one bin per integer, centered on it
    edges = np.histogram_bin_edges(pooled, bins=bins)

    fig, axes = plt.subplots(len(series), 1, figsize=(11, 2.6 * len(series)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (i, (label, values)) in zip(axes, enumerate(series.items())):
        color = (label_colors or {}).get(label, palette[i % len(palette)])
        if len(values):
            counts, _ = np.histogram(values, bins=edges)
            ax.stairs(counts, edges, fill=True, color=color, alpha=0.8)
            ax.stairs(counts, edges, fill=False, color=color, linewidth=1.0)
        ax.set_title(f'{label} (n={len(values):,})', fontsize=10, fontweight='bold')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel(xlabel)

    # Applied to the last axis only: sharex=True propagates limits and ticks to the whole column.
    # The open end falls back to the bin range, not to get_xlim(), whose auto-padding would leave
    # empty axis past the data.
    left = edges[0] if xlim is None or xlim[0] is None else xlim[0]
    right = edges[-1] if xlim is None or xlim[1] is None else xlim[1]
    if xtick_step:  # ticks before the limits, so a tick past `right` cannot widen the axis
        first = np.ceil(left / xtick_step) * xtick_step
        ticks = np.arange(first, right + xtick_step, xtick_step)
        axes[-1].set_xticks(ticks[ticks <= right])
    axes[-1].set_xlim(left, right)

    fig.suptitle(title, fontsize=11)
    savefig(out_png, dpi=dpi)
    return {'labels': list(series), 'n_by_label': {k: int(len(v)) for k, v in series.items()},
            'bins': int(len(edges) - 1)}


def grouped_boxplot(
    ax,
    values: dict,
    *,
    groups: Sequence[str],
    categories: Sequence[str],
    category_colors: Optional[dict] = None,
    palette: Sequence[str] = ('#4c72b0', '#dd8452', '#55a868', '#d43d51'),
    group_width: float = 0.7,
    ) -> dict:
    """Draw one box per (group, category) on `ax`, placing each group's category boxes side by side.

    Each box's tick label is its category name. Each group name is printed once, centred below
    its group's category labels, so a single group gives a plain row of category boxes.

    Args:
        ax: matplotlib axes to draw on.
        values: {(group, category): 1-D numeric values}, one entry for every group and category.
            NaNs are dropped.
        groups: group order along the x-axis; group centres sit at 0, 1, 2, ...
        categories: box order within every group.
        category_colors: optional {category: color}; categories not present fall back to
            `palette` in order.
        palette: fallback box colors, indexed by category position.
        group_width: x-axis width shared by one group's boxes.

    Returns:
        {(group, category): number of non-NaN values in that box}.
    """
    box_width = group_width / len(categories)
    offsets = (np.arange(len(categories)) - (len(categories) - 1) / 2) * box_width

    data, positions, tick_labels, colors, counts = [], [], [], [], {}
    for g, group in enumerate(groups):
        for c, category in enumerate(categories):
            box = np.asarray(values[(group, category)], dtype=float)
            box = box[~np.isnan(box)]
            data.append(box)
            positions.append(g + offsets[c])
            tick_labels.append(str(category))
            colors.append((category_colors or {}).get(category, palette[c % len(palette)]))
            counts[(group, category)] = int(len(box))

    artists = ax.boxplot(data, positions=positions, widths=box_width * 0.85,
                         tick_labels=tick_labels, patch_artist=True,
                         medianprops={'color': 'black'},
                         flierprops={'markersize': 2, 'alpha': 0.5})
    for patch, color in zip(artists['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    # A second x-axis at the same spine carries the group names, padded below the category labels.
    group_axis = ax.secondary_xaxis('bottom')
    group_axis.set_xticks(range(len(groups)), labels=[str(g) for g in groups])
    group_axis.tick_params(length=0, pad=18)
    group_axis.spines['bottom'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)
    return counts


def numbered_row_labels(labels: Sequence[str]) -> list[str]:
    """Number row labels in their input order and align the starts of their names.

    Args:
        labels: names in display order.

    Returns:
        Labels with one-based numbers padded with digit-width spaces.
    """
    width = len(str(len(labels)))
    numbered = [f"{str(number).ljust(width, ' ')} {label}"
                for number, label in enumerate(labels, start=1)]
    return numbered


def left_align_y_tick_labels(ax) -> None:
    """Align y tick labels to a shared left edge outside the plot.

    Args:
        ax: Matplotlib axes with its y tick labels already set.

    Returns:
        None. Updates the tick padding and alignment on ax.
    """
    labels = ax.get_yticklabels()
    if not labels:
        return
    fig = ax.figure
    fig.canvas.draw()
    width = max(label.get_window_extent().width for label in labels)
    pad = ax.yaxis.get_major_ticks()[0].get_pad()
    ax.tick_params(axis='y', pad=pad + width * 72 / fig.dpi)
    plt.setp(labels, ha='left')


def annotated_heatmap(
    matrix,
    *,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    out_png: Union[str, Path],
    title: str,
    xlabel: str = '',
    ylabel: str = '',
    cbar_label: str = '',
    cmap: str = 'RdYlGn',
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    value_fmt: str = '{:.2f}',
    annotate: bool = True,
    row_fontsize: int = 8,
    title_fontsize: int = 11,
    nan_color: str = '#dcdcdc',
    dpi: int = 180,
    figsize: Optional[tuple] = None,
    cell_text=None,
    blank_mask=None,
    blank_color: str = 'white',
    cell_fontsize: int = 7,
    col_rotation: float = 0,
    aspect: Union[str, float] = 'auto',
    norm=None,
    separator_before_column: Optional[int] = None,
    left_align_rows: bool = False,
    cbar_ticks: Optional[Sequence[float]] = None,
    separator_before_row: Optional[Union[int, Mapping[int, float]]] = None,
    cbar_format: Optional[str] = None,
    ) -> None:
    """Annotated 2-D heatmap (imshow + per-cell value text + colorbar) for a labeled metric grid.

    Shared primitive for `(row x col)` metric matrices -- e.g. a (regime x threshold) TNR grid.
    The caller supplies ALL text (title, axis labels, cbar_label) and the cell `value_fmt`, so one
    primitive serves many metrics/axes. `matrix` is shaped `(len(row_labels), len(col_labels))`;
    NaN cells are drawn in `nan_color` and left un-annotated (the metric is undefined there). Cell
    text color adapts to the cell's luminance so values stay legible on dark and light cells.
    Saves to `out_png` (parent dirs created).

    Two options serve a triangular matrix, such as one cell per unordered pair. `cell_text`
    replaces each cell's formatted value with caller-written text (for example a mean and, on the
    next line, its SD), while the cell is still colored by `matrix`. `blank_mask` marks cells that
    are not part of the grid at all: they are painted `blank_color` with no text, which keeps them
    apart from NaN cells, whose value exists but is undefined.

    Args:
        cell_text: same shape as `matrix`, one string per cell; an empty string leaves the cell
            without text. None writes `value_fmt` of each value.
        blank_mask: same shape as `matrix`, True for cells to leave blank; None for none.
        col_rotation: degrees to rotate the column labels by; 0 leaves them horizontal. A grid
            with many columns needs it, because long labels otherwise run into each other.
        blank_color: fill of the blank cells.
        cell_fontsize: font size of the cell text.
        aspect: passed to `imshow`. 'auto' stretches cells to fill the figure; 'equal' keeps
            them square; a number sets each cell's height as a fraction of its width.
        norm: a matplotlib `Normalize`, such as `LogNorm`, that maps values to colors; when set,
            leave `vmin` and `vmax` as None and give the limits to the norm. A value the norm
            cannot map, such as 0 under `LogNorm`, is drawn in `nan_color` but still annotated.
        separator_before_column: zero-based index of the column preceded by a thin white line.
        left_align_rows: align row labels to a shared left edge outside the grid.
        cbar_ticks: explicit positions for colorbar ticks, or None for automatic ticks.
        separator_before_row: zero-based row index or mapping of indices to white line widths in points.
        cbar_format: format string for colorbar tick labels, or None for automatic formatting.
    """
    m = np.asarray(matrix, dtype=float)
    if m.shape != (len(row_labels), len(col_labels)):
        raise ValueError(f"annotated_heatmap: matrix shape {m.shape} != "
                         f"(rows={len(row_labels)}, cols={len(col_labels)}).")
    blank = np.zeros(m.shape, dtype=bool) if blank_mask is None else np.asarray(blank_mask, bool)
    if blank.shape != m.shape:
        raise ValueError(f"annotated_heatmap: blank_mask shape {blank.shape} != {m.shape}.")
    if cell_text is not None and np.asarray(cell_text, dtype=object).shape != m.shape:
        raise ValueError(f"annotated_heatmap: cell_text shape "
                         f"{np.asarray(cell_text, dtype=object).shape} != {m.shape}.")
    nrow, ncol = m.shape
    if separator_before_column is not None and not 0 < separator_before_column < ncol:
        raise ValueError('annotated_heatmap: separator must be between two columns.')
    if isinstance(separator_before_row, Mapping):
        row_lines = separator_before_row
    elif separator_before_row is None:
        row_lines = {}
    else:
        row_lines = {separator_before_row: 1.2}
    if any(not 0 < index < nrow for index in row_lines):
        raise ValueError('annotated_heatmap: separator must be between two rows.')
    if figsize is None:
        figsize = (max(4.0, 1.15 * ncol + 2.5), max(3.0, 0.52 * nrow + 1.6))
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(nan_color)

    fig, ax = plt.subplots(figsize=figsize)
    masked = np.ma.masked_invalid(m)
    im = ax.imshow(masked, cmap=cmap_obj, norm=norm, vmin=vmin, vmax=vmax, aspect=aspect)
    ax.set_xticks(range(ncol))
    ax.set_xticklabels(col_labels, rotation=col_rotation,
                       ha='right' if col_rotation else 'center',
                       rotation_mode='anchor' if col_rotation else None)
    ax.set_yticks(range(nrow))
    ax.set_yticklabels(row_labels, fontsize=row_fontsize)
    if left_align_rows:
        left_align_y_tick_labels(ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=title_fontsize)

    # Blank cells are painted over, so whatever value or NaN sits under them is never shown.
    for i, j in zip(*np.nonzero(blank)):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=blank_color,
                                   edgecolor='none', zorder=2))

    if annotate:
        rgba = cmap_obj(im.norm(masked))  # per-cell colors -> luminance-based text color
        for i in range(nrow):
            for j in range(ncol):
                if np.isnan(m[i, j]) or blank[i, j]:
                    continue
                text = value_fmt.format(m[i, j]) if cell_text is None else cell_text[i][j]
                if not text:
                    continue
                r, g, b = rgba[i, j, :3]
                lum = 0.299 * r + 0.587 * g + 0.114 * b
                ax.text(j, i, text, ha='center', va='center', zorder=3,
                        fontsize=cell_fontsize, color='black' if lum > 0.55 else 'white')

    if separator_before_column is not None:
        ax.axvline(separator_before_column - 0.5, color='white', linewidth=1.2, zorder=4)
    for index, width in row_lines.items():
        ax.axhline(index - 0.5, color='white', linewidth=width, zorder=4)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=cbar_ticks,
                        format=cbar_format)
    if cbar_label:
        cbar.set_label(cbar_label)
    savefig(out_png, dpi=dpi)


def umap_panels(
    X,
    groups: Sequence,
    *,
    out_png: Union[str, Path],
    title: str,
    group_colors: Optional[dict] = None,
    order: Optional[Sequence] = None,
    classes: Optional[Sequence] = None,
    class_colors: Optional[dict] = None,
    show_background: bool = True,
    palette='tab10',
    metric: str = 'cosine',
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    seed: int = 42,
    background_color: str = '#d9d9d9',
    point_size: float = 12.0,
    background_size: float = 4.0,
    alpha: Optional[float] = 0.6,
    ncols: int = 2,
    title_fontsize: int = 10,
    dpi: int = 200,
    ) -> dict:
    """One panel per group on shared UMAP coordinates, optionally with the other groups in gray.

    A single scatter draws its groups in sequence, so wherever two groups coincide the later one
    hides the earlier and the picture reports draw order as much as data. Giving each group its own
    panel removes that: every point is visible in the panel that owns it, and the panels compare
    directly because the embedding is fitted once and shared.

    Args:
      X: (N, D) features, or (N, 2) coordinates to use as they are.
      groups: per-point group name; one panel per distinct value.
      out_png: file to write.
      title: figure title, above the grid.
      group_colors: group -> color, pinned so a group keeps its color across figures. Unused
          when `classes` is given.
      order: panel order; a group it does not name gets no panel. Defaults to the `group_colors`
          order when that is given, and to descending count otherwise.
      classes: optional per-point second label. When given, each panel colors its own points by
          class from `class_colors`, instead of in one group color.
      class_colors: class -> color; required with `classes`, and it must name every class. The
          classes are drawn in its order, so the last one is on top where points coincide.
      show_background: draw the points outside the panel's group in gray, behind its own.
      palette: colormap for groups `group_colors` does not name.
      metric / n_neighbors / min_dist / seed: passed to UMAP when `X` needs reducing.
      background_color / background_size: color and marker size of the gray points.
      point_size: marker size for the panel's own points.
      alpha: point opacity.
      ncols: panels per row.
      title_fontsize / dpi: figure title size and output resolution.

    Returns:
      `{'n_points', 'n_panels', 'counts'}`, `counts` being the size of each group.

    Raises:
      ValueError: `classes` holds a class that `class_colors` does not name.
    """
    from .dim_reduction_utils import compute_umap_reduction  # lazy: pulls in umap/numba

    X = np.asarray(X)
    groups = np.asarray(groups)
    if classes is not None:
        classes = np.asarray(classes)
        unnamed = sorted(set(classes) - set(class_colors or {}))
        if unnamed:
            raise ValueError(f'umap_panels: class_colors does not name classes {unnamed}.')
    xy = X if (X.ndim == 2 and X.shape[1] == 2) else compute_umap_reduction(
        X, n_components=2, n_neighbors=n_neighbors, min_dist=min_dist,
        metric=metric, random_state=seed)[0]

    counts = pd.Series(groups).value_counts()
    names = list(order or group_colors or counts.index)
    names = [n for n in names if n in set(counts.index)]
    cmap = plt.get_cmap(palette) if isinstance(palette, str) else None
    colors = {n: (group_colors or {}).get(n, cmap(i % cmap.N) if cmap else '#4c72b0')
              for i, n in enumerate(names)}

    nrows = -(-len(names) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.0 * ncols, 5.4 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    flat = axes.ravel()
    for ax, name in zip(flat, names):
        own = groups == name
        background_handles = []
        if show_background:
            # A single other group is named; several are counted.
            others = [n for n in names if n != name]
            bg_name = others[0] if len(others) == 1 else f'Other {len(others)} groups'
            bg_label = f'{bg_name} (n={int((~own).sum()):,})'
            background_handles.append(ax.scatter(xy[~own, 0], xy[~own, 1], s=background_size,
                                                 c=background_color, linewidths=0,
                                                 rasterized=True, alpha=alpha, label=bg_label))
        if classes is None:
            fills = [(own, colors[name], name)]
        else:
            fills = [(own & (classes == c), color, c) for c, color in class_colors.items()]
        own_handles = [ax.scatter(xy[mask, 0], xy[mask, 1], s=point_size, color=color,
                                  linewidths=0, rasterized=True, alpha=alpha,
                                  label=f'{label} (n={int(mask.sum()):,})')
                       for mask, color, label in fills]
        ax.set_title(f'{name} (n={int(own.sum()):,})', fontsize=title_fontsize)
        # The panel's own points first, so the legend reads in the order of the title.
        ax.legend(handles=own_handles + background_handles, loc='upper right', fontsize=8,
                  markerscale=2, framealpha=0.9)
    for ax in flat[len(names):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel('UMAP-1')
    for row in axes:
        row[0].set_ylabel('UMAP-2')

    fig.suptitle(title, fontsize=title_fontsize + 1)
    fig.tight_layout()
    savefig(out_png, dpi=dpi)
    return {'n_points': int(len(groups)), 'n_panels': len(names),
            'counts': {str(k): int(v) for k, v in counts.items()}}
