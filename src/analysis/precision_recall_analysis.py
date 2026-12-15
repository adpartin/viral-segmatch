"""Export the manuscript's paired examples from the saved overall test scores.

Run from the project root with python -m src.analysis.precision_recall_analysis
--run_manifest <training_run_manifest.json> --out_dir <new report directory>.
"""
import argparse
import json
import sys
from pathlib import Path
from shutil import copyfile

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve

from src.analysis.aggregate_allpairs_results import write_report_info
from src.analysis.analyze_stage4_train import plot_confusion_matrix
from src.analysis.metadata_group_report import subset_metrics
from src.utils.experiment_utils import file_sha256

PAIRS = ("PB2-PB1", "PB2-M1")
PANELS = ("prob_dist", "pr_curve", "conf_matrix")
THRESHOLD = 0.5
BINS = np.linspace(0, 1, 41)
INK, BLUE, ORANGE, PURPLE = "#162F46", "#006E83", "#C55416", "#773589"
STYLE = {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#758897",
         "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2, "ytick.major.size": 2,
         "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
         "axes.linewidth": .55, "axes.spines.right": False, "axes.spines.top": False}


def read_folds(folds):
    """Read five test sets and verify the plotted values against each saved evaluation.

    Args:
        folds: Fold entries for a single schema pair in the training manifest.

    Returns:
        Per-fold counts and scores, class histograms, PR curves and input provenance.
    """
    if sorted(folds) != list("01234"):
        raise ValueError("Expected folds 0 through 4.")
    edges = BINS.copy()
    # The classifier labels exact ties as negative.
    mid = len(edges) // 2
    edges[mid] = np.nextafter(THRESHOLD, 1.)
    rows, histograms, curves, sources = [], [], [], []
    for f in sorted(folds):
        folder = Path(folds[f]["model_dir"])
        path = folder / "test_predicted.csv"
        info = json.loads((folder / "training_info.json").read_text())
        saved = json.loads((folder / "metrics_summary.json").read_text())["test"]
        data = pd.read_csv(path, usecols=["label", "pred_prob", "pred_label"], keep_default_na=False)
        y, score = data["label"].to_numpy(), data["pred_prob"].to_numpy()
        if (info["optimal_threshold"] != THRESHOLD or set(y) != {0, 1} or y.mean() != .5
                or not np.all((score >= 0) & (score <= 1))
                or not np.array_equal(score > THRESHOLD, data["pred_label"])):
            raise ValueError(f"Invalid test data or threshold in {folder}")
        metrics = subset_metrics(data, THRESHOLD)
        for key in ("precision", "recall", "auc_pr"):
            if not np.isclose(metrics[key], saved[key], atol=1e-9, rtol=0):
                raise ValueError(f"{folder.name} disagrees with its saved {key}")
        precision, recall, thresholds = precision_recall_curve(y, score)
        k = np.searchsorted(thresholds, THRESHOLD, side="right")
        np.testing.assert_allclose([precision[k], recall[k]], [metrics["precision"], metrics["recall"]])
        counts = np.array([np.histogram(score[y == label], bins=edges)[0] for label in (0, 1)])
        np.testing.assert_array_equal(counts[:, :mid].sum(axis=1), [metrics["tn"], metrics["fn"]])
        histograms.append(100 * counts / counts.sum(axis=1, keepdims=True))
        curves.append((recall, precision))
        rows.append({"fold": int(f), **metrics})
        sources.append({"path": str(path), "sha256": file_sha256(path), "seed": info["seed"]})
    return pd.DataFrame(rows), np.mean(histograms, axis=0), curves, sources


def draw_panel(ax, kind, data):
    """Draw one plot in the supplied axes using the same layout for both exports.

    Args:
        ax: Matplotlib axes.
        kind: One of PANELS.
        data: Output of read_folds for one column.

    Returns:
        None.
    """
    folds, hist, curves, _ = data
    if kind == "conf_matrix":
        plot_confusion_matrix(fold_counts=folds, aggregation="mean", normalize="true",
                              display="percent", ax=ax, positive_first=False)
        ax.set_xticklabels(["Neg", "Pos"])
        ax.set_yticklabels(["Neg", "Pos"])
        ax.tick_params(length=0, labelrotation=0)
        ax.set_ylabel("Label")
        return
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DAE2E8", lw=.5)
    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.tick_params(axis="x", labelsize=7)
    if kind == "prob_dist":
        for values, color in zip(hist, (ORANGE, BLUE)):
            ax.stairs(values, BINS, lw=0, color=color, fill=True, alpha=.25)
            ax.stairs(values, BINS, lw=.95, color=color)
        ax.axvline(THRESHOLD, color=PURPLE, ls="--", lw=.95)
        ax.set_ylim(0, 35)
        ax.set_yticks([0, 10, 20, 30])
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_ylabel("Share of class")
        ax.set_xlabel("Predicted probability")
        return
    ax.axhline(.5, color="#758897", ls="--", lw=.75)
    for recall, precision in curves:
        ax.step(recall, precision, where="post", color=BLUE, alpha=.65, lw=.65)
    ax.scatter(folds.recall, folds.precision, marker="o", facecolor=PURPLE, edgecolor="black",
               linewidth=.5, s=17, zorder=4)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.set_ylabel("Precision")
    ax.set_xlabel("Recall")
    ax.text(.07, .30, f"AUC-PR={folds.auc_pr.mean():.3f}", color=BLUE, fontsize=8)
    ax.text(.51, .30, f"Precision={folds.precision.mean():.3f}", color="#333333", fontsize=8)
    ax.text(.51, .11, f"Recall={folds.recall.mean():.3f}", color="#333333", fontsize=8)


def draw_legend(fig, kind=None):
    """Place a shared legend above the combined plots or an individual plot."""
    handles = []
    if kind in (None, "prob_dist"):
        handles += [Patch(color=ORANGE, label="Negatives"), Patch(color=BLUE, label="Positives")]
    if kind in (None, "pr_curve"):
        handles.append(Line2D([], [], color=BLUE, lw=1, label="Five test folds"))
    if kind != "conf_matrix":
        handles.append(Line2D([], [], color=PURPLE, lw=.95, ls="--" if kind != "pr_curve" else "none",
                              marker="o" if kind != "prob_dist" else None, ms=4, mfc=PURPLE,
                              mec="black", mew=.5, label="Threshold 0.5"))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .95 if kind is None else .88),
                   ncol=len(handles), handlelength=1.4, handletextpad=.5, columnspacing=1.6,
                   borderaxespad=0, frameon=False, fontsize=7.5 if kind is None else 7)

def export_figures(results, out):
    """Write the combined PDF and PNG plus one vector PDF per panel.

    Args:
        results: Mapping from schema pair to read_folds output.
        out: New report directory.

    Returns:
        None.
    """
    (out / "panels").mkdir()
    if max(data[1].max() for data in results.values()) > 35:
        raise ValueError("Increase the shared histogram scale before exporting.")
    fig = plt.figure(figsize=(180/25.4, 155/25.4))
    draw_legend(fig)
    for col, (pair, data) in enumerate(results.items()):
        origin = 90 * col
        fig.text((origin + 50) / 180, .976, pair, ha="center", va="center", weight="bold", fontsize=10)
        for row, kind in enumerate(PANELS):
            top, height = [(17, 34), (66, 34), (116, 26)][row]
            left, width = (28, 48) if row == 2 else (16, 70)
            ax = fig.add_axes([(origin+left)/180, (155-top-height)/155, width/180, height/155])
            draw_panel(ax, kind, data)
            letter = "abcdef"[row*2+col]
            fig.text((origin+1.5)/180, 1-(top-2)/155, f"({letter})", weight="bold", fontsize=9)
            single = plt.figure(figsize=(100/25.4, (height+30)/25.4))
            single.suptitle(pair, y=.98, fontsize=10, weight="bold")
            draw_legend(single, kind)
            panel = single.add_axes([(left+5)/100, 12/(height+30), width/100, height/(height+30)])
            draw_panel(panel, kind, data)
            stem = pair.lower().replace("-", "_")
            single.savefig(out / "panels" / f"{stem}_{kind}.pdf", bbox_inches="tight", pad_inches=.06)
            plt.close(single)
    fig.savefig(out / "precision_recall_analysis.pdf")
    fig.savefig(out / "precision_recall_analysis.png", dpi=600)
    plt.close(fig)


def main():
    """Create a fresh report for the two manuscript examples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_manifest", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error(f"Choose a new report directory. {args.out_dir} already exists.")
    manifest = json.loads(args.run_manifest.read_text())
    results = {p: read_folds(manifest["pairs"][p.lower().replace("-", "_")]["folds"]) for p in PAIRS}
    out = args.out_dir
    out.mkdir(parents=True)
    with mpl.rc_context(STYLE):
        export_figures(results, out)
    expected = [out / f"precision_recall_analysis.{ext}" for ext in ("pdf", "png")]
    expected.extend(out / "panels" / f"{p.lower().replace('-', '_')}_{kind}.pdf" for p in PAIRS for kind in PANELS)
    if not all(path.stat().st_size for path in expected):
        raise RuntimeError("Empty figure output")
    scores = pd.concat([data[0].assign(pair=pair) for pair, data in results.items()])
    scores.to_csv(out / "fold_metrics.csv", index=False)
    sources = out / "plot_sources"
    sources.mkdir()
    for source in (Path(__file__), Path(__file__).with_name("analyze_stage4_train.py")):
        copyfile(source, sources / source.name)
    inputs = {"run_manifest": str(args.run_manifest), "manifest_sha256": file_sha256(args.run_manifest),
              "threshold": THRESHOLD, "bin_edges": BINS.tolist(), "aggregation": "mean of per-fold row percentages",
              "predictions": {pair: data[3] for pair, data in results.items()}, "plot_seed": None}
    write_report_info(out, inputs, command=[sys.executable, "-m", "src.analysis.precision_recall_analysis", *sys.argv[1:]])
    print(f"Wrote {len(expected)} figure files to {out}")


if __name__ == "__main__":
    main()
