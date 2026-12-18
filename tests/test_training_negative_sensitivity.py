"""Regression tests for the redraw report and the sensitivity figure."""
import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import aggregate_allpairs_results as aggregate
from src.analysis import host_subtype_performance as performance
from src.analysis.training_negative_sensitivity import PAIR_LABELS, figure_rows, marker_offsets


@pytest.fixture
def redraw(tmp_path, monkeypatch):
    """Create two folds with distinct mean scores and within-fold spreads."""
    from src.models import baseline_fits

    seeds = [0, 1, 2]
    paths = {str(seed): {"model_dir": str(tmp_path)} for seed in seeds}
    folds = {str(i): {"redraw_dir": str(tmp_path), "seeds": paths} for i in range(2)}
    plan = {"analysis_dir": str(tmp_path), "folds": folds}
    run = {"seeds": seeds, "pairs": {"p": plan}}
    dataset = {"code": {"commit": "example"}, "n_folds": 2, "datasets": {"p": {}}}
    monkeypatch.setattr(aggregate, "_load_run_manifests", lambda path: (run, dataset))
    monkeypatch.setattr(aggregate, "_pair_labels", lambda data: {"p": (PAIR_LABELS[0], "example")})
    monkeypatch.setattr(baseline_fits, "REQUIRED_FIT_OUTPUTS", [])
    counts = {"max_negative_pairs_shared_by_two_draws": 0, "negative_pairs_in_multiple_draws": 0}
    (tmp_path / "redraw_summary.json").write_text(json.dumps(counts))
    pd.DataFrame({
        "fold": [0, 0, 0, 1, 1, 1], "seed": seeds * 2,
        "auc_pr": [0.89, 0.90, 0.91, 0.55, 0.60, 0.65],
        "f1_macro": [0.80, 0.80, 0.80, 0.60, 0.65, 0.70],
    }).to_csv(tmp_path / "test_metrics_by_seed.csv", index=False)
    pd.DataFrame([
        (fold, score, label, value)
        for fold in range(2) for score in ("prob", "logit")
        for label, value in (("negative", 0.08), ("positive", 0.05))
    ], columns=["fold", "score", "class", "median_sd"]).to_csv(tmp_path / "per_pair_sd_by_class.csv", index=False)
    return tmp_path


def test_draws_use_sample_sd_inside_each_fold(redraw):
    table, failures = aggregate.redraw_run_table(redraw, False)
    assert not failures
    np.testing.assert_allclose(table["auc_pr_sd_draws"], [0.01, 0.05])
    np.testing.assert_allclose(table["auc_pr_mean_draws"], [0.90, 0.60])
    pairs, summary = aggregate.summarize_redraws(table)
    assert pairs.iloc[0]["auc_pr_mean"] == pytest.approx(0.75)
    assert pairs.iloc[0]["auc_pr_mean_within_fold_sd"] == pytest.approx(0.03)
    assert summary["within_fold_sd"]["f1_macro"]["median"] == pytest.approx(0.025)
    assert summary["median_probability_sd"]["median_negative_minus_positive"] == pytest.approx(0.03)


@pytest.mark.parametrize("file,change", [
    ("test_metrics_by_seed.csv", "missing"),
    ("test_metrics_by_seed.csv", "nonfinite"),
    ("per_pair_sd_by_class.csv", "duplicate"),
])
def test_invalid_inputs_fail(redraw, file, change):
    path = redraw / file
    frame = pd.read_csv(path)
    if change == "missing":
        frame = frame.iloc[1:]
    elif change == "nonfinite":
        frame.loc[0, "auc_pr"] = np.inf
    else:
        frame = pd.concat([frame, frame.iloc[[0]]])
    frame.to_csv(path, index=False)
    _, failures = aggregate.redraw_run_table(redraw, False)
    assert failures


def test_overall_distribution_keeps_all_folds(redraw):
    table, _ = aggregate.redraw_run_table(redraw, False)
    second = table.copy()
    second["Schema pair"] = PAIR_LABELS[1]
    second["auc_pr_sd_draws"] = [0.02, 0.13]
    second["median_prob_sd_draws_neg"] = [0.01, 0.05]
    _, summary = aggregate.summarize_redraws(pd.concat([table, second], ignore_index=True))
    assert summary["within_fold_sd"]["auc_pr"] == pytest.approx({
        "min": 0.01, "q1": 0.0175, "median": 0.035, "q3": 0.07, "max": 0.13,
    })
    assert summary["median_probability_sd"] == pytest.approx({
        "negative_higher": 2, "positive_higher": 1, "equal": 1, "median_negative_minus_positive": 0.015,
    })


def test_figure_keeps_ids_and_matches_reference_by_label():
    folds = pd.DataFrame([
        (name, fold, 10, 0.6 + i / 100, fold / 100)
        for i, name in enumerate(PAIR_LABELS) for fold in range(5)
    ], columns=["Schema pair", "fold", "n_draws", "auc_pr_mean_draws", "auc_pr_sd_draws"])
    pairs = folds.groupby("Schema pair")["auc_pr_mean_draws"].mean().reset_index(name="auc_pr_mean")
    pairs["auc_pr_mean_within_fold_sd"] = 0.02
    reference = pd.DataFrame({"pair": PAIR_LABELS, "single_group_sd": np.arange(28) / 100})
    rows = figure_rows(folds.iloc[::-1], pairs, reference)
    assert rows["pair_id"].tolist() == list(range(28, 0, -1))
    assert rows.iloc[0]["single_group_sd"] == pytest.approx(0.27)
    assert rows.iloc[0]["fold_sd_4"] == pytest.approx(0.04)
    with pytest.raises(ValueError, match="five folds"):
        figure_rows(folds.iloc[1:], pairs, reference)
    pairs.loc[0, "auc_pr_mean"] += 0.01
    with pytest.raises(ValueError, match="disagree"):
        figure_rows(folds, pairs, reference)


def test_nearby_markers_are_separated():
    offsets = marker_offsets(np.array([0.04, 0.01, 0.04, 0.03, 0.02, 0.0401]), 0.001)
    assert len(set(offsets[[0, 2, 5]])) == 3
    assert max(abs(offsets)) < 0.5
    assert offsets[1] == 0


def test_figure_order_uses_unrounded_scores_and_original_ids(monkeypatch, tmp_path):
    index = pd.MultiIndex.from_product([PAIR_LABELS, performance.COLUMNS], names=['pair', 'host_subtype'])
    summary = pd.DataFrame({'auc_pr_mean': 0.75, 'auc_pr_sd': 0.01}, index=index)
    top = [p for p in PAIR_LABELS if not {'M1', 'NS1'}.intersection(p.split('-'))]
    for p in top:
        summary.loc[(p, 'Overall'), 'auc_pr_mean'] = 0.89
    summary.loc[(top[-1], 'Overall'), 'auc_pr_mean'] = 0.8901
    summary.loc[(top[-1], 'Human H1N1'), 'auc_pr_mean'] = 0.74
    summary = summary.iloc[::-1]
    order = performance.overall_pair_order(summary)
    assert order[:15] == [top[-1], *top[:-1]]
    assert performance.pair_separator(order) == 15
    assert performance.pair_separator(PAIR_LABELS) is None
    plotted = {}
    monkeypatch.setattr(performance, 'annotated_heatmap',
                        lambda values, **kwargs: plotted.update(values=values, **kwargs))
    performance.plot_auc_pr(summary, tmp_path / 'scores.png')
    assert plotted['row_labels'][0].split() == ['23', 'NP-NA']
    assert plotted['row_labels'][-1] == 'Median'
    assert plotted['separator_before_row'][15] < plotted['separator_before_row'][28]
    assert plotted['values'][0, 0] == 0.74
    assert plotted['values'][0, -1] == 0.8901
    assert plotted['values'][-1, -1] == 0.89
