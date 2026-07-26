import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_analysis_summary_contract() -> None:
    summary = json.loads(
        (PROJECT_ROOT / "results" / "analysis_summary.json").read_text()
    )
    assert summary["raw_rows"] == 1433
    assert summary["raw_columns"] == 63
    assert summary["analysis_rows"] == 1146
    assert summary["self_employed_excluded"] == 287
    assert summary["cluster_input_questions"] == 21
    assert summary["one_hot_features"] == 78
    assert summary["selected_algorithm"] == "k-means"
    assert summary["selected_k"] == 2
    assert sum(summary["cluster_sizes"].values()) == 1146
    assert summary["pca_variance_retained"] >= 0.90
    assert summary["seed_stability_mean_ari"] >= 0.99


def test_selected_model_is_best_silhouette_candidate() -> None:
    metrics = pd.read_csv(PROJECT_ROOT / "results" / "model_comparison.csv")
    selected = metrics.loc[
        metrics["algorithm"].eq("k-means") & metrics["k"].eq(2)
    ].iloc[0]
    assert selected["silhouette"] == metrics["silhouette"].max()
    assert selected["minimum_cluster_share"] >= 0.40


def test_expected_figures_exist() -> None:
    expected = {
        "01_missingness.png",
        "02_cohort_overview.png",
        "03_model_comparison.png",
        "04_cluster_sizes.png",
        "05_pca_clusters.png",
        "06_cluster_profiles.png",
        "07_mds_sensitivity.png",
    }
    actual = {path.name for path in (PROJECT_ROOT / "figures").glob("*.png")}
    assert expected <= actual

