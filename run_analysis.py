from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.manifold import MDS, trustworthiness
from sklearn.metrics import pairwise_distances

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mental_health_analysis.config import (  # noqa: E402
    CLUSTER_FEATURES,
    FIGURES_DIR,
    INTERIM_DIR,
    PROCESSED_DIR,
    PROFILE_FEATURES,
    RANDOM_SEED,
    RAW_DATA,
    RESULTS_DIR,
)
from mental_health_analysis.data import load_raw, prepare_analysis_cohort  # noqa: E402
from mental_health_analysis.modeling import (  # noqa: E402
    choose_kmeans_k,
    encode_features,
    evaluate_candidates,
    fit_final_model,
    reduce_features,
    seed_stability,
)
from mental_health_analysis.plots import (  # noqa: E402
    configure,
    save_cluster_sizes,
    save_cohort_overview,
    save_mds_projection,
    save_missingness,
    save_model_comparison,
    save_pca_projection,
    save_profile_heatmap,
)
from mental_health_analysis.profiling import (  # noqa: E402
    cluster_profile,
    demographic_summary,
)


def ensure_directories() -> None:
    for directory in (INTERIM_DIR, PROCESSED_DIR, FIGURES_DIR, RESULTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ensure_directories()
    configure()

    raw = load_raw(RAW_DATA)
    missingness = (
        raw.isna()
        .mean()
        .sort_values(ascending=False)
        .rename("missing_share")
        .to_frame()
        .reset_index(names="feature")
    )
    missingness.to_csv(RESULTS_DIR / "raw_missingness.csv", index=False)
    save_missingness(missingness, FIGURES_DIR / "01_missingness.png")

    cohort = prepare_analysis_cohort(raw)
    save_cohort_overview(cohort, FIGURES_DIR / "02_cohort_overview.png")
    model_frame = cohort[CLUSTER_FEATURES].copy()
    encoded, encoder = encode_features(model_frame)
    reduced, pca = reduce_features(encoded)

    metrics = evaluate_candidates(reduced)
    selected_k = choose_kmeans_k(metrics)
    model, raw_labels = fit_final_model(reduced, selected_k)
    stability = seed_stability(reduced, selected_k)

    # Canonicalize arbitrary cluster identifiers by descending workplace-support
    # score so figures and tables retain the same semantic ordering.
    preliminary_profile = cluster_profile(cohort, raw_labels)
    support_indicators = [
        "benefits",
        "care_options",
        "formal_discussion",
        "resources",
        "anonymity",
        "mh_consequence",
        "coworker_comfort",
        "supervisor_comfort",
        "health_parity",
        "observed_consequence",
        "career_harm",
        "coworker_stigma",
    ]
    support_scores = preliminary_profile.loc[support_indicators].mean(axis=0)
    semantic_order = support_scores.sort_values(ascending=False).index.tolist()
    label_mapping = {
        int(original): int(canonical)
        for canonical, original in enumerate(semantic_order)
    }
    labels = np.array([label_mapping[int(label)] for label in raw_labels])

    metrics.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    save_model_comparison(metrics, selected_k, FIGURES_DIR / "03_model_comparison.png")
    save_cluster_sizes(labels, FIGURES_DIR / "04_cluster_sizes.png")
    save_pca_projection(
        reduced[:, :2],
        labels,
        pca.explained_variance_ratio_,
        FIGURES_DIR / "05_pca_clusters.png",
    )

    profile = cluster_profile(cohort, labels)
    demographics = demographic_summary(cohort, labels)
    profile.to_csv(RESULTS_DIR / "cluster_profile.csv")
    demographics.to_csv(RESULTS_DIR / "demographic_summary.csv")
    save_profile_heatmap(profile, FIGURES_DIR / "06_cluster_profiles.png")
    profile_difference = (
        profile.max(axis=1).sub(profile.min(axis=1)).sort_values(ascending=False)
    )
    profile_difference.rename("maximum_cluster_gap").to_csv(
        RESULTS_DIR / "profile_differences.csv"
    )

    assignments = cohort[
        [
            "respondent_id",
            "age_clean",
            "gender_group",
            "country",
            "work_country",
        ]
    ].copy()
    assignments["cluster"] = labels + 1
    assignments["pc1"] = reduced[:, 0]
    assignments["pc2"] = reduced[:, 1]
    assignments.to_csv(PROCESSED_DIR / "cluster_assignments_private.csv", index=False)

    # MDS is computed on a deterministic, balanced sample to provide a nonlinear
    # sensitivity visualization without turning it into the selection criterion.
    rng = np.random.default_rng(RANDOM_SEED)
    sample_indices = []
    for cluster in np.unique(labels):
        candidates = np.flatnonzero(labels == cluster)
        sample_indices.extend(
            rng.choice(candidates, size=min(200, len(candidates)), replace=False)
        )
    sample_indices = np.array(sorted(sample_indices))
    mds = MDS(
        n_components=2,
        metric=True,
        n_init=2,
        max_iter=150,
        eps=1e-4,
        random_state=RANDOM_SEED,
        normalized_stress="auto",
        n_jobs=1,
    )
    mds_projection = mds.fit_transform(reduced[sample_indices])
    sampled_labels = labels[sample_indices]
    save_mds_projection(
        mds_projection,
        sampled_labels,
        FIGURES_DIR / "07_mds_sensitivity.png",
    )
    high_dimensional_distances = pairwise_distances(reduced[sample_indices])
    low_dimensional_distances = pairwise_distances(mds_projection)
    normalized_mds_stress = float(
        np.sqrt(
            np.square(high_dimensional_distances - low_dimensional_distances).sum()
            / np.square(high_dimensional_distances).sum()
        )
    )
    pca_2d_trustworthiness = float(
        trustworthiness(reduced, reduced[:, :2], n_neighbors=10)
    )
    mds_2d_trustworthiness = float(
        trustworthiness(
            reduced[sample_indices],
            mds_projection,
            n_neighbors=10,
        )
    )
    pd.DataFrame(
        {
            "respondent_id": cohort.iloc[sample_indices]["respondent_id"].to_numpy(),
            "cluster": sampled_labels + 1,
            "mds1": mds_projection[:, 0],
            "mds2": mds_projection[:, 1],
        }
    ).to_csv(RESULTS_DIR / "mds_sensitivity_sample.csv", index=False)

    summary = {
        "raw_rows": int(len(raw)),
        "raw_columns": int(raw.shape[1]),
        "analysis_rows": int(len(cohort)),
        "self_employed_excluded": int(len(raw) - len(cohort)),
        "cluster_input_questions": len(CLUSTER_FEATURES),
        "one_hot_features": int(encoded.shape[1]),
        "pca_components_90pct": int(reduced.shape[1]),
        "pca_variance_retained": float(pca.explained_variance_ratio_.sum()),
        "pc1_variance": float(pca.explained_variance_ratio_[0]),
        "pc2_variance": float(pca.explained_variance_ratio_[1]),
        "selected_algorithm": "k-means",
        "selected_k": selected_k,
        "seed_stability_mean_ari": stability,
        "cluster_sizes": {
            str(int(cluster + 1)): int((labels == cluster).sum())
            for cluster in np.unique(labels)
        },
        "invalid_age_count": int(cohort["age_clean"].isna().sum()),
        "normalized_gender_groups": int(cohort["gender_group"].nunique()),
        "profile_indicators": len(PROFILE_FEATURES),
        "mds_sample_size": int(len(sample_indices)),
        "mds_stress": float(mds.stress_),
        "mds_normalized_stress_1": normalized_mds_stress,
        "pca_2d_trustworthiness_k10": pca_2d_trustworthiness,
        "mds_2d_trustworthiness_k10": mds_2d_trustworthiness,
        "cluster_labels": {
            "1": "Support-confident",
            "2": "Support-concerned",
        },
        "random_seed": RANDOM_SEED,
    }
    (RESULTS_DIR / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    joblib.dump(
        {
            "encoder": encoder,
            "pca": pca,
            "model": model,
            "label_mapping": label_mapping,
            "cluster_features": CLUSTER_FEATURES,
        },
        RESULTS_DIR / "model.joblib",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
