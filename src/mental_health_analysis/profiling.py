from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PROFILE_FEATURES


POSITIVE_RESPONSES = {
    "benefits": {"Yes"},
    "care_options": {"Yes"},
    "formal_discussion": {"Yes"},
    "resources": {"Yes"},
    "anonymity": {"Yes"},
    "mh_consequence": {"No"},
    "coworker_comfort": {"Yes"},
    "supervisor_comfort": {"Yes"},
    "health_parity": {"Yes"},
    "observed_consequence": {"No"},
    "career_harm": {"No, I don't think it would", "No, it has not"},
    "coworker_stigma": {"No, I don't think they would", "No, they do not"},
}

EXPERIENCE_POSITIVE = {
    "family_history": {"Yes"},
    "past_disorder": {"Yes"},
    "current_disorder": {"Yes"},
    "diagnosed": {"Yes"},
    "treatment": {"1", 1},
}


def indicator_frame(data: pd.DataFrame) -> pd.DataFrame:
    indicators: dict[str, pd.Series] = {}
    for feature in PROFILE_FEATURES:
        if feature in POSITIVE_RESPONSES:
            indicators[feature] = data[feature].isin(POSITIVE_RESPONSES[feature]).astype(float)
        elif feature in EXPERIENCE_POSITIVE:
            indicators[feature] = data[feature].isin(EXPERIENCE_POSITIVE[feature]).astype(float)
        else:
            indicators[feature] = pd.Series(np.nan, index=data.index)
    return pd.DataFrame(indicators, index=data.index)


def cluster_profile(data: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    indicators = indicator_frame(data)
    indicators["cluster"] = labels
    profile = indicators.groupby("cluster").mean().T
    profile.index.name = "indicator"
    return profile


def demographic_summary(data: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    frame = data[["age_clean", "gender_group", "country"]].copy()
    frame["cluster"] = labels
    rows = []
    for cluster, group in frame.groupby("cluster"):
        gender = group["gender_group"].value_counts(normalize=True)
        rows.append(
            {
                "cluster": cluster,
                "n": len(group),
                "share": len(group) / len(frame),
                "median_age": group["age_clean"].median(),
                "age_missing_or_invalid": group["age_clean"].isna().sum(),
                "woman_share": gender.get("Woman", 0.0),
                "man_share": gender.get("Man", 0.0),
                "nonbinary_share": gender.get("Non-binary", 0.0),
                "countries": group["country"].nunique(),
            }
        )
    return pd.DataFrame(rows).set_index("cluster")

