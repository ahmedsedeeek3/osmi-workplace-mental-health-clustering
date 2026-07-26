from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    CLUSTER_FEATURES,
    EXPECTED_COLUMNS,
    EXPECTED_ROWS,
    EXPECTED_SHA256,
    QUESTIONS,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw(path: Path) -> pd.DataFrame:
    actual_hash = sha256(path)
    if actual_hash != EXPECTED_SHA256:
        raise ValueError(
            f"Raw data checksum mismatch: expected {EXPECTED_SHA256}, got {actual_hash}"
        )
    data = pd.read_csv(path)
    if data.shape != (EXPECTED_ROWS, EXPECTED_COLUMNS):
        raise ValueError(
            f"Unexpected raw shape: expected {(EXPECTED_ROWS, EXPECTED_COLUMNS)}, "
            f"got {data.shape}"
        )
    missing_questions = set(QUESTIONS.values()) - set(data.columns)
    if missing_questions:
        raise ValueError(f"Required questions are missing: {sorted(missing_questions)}")
    if data.duplicated().any():
        raise ValueError("Unexpected duplicate rows in the raw dataset")
    return data


def _clean_text(value: object) -> object:
    if pd.isna(value):
        return np.nan
    text = re.sub(r"\s+", " ", str(value).replace("\u00a0", " ")).strip()
    return text if text else np.nan


def normalize_gender(value: object) -> str:
    if pd.isna(value):
        return "Undisclosed"
    text = re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()
    if not text:
        return "Undisclosed"
    if any(token in text for token in ("non binary", "nonbinary", "genderqueer", "agender", "genderfluid", "gender fluid", "enby", "androgyn", "bigender")):
        return "Non-binary"
    if any(token in text for token in ("trans", "mtf", "ftm")):
        return "Non-binary"
    if any(token in text for token in ("female", "woman", "fem", "cis f", "cisf")) or text in {"f"}:
        return "Woman"
    if any(token in text for token in ("male", "man", "masculine", "cis m", "cism", "dude", "mail")) or text in {"m"}:
        return "Man"
    if any(token in text for token in ("none", "other", "human", "unicorn", "gender identity")):
        return "Self-described"
    return "Self-described"


def prepare_analysis_cohort(raw: pd.DataFrame) -> pd.DataFrame:
    renamed = raw.rename(columns={question: alias for alias, question in QUESTIONS.items()})
    data = renamed.copy()
    object_columns = data.select_dtypes(include="object").columns
    data[object_columns] = data[object_columns].apply(
        lambda column: column.map(_clean_text)
    )

    # The assignment scenario concerns company staff. Self-employed respondents
    # followed a different survey branch and lack the employer-policy questions.
    data = data.loc[data["self_employed"].eq(0)].copy()
    data["respondent_id"] = np.arange(1, len(data) + 1)
    data["gender_group"] = data["gender"].map(normalize_gender)
    data["age_clean"] = pd.to_numeric(data["age"], errors="coerce").where(
        lambda age: age.between(18, 80)
    )

    for feature in CLUSTER_FEATURES:
        if feature not in data:
            raise ValueError(f"Missing engineered feature source: {feature}")
        data[feature] = data[feature].map(_clean_text).fillna("Not applicable")

    return data.reset_index(drop=True)

