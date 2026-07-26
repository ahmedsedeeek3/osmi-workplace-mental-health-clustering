from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mental_health_analysis.config import RAW_DATA
from mental_health_analysis.data import load_raw, normalize_gender, prepare_analysis_cohort


def test_raw_dataset_contract() -> None:
    raw = load_raw(RAW_DATA)
    assert raw.shape == (1433, 63)
    assert not raw.duplicated().any()


def test_analysis_cohort_matches_employed_branch() -> None:
    cohort = prepare_analysis_cohort(load_raw(RAW_DATA))
    assert len(cohort) == 1146
    assert cohort["respondent_id"].is_unique
    assert cohort["age_clean"].between(18, 80).sum() == 1142


def test_gender_normalization() -> None:
    examples = pd.Series(["Female", "cis male", "non-binary", None, "genderfluid"])
    assert examples.map(normalize_gender).tolist() == [
        "Woman",
        "Man",
        "Non-binary",
        "Undisclosed",
        "Non-binary",
    ]
