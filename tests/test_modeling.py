from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mental_health_analysis.modeling import encode_features, reduce_features


def test_encoding_and_reduction_are_finite() -> None:
    frame = pd.DataFrame(
        {
            "a": ["yes", "no", "yes", "unknown", "no", "yes"],
            "b": ["x", "y", "x", "z", "y", "z"],
        }
    )
    encoded, _ = encode_features(frame)
    reduced, pca = reduce_features(encoded)
    assert encoded.shape == (6, 6)
    assert np.isfinite(reduced).all()
    assert pca.explained_variance_ratio_.sum() >= 0.90

