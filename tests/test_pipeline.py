"""Guards against the leakage bugs this project used to have."""
import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from src.data import load, split
from src.pipeline import build_pipeline


@pytest.fixture(scope="module")
def data():
    X_tr, X_te, y_tr, y_te = split(load())
    return X_tr.iloc[:1500], X_te.iloc[:300], y_tr.iloc[:1500], y_te.iloc[:300]


def _steps(pipe):
    return [type(step).__name__ if not isinstance(step, str) else step for _, step in pipe.steps]


def test_smote_lives_inside_the_pipeline():
    pipe = build_pipeline(LogisticRegression())
    assert any(isinstance(s, SMOTE) for _, s in pipe.steps), "SMOTE must be a pipeline step so CV re-fits it per fold"
    assert pipe.steps[-1][0] == "model", "train.py tunes the final step via 'model__' keys"


def test_encoding_happens_before_resampling():
    names = [type(s) for _, s in build_pipeline(LogisticRegression()).steps]
    assert names.index(ColumnTransformer) < names.index(SMOTE), "SMOTE can't interpolate raw categorical strings"


def test_raw_dataframe_in_probabilities_out(data):
    X_tr, X_te, y_tr, _ = data
    pipe = build_pipeline(LogisticRegression(max_iter=2000), k_features=10).fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)
    assert proba.shape == (len(X_te), 2)          # predict never resamples
    assert np.allclose(proba.sum(1), 1)


def test_resampling_only_affects_fit(data):
    X_tr, _, y_tr, _ = data
    pipe = build_pipeline(LogisticRegression(max_iter=2000), k_features=10).fit(X_tr, y_tr)
    # predicting on the training rows returns one prediction per real row
    assert len(pipe.predict(X_tr)) == len(X_tr)
