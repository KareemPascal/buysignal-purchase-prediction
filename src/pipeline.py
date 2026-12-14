"""Leak-free modelling pipeline.

The original notebook resampled the *whole* training set with SMOTE, then ran
feature selection and GridSearchCV on the result. Synthetic minority points are
interpolated from real neighbours, so every validation fold contained
near-copies of rows from its own training folds: CV ROC-AUC 0.985, held-out
test ROC-AUC ~0.93.

Here every data-dependent step lives inside one imblearn Pipeline. Calling
``fit`` on a fold fits the preprocessing, resampling and selection on that
fold's training part only. imblearn samplers run during ``fit`` and are
skipped during ``predict``, so validation and test rows are never resampled.
"""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import BINARY, CATEGORICAL, NUMERIC

SEED = 42


def make_preprocessor() -> ColumnTransformer:
    """Impute + scale numerics, one-hot categoricals, pass binary flags through."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("bin", "passthrough", BINARY),
    ])


def build_pipeline(model, k_features: int = 30) -> Pipeline:
    """Return an imblearn Pipeline that ends in ``model``.

    Available building blocks (already imported above):
      make_preprocessor()                                  -> encoding / scaling
      SMOTE(random_state=SEED)                             -> oversample the minority class
      SelectKBest(mutual_info_classif, k=k_features)       -> keep the k most informative features

    Name the final step "model": train.py tunes it with keys such as
    "model__max_depth".

    Step order:
      1. prep:   encoding must precede SMOTE, which interpolates numeric
                 vectors and cannot handle raw strings like "Returning_Visitor".
      2. select: features are scored on REAL sessions only, so synthetic rows
                 can't inflate how informative a feature looks.
      3. smote:  oversampling then happens in the smaller, informative feature
                 space, which yields fewer implausible synthetic points.
      4. model
    Every step is inside the pipeline, so each CV fold re-fits all of them on
    its own training part only.
    """
    return Pipeline([
        ("prep", make_preprocessor()),
        ("select", SelectKBest(mutual_info_classif, k=k_features)),
        ("smote", SMOTE(random_state=SEED)),
        ("model", model),
    ])
