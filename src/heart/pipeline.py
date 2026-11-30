"""Preprocessing + model in one scikit-learn Pipeline, so the saved file is
everything needed to go from raw patient values to a probability."""

from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from heart.config import BINARY, CATEGORICAL, NUMERIC


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    binary = SimpleImputer(strategy="most_frequent")
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, NUMERIC), ("bin", binary, BINARY), ("cat", categorical, CATEGORICAL)]
    )


def build_pipeline(model: ClassifierMixin) -> Pipeline:
    return Pipeline([("prep", build_preprocessor()), ("model", model)])
