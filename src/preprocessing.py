"""Leakage-conscious feature construction and model preprocessing."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "isFraud"
IDENTIFIERS = {"nameOrig", "nameDest"}
POST_TRANSACTION_COLUMNS = {"newbalanceOrg", "newbalanceDest"}
LEAKAGE_COLUMNS = {"isFlaggedFraud"}
NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "amount_to_origin_balance",
    "amount_to_destination_balance",
    "origin_balance_shortfall",
    "log_amount",
    "log_oldbalanceOrg",
    "log_oldbalanceDest",
    "origin_fully_depleted",
    "origin_zero",
    "destination_zero",
    "step_sin",
    "step_cos",
]
CATEGORICAL_FEATURES = ["type"]
REQUIRED_COLUMNS = {"step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"}


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Build features available before the transaction's resulting balances."""

    def fit(self, X: pd.DataFrame, y=None) -> "FeatureEngineer":
        self._validate_input(X)
        return self

    @staticmethod
    def _validate_input(X: pd.DataFrame) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input features must be a pandas DataFrame.")
        missing = sorted(REQUIRED_COLUMNS - set(X.columns))
        if missing:
            raise ValueError(f"Missing required transaction columns: {missing}")

    @staticmethod
    def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
        denominator = denominator.where(denominator.abs() > 1e-9)
        return numerator.div(denominator).replace([np.inf, -np.inf], np.nan)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._validate_input(X)
        engineered = pd.DataFrame(index=X.index)
        for column in ("step", "amount", "oldbalanceOrg", "oldbalanceDest"):
            engineered[column] = pd.to_numeric(X[column], errors="coerce")
        engineered["type"] = X["type"].astype("string").fillna("UNKNOWN").astype(str)
        engineered["amount_to_origin_balance"] = self._safe_ratio(
            engineered["amount"], engineered["oldbalanceOrg"]
        )
        engineered["amount_to_destination_balance"] = self._safe_ratio(
            engineered["amount"], engineered["oldbalanceDest"]
        )
        engineered["origin_balance_shortfall"] = (
            engineered["amount"] - engineered["oldbalanceOrg"]
        )
        engineered["log_amount"] = np.log1p(engineered["amount"].clip(lower=0))
        engineered["log_oldbalanceOrg"] = np.log1p(
            engineered["oldbalanceOrg"].clip(lower=0)
        )
        engineered["log_oldbalanceDest"] = np.log1p(
            engineered["oldbalanceDest"].clip(lower=0)
        )
        engineered["origin_fully_depleted"] = (
            engineered["amount"] >= engineered["oldbalanceOrg"]
        ).astype(float)
        engineered["origin_zero"] = (
            engineered["oldbalanceOrg"] <= 1e-9
        ).astype(float)
        engineered["destination_zero"] = (
            engineered["oldbalanceDest"] <= 1e-9
        ).astype(float)
        engineered["step_sin"] = np.sin(
            2 * np.pi * engineered["step"].fillna(0) / 24.0
        )
        engineered["step_cos"] = np.cos(
            2 * np.pi * engineered["step"].fillna(0) / 24.0
        )
        return engineered[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def make_dense_preprocessor() -> ColumnTransformer:
    numeric = SimpleImputer(strategy="median", add_indicator=True)
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
