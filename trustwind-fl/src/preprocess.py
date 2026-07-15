from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_generator import FEATURES


def split_by_client(df: pd.DataFrame) -> dict[int, pd.DataFrame]:
    return {int(cid): part.reset_index(drop=True) for cid, part in df.groupby("client_id")}


def make_train_test(df: pd.DataFrame, test_size: float = 0.25, seed: int = 42):
    train, test = train_test_split(
        df, test_size=test_size, random_state=seed, stratify=df["fault_label"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def fit_scaler(train_df: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(train_df[FEATURES].values.astype(np.float32))
    return scaler


def transform(df: pd.DataFrame, scaler: StandardScaler):
    X = scaler.transform(df[FEATURES].values.astype(np.float32)).astype(np.float32)
    y = df["fault_label"].values.astype(np.int64)
    return X, y
