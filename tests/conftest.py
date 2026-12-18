"""Dữ liệu giả có cùng cột với IEEE-CIS, để test mà không cần tải 1,35 GB dữ liệu thật."""

import numpy as np
import pandas as pd
import pytest

from src.data import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, add_time_columns, time_split


def make_fake_transactions(n_days: int = 182, per_day: int = 40, seed: int = 0) -> pd.DataFrame:
    """Giao dịch giả: giao dịch gian lận có C13 cao hơn, để model có thứ để học."""
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    df = pd.DataFrame({
        "TransactionID": np.arange(n),
        "isFraud": (rng.random(n) < 0.1).astype(int),
        "TransactionDT": np.repeat(np.arange(1, n_days + 1), per_day) * 86_400 + rng.integers(0, 86_400, n),
    })
    for col in NUMERIC_COLUMNS:
        df[col] = rng.normal(100, 30, n).round(2)
    df["TransactionAmt"] = rng.uniform(1, 500, n).round(2)
    df["card1"] = rng.integers(1000, 1050, n)
    df["C13"] = df["C13"] + df["isFraud"] * 80           # tín hiệu giả cho model học
    for col in CATEGORICAL_COLUMNS:
        df[col] = rng.choice(["a", "b", None], n)
    df["P_emaildomain"] = rng.choice(["gmail.com", "yahoo.com"], n)
    df["R_emaildomain"] = rng.choice(["gmail.com", None], n)
    df["DeviceType"] = rng.choice(["mobile", "desktop", None], n)

    df = add_time_columns(df)
    df["split"] = time_split(df)
    return df


@pytest.fixture(scope="session")
def fake_transactions():
    return make_fake_transactions()
