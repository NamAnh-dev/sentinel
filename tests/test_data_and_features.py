"""Test cho src/data.py và src/features.py."""

import numpy as np
import pandas as pd
import pytest

from src.data import TRAIN_LAST_DAY, VAL_LAST_DAY, add_time_columns, load_raw, time_split
from src.features import MODEL_FEATURES, FeatureBuilder

# --- Thời gian và cách chia -------------------------------------------------

def test_add_time_columns():
    df = add_time_columns(pd.DataFrame({"TransactionDT": [86_400, 86_400 + 3 * 3600, 2 * 86_400 - 1]}))
    assert df["day"].tolist() == [1, 1, 1]
    assert df["hour"].tolist() == [0, 3, 23]


def test_time_split_boundaries():
    days = pd.DataFrame({"day": [1, TRAIN_LAST_DAY, TRAIN_LAST_DAY + 1, VAL_LAST_DAY, VAL_LAST_DAY + 1, 182]})
    assert time_split(days).tolist() == ["train", "train", "val", "val", "test", "test"]


def test_split_never_mixes_days(fake_transactions):
    # Một ngày chỉ thuộc đúng một phần: không có ngày nào vừa ở train vừa ở test
    parts_per_day = fake_transactions.groupby("day")["split"].nunique()
    assert (parts_per_day == 1).all()
    train_days = fake_transactions.loc[fake_transactions["split"] == "train", "day"]
    test_days = fake_transactions.loc[fake_transactions["split"] == "test", "day"]
    assert train_days.max() < test_days.min()


def test_load_raw_gives_clear_error_without_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="Kaggle"):
        load_raw(tmp_path)


# --- Đặc trưng -------------------------------------------------------------

def make_rows(**columns) -> pd.DataFrame:
    """Vài giao dịch tối thiểu để thử FeatureBuilder."""
    from tests.conftest import make_fake_transactions

    df = make_fake_transactions(n_days=1, per_day=len(next(iter(columns.values()))))
    for name, values in columns.items():
        df[name] = values
    return df


def test_features_have_fixed_columns(fake_transactions):
    X = FeatureBuilder().fit(fake_transactions).transform(fake_transactions)
    assert list(X.columns) == MODEL_FEATURES
    assert len(X) == len(fake_transactions)


def test_card_count_is_learned_from_train_only():
    train = make_rows(card1=[1, 1, 1, 2])
    test = make_rows(card1=[1, 2, 999])
    X = FeatureBuilder().fit(train).transform(test)
    # Thẻ 999 chưa từng thấy trong train -> 0, không dùng thông tin từ test
    assert X["card1_count"].tolist() == [3, 1, 0]


def test_amount_features():
    X = FeatureBuilder().fit(make_rows(TransactionAmt=[1.0])).transform(
        make_rows(TransactionAmt=[49.87, 100.0]))
    assert X["amount_cents"].tolist() == pytest.approx([0.87, 0.0], abs=1e-3)
    assert X["amount_log"].iloc[1] == pytest.approx(np.log1p(100.0))


def test_email_match():
    rows = make_rows(P_emaildomain=["gmail.com", "gmail.com", "gmail.com"],
                     R_emaildomain=["gmail.com", "yahoo.com", None])
    X = FeatureBuilder().fit(rows).transform(rows)
    assert X["email_match"].tolist() == [1, 0, -1]   # -1 = thiếu thông tin người nhận


def test_unseen_category_becomes_missing():
    train = make_rows(ProductCD=["W", "C"])
    test = make_rows(ProductCD=["W", "Z"])        # "Z" chưa từng thấy trong train
    X = FeatureBuilder().fit(train).transform(test)
    assert X["ProductCD"].iloc[0] == "W"
    assert pd.isna(X["ProductCD"].iloc[1])


def test_unknown_and_missing_values_after_fit(fake_transactions):
    """Giá trị chưa từng thấy lúc train: thẻ lạ -> 0 lần, chữ lạ -> thiếu (NaN), không báo lỗi."""
    train = fake_transactions[fake_transactions["split"] == "train"]
    builder = FeatureBuilder().fit(train)
    odd = train.head(3).assign(card1=999_999, ProductCD=["a", "chưa từng thấy", None],
                               P_emaildomain=["gmail.com", "gmail.com", None],
                               R_emaildomain=["gmail.com", "yahoo.com", "gmail.com"])
    X = builder.transform(odd)
    assert (X["card1_count"] == 0).all()
    assert X["ProductCD"].isna().tolist() == [False, True, True]
    assert X["email_match"].tolist() == [1, 0, -1]
