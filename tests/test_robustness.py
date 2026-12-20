"""Test cho src/robustness.py (kiểm tra độ vững theo tuần và bootstrap theo ngày)."""

import numpy as np
import pandas as pd
import pytest

from src.robustness import bootstrap_difference, daily_results, share_saved, weekly_table


@pytest.fixture
def two_weeks():
    # 14 ngày, mỗi ngày: 1 vụ gian lận nhỏ xác suất cao, 1 vụ gian lận lớn xác suất vừa, 2 giao dịch thường
    rows = []
    for day in range(14):
        rows += [
            {"day": day, "amount": 10.0, "probability": 0.9, "is_fraud": 1},
            {"day": day, "amount": 500.0, "probability": 0.3, "is_fraud": 1},
            {"day": day, "amount": 50.0, "probability": 0.1, "is_fraud": 0},
            {"day": day, "amount": 20.0, "probability": 0.05, "is_fraud": 0},
        ]
    return pd.DataFrame(rows)


def test_share_saved_matches_hand_calculation(two_weeks):
    daily = daily_results(two_weeks, ["probability"], k=1)
    assert share_saved(daily) == pytest.approx(10 / 510)  # mỗi ngày chỉ bắt vụ 10$ trên tổng 510$


def test_weekly_table_has_one_row_per_week(two_weeks):
    table = weekly_table(daily_results(two_weeks, ["probability", "expected_loss"], k=1))
    assert table.index.tolist() == [1, 2]
    assert (table["expected_loss"] > table["probability"]).all()


def test_bootstrap_is_reproducible_and_brackets_the_difference(two_weeks):
    daily = daily_results(two_weeks, ["probability", "expected_loss"], k=1)
    first = bootstrap_difference(daily, "expected_loss", "probability", n_rounds=200, seed=1)
    second = bootstrap_difference(daily, "expected_loss", "probability", n_rounds=200, seed=1)
    assert first == second
    assert first["low"] <= first["difference"] <= first["high"]
    assert first["share_rounds_worse"] == 0.0


def test_bootstrap_detects_no_difference_for_same_strategy(two_weeks):
    rng = np.random.default_rng(0)
    noisy = two_weeks.assign(probability=rng.uniform(0, 1, len(two_weeks)))
    daily = daily_results(noisy, ["probability"], k=1)
    same = pd.concat([daily, daily.assign(strategy="copy")])
    result = bootstrap_difference(same, "probability", "copy", n_rounds=100)
    assert result["difference"] == 0.0
