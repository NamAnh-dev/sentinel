"""Test cho src/ab_test.py: dùng bảng nhỏ biết trước đáp án."""

import numpy as np
import pandas as pd

from src.ab_test import by_card_table, days_needed, power_by_card, power_by_day


def test_power_is_high_for_a_big_effect_and_near_alpha_for_a_a_test():
    rng = np.random.default_rng(0)
    base = rng.normal(100, 10, 28)
    table = np.stack([base, base + 50], axis=1)            # hiệu quả lớn gấp 5 lần độ dao động
    assert power_by_day(table, 14, same=False, rng=rng) > 0.99
    assert 0.02 < power_by_day(table, 14, same=True, rng=rng) < 0.08


def test_same_day_comparison_removes_the_day_effect():
    """Ngày nhiều ngày ít gian lận: so trong cùng ngày thấy khác biệt, so giữa các ngày thì không."""
    rng = np.random.default_rng(1)
    day_effect = rng.normal(1000, 300, 28)
    by_day = np.stack([day_effect, day_effect + 60], axis=1)
    noise = rng.normal(0, 20, (5, 28, 2, 1))
    by_card = day_effect[None, :, None, None] + noise + np.array([0, 60])
    assert power_by_card(by_card, 14, same=False, rng=rng) > 0.9
    assert power_by_day(by_day, 14, same=False, rng=rng) < 0.3


def test_a_a_test_exposes_a_fixed_card_split():
    """Một nhóm lỡ nhận thẻ nhiều tiền: chia cố định báo khác biệt giả, bốc lại mỗi ngày thì không."""
    rng = np.random.default_rng(2)
    luck = rng.normal(0, 100, (40, 1, 2, 1))   # lệch may rủi của từng cách chia, giống nhau mọi ngày
    table = 1000 + luck + rng.normal(0, 50, (40, 28, 2, 2))
    assert power_by_card(table, 28, same=True, rng=rng, redraw_daily=False) > 0.3
    assert power_by_card(table, 28, same=True, rng=rng, redraw_daily=True) < 0.08


def test_card_split_keeps_one_card_in_one_group():
    # 1 thẻ duy nhất: toàn bộ tiền phải nằm ở đúng một nhóm
    test = pd.DataFrame({"day": [1, 1, 2], "card": [7, 7, 7], "amount": [10.0, 20.0, 5.0],
                         "probability": [0.9, 0.8, 0.7], "is_fraud": [1, 1, 1]})
    table = by_card_table(test, n_splits=3)
    assert table.shape == (3, 2, 2, 2)
    assert (np.sort(table[:, 0, :, 0], axis=1) == [0, 30]).all()


def test_days_needed():
    assert days_needed(pd.Series({14: 0.5, 28: 0.85})) == "28 ngày"
    assert days_needed(pd.Series({14: 0.5, 28: 0.7})) == "hơn 28 ngày"
