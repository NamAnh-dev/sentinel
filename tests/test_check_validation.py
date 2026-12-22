"""Test cho src/check_validation.py."""

import pandas as pd

from src.check_validation import split_validation


def test_split_validation_keeps_time_order_and_every_row():
    val = pd.DataFrame({"day": list(range(127, 155)) * 2})
    first, second = split_validation(val)
    assert first["day"].max() < second["day"].min()          # hiệu chỉnh luôn nằm SAU dừng sớm
    assert first["day"].nunique() == second["day"].nunique() == 14
    assert len(first) + len(second) == len(val)
