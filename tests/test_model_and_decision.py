"""Test cho src/model.py và src/decision.py."""

import numpy as np
import pandas as pd
import pytest

from src.decision import STRATEGIES, compare_strategies, review_one_day, simulate, strategy_scores, summarize
from src.features import FeatureBuilder
from src.model import (
    PlattCalibrator,
    build_lightgbm,
    build_logistic_regression,
    calibration_table,
    evaluate,
    fit_lightgbm,
    population_stability_index,
    top_feature_contributions,
)

# --- Ra quyết định (phần quan trọng nhất, kiểm tra bằng ví dụ tính tay) --------

@pytest.fixture
def one_day():
    # 4 giao dịch: gian lận nhỏ xác suất cao, gian lận lớn xác suất vừa, và 2 giao dịch thường
    return pd.DataFrame({
        "day": [1, 1, 1, 1],
        "amount": [10.0, 1000.0, 500.0, 20.0],
        "probability": [0.9, 0.3, 0.05, 0.6],
        "is_fraud": [1, 1, 0, 0],
    })


@pytest.mark.parametrize("strategy, expected_saved", [
    ("probability", 10.0),       # chọn 0.9 -> gian lận 10$
    ("expected_loss", 1000.0),   # 0.3 x 1000 = 300 là lớn nhất -> gian lận 1000$
    ("amount", 1000.0),          # tiền lớn nhất -> gian lận 1000$
    ("oracle", 1000.0),          # biết trước: vụ gian lận tiền lớn nhất
])
def test_review_one_day_picks_the_right_transaction(one_day, strategy, expected_saved):
    result = review_one_day(one_day, strategy, k=1, rng=np.random.default_rng(0))
    assert result["checked"] == 1
    assert result["amount_saved"] == expected_saved
    assert result["frauds_total"] == 2
    assert result["fraud_amount_total"] == 1010.0


def test_k_larger_than_day_checks_everything(one_day):
    result = review_one_day(one_day, "random", k=100, rng=np.random.default_rng(0))
    assert result["checked"] == 4
    assert result["frauds_caught"] == 2


def test_unknown_strategy_raises(one_day):
    with pytest.raises(ValueError, match="Chiến lược"):
        strategy_scores(one_day, "doan_mo", np.random.default_rng(0))


def test_simulate_runs_day_by_day_and_summarize():
    days = pd.DataFrame({
        "day": [1, 1, 2, 2],
        "amount": [100.0, 50.0, 80.0, 20.0],
        "probability": [0.9, 0.1, 0.2, 0.8],
        "is_fraud": [1, 0, 0, 1],
    })
    daily = simulate(days, "probability", k=1)
    assert daily["day"].tolist() == [1, 2]
    summary = summarize(daily)
    assert summary["frauds_caught_per_day"] == 1.0
    assert summary["precision_at_k"] == 1.0
    assert summary["share_of_fraud_amount_saved"] == 1.0


def test_compare_strategies_has_every_strategy(one_day):
    table = compare_strategies(one_day, k=1)
    assert table["strategy"].tolist() == STRATEGIES
    # Không chiến lược nào vượt được "biết trước đáp án"
    oracle = table.set_index("strategy").loc["oracle", "share_of_fraud_amount_saved"]
    assert (table["share_of_fraud_amount_saved"] <= oracle + 1e-9).all()


def test_random_strategy_is_reproducible(one_day):
    first = simulate(one_day, "random", k=2, seed=7)
    second = simulate(one_day, "random", k=2, seed=7)
    pd.testing.assert_frame_equal(first, second)


# --- Đánh giá xác suất -------------------------------------------------------

def test_psi_is_zero_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 10_000)
    assert population_stability_index(base, base) == pytest.approx(0, abs=1e-9)
    assert population_stability_index(base, base + 2) > 0.25


def test_psi_handles_constant_and_missing_values():
    assert population_stability_index([1, 1, 1, np.nan], [1, 1, 2]) == 0.0


def test_calibration_table_and_platt():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0, 0.5, 20_000)
    y = (rng.random(20_000) < true_p).astype(int)
    too_low = true_p / 3                              # model "đánh giá thấp" xác suất

    table = calibration_table(y, too_low, n_bins=5)
    assert (table["predicted"] < table["actual"]).all()

    fixed = PlattCalibrator().fit(too_low, y).predict(too_low)
    assert evaluate(y, fixed)["brier"] < evaluate(y, too_low)["brier"]
    # Hiệu chỉnh không làm đổi thứ tự xếp hạng
    assert np.array_equal(np.argsort(fixed), np.argsort(too_low))


# --- Train cả quy trình trên dữ liệu giả ---------------------------------------

def test_models_train_and_learn_the_fake_signal(fake_transactions):
    parts = {s: fake_transactions[fake_transactions["split"] == s] for s in ["train", "val", "test"]}
    builder = FeatureBuilder().fit(parts["train"])
    X = {s: builder.transform(p) for s, p in parts.items()}
    y = {s: p["isFraud"] for s, p in parts.items()}

    logistic = build_logistic_regression().fit(X["train"], y["train"])
    lightgbm = fit_lightgbm(build_lightgbm(), X["train"], y["train"], X["val"], y["val"])

    for model in (logistic, lightgbm):
        auc = evaluate(y["test"], model.predict_proba(X["test"])[:, 1])["roc_auc"]
        assert auc > 0.9          # dữ liệu giả có tín hiệu rõ (C13), model phải học được

    top = top_feature_contributions(lightgbm, X["test"], n=3)
    assert top.index[0] == "C13"  # đặc trưng duy nhất có tín hiệu phải đứng đầu
