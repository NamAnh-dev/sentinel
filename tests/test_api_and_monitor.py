"""Test cho API chấm điểm (app/api.py), src/scoring.py và src/monitor.py. Dùng model demo, không cần mạng."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from src.monitor import build_reference, drift_table
from src.scoring import INPUT_COLUMNS, score


@pytest.fixture
def client(demo_bundle):
    return TestClient(create_app(demo_bundle))


def as_json(df) -> list[dict]:
    """Bảng -> JSON như khách hàng của API gửi: trường thiếu là null."""
    part = df[INPUT_COLUMNS].astype(object)
    return part.where(part.notna(), None).to_dict("records")


def test_api_gives_the_same_scores_as_the_offline_pipeline(client, demo_bundle, fake_transactions):
    """Lệch train / serve: cùng giao dịch mà đi qua API ra điểm khác thì kết quả trong báo cáo là vô nghĩa."""
    test = fake_transactions[fake_transactions["split"] == "test"].head(200)
    offline, _ = score(demo_bundle, test)
    online = client.post("/score", json={"transactions": as_json(test)}).json()["scores"]
    np.testing.assert_allclose([row["fraud_probability"] for row in online], offline["fraud_probability"],
                               atol=1e-6)


def test_one_transaction_with_only_required_fields(client):
    response = client.post("/score", json={"transactions": [{"TransactionDT": 86400, "TransactionAmt": 50}]})
    assert response.status_code == 200
    assert 0 <= response.json()["scores"][0]["fraud_probability"] <= 1


@pytest.mark.parametrize("bad", [
    {"TransactionDT": 86400},                                          # thiếu số tiền
    {"TransactionDT": 86400, "TransactionAmt": -5},                    # số tiền âm
    {"TransactionDT": 86400, "TransactionAmt": 50, "C_13": 1.0},       # gõ sai tên trường
])
def test_bad_transactions_are_rejected(client, bad):
    assert client.post("/score", json={"transactions": [bad]}).status_code == 422


def test_batch_size_is_limited(client):
    many = [{"TransactionDT": 1, "TransactionAmt": 1}] * 1001
    assert client.post("/score", json={"transactions": many}).status_code == 422
    assert client.post("/score", json={"transactions": []}).status_code == 422


def test_review_returns_k_transactions_with_highest_expected_loss(client, fake_transactions):
    sent = as_json(fake_transactions.head(50))
    scores = client.post("/score", json={"transactions": sent}).json()["scores"]
    review = client.post("/review", json={"transactions": sent, "k": 5}).json()["review"]
    best = sorted((s["expected_loss"] for s in scores), reverse=True)[:5]
    assert [r["expected_loss"] for r in review] == best
    assert scores[review[0]["position"]]["expected_loss"] == best[0]


def test_drift_needs_enough_rows_then_reports(client, fake_transactions):
    rows = as_json(fake_transactions[fake_transactions["split"] == "test"].head(1000))
    client.post("/score", json={"transactions": rows[:10]})
    assert "chưa đủ" in client.get("/drift").json()["status"]
    client.post("/score", json={"transactions": rows})
    assert client.get("/drift").json()["status"] != "báo động"


def test_drift_catches_wrong_unit_and_empty_column(demo_bundle, fake_transactions):
    builder, test = demo_bundle["features"], fake_transactions[fake_transactions["split"] == "test"]
    reference = demo_bundle["reference"]
    cents = test.assign(TransactionAmt=test["TransactionAmt"] * 100)
    in_cents = drift_table(reference, builder.transform(cents))
    assert "TransactionAmt" in in_cents.loc[in_cents["level"] == "báo động", "feature"].tolist()
    empty = drift_table(reference, builder.transform(test.assign(C1=np.nan))).set_index("feature")
    assert empty.loc["C1", "level"] == "báo động"      # PSI là NaN, chỉ tỉ lệ thiếu bắt được
    assert empty.loc["C2", "level"] == "ổn"


def test_same_data_has_no_drift(demo_bundle, fake_transactions):
    X = demo_bundle["features"].transform(fake_transactions)
    table = drift_table(build_reference(X), X)
    assert (table["level"] == "ổn").all() and table["psi"].max() < 1e-9
