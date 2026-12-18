"""Biến xác suất gian lận thành QUYẾT ĐỊNH: mỗi ngày chỉ kiểm tra được K giao dịch, chọn cái nào?

Bối cảnh: đội chống gian lận có hạn (ví dụ 100 lượt kiểm tra / ngày), trong khi mỗi ngày có
~3.000 giao dịch và ~112 vụ gian lận. Không thể kiểm tra hết, nên phải XẾP HẠNG.

Các chiến lược xếp hạng được so sánh:
    random         chọn ngẫu nhiên (mốc tệ nhất)
    amount         chọn giao dịch tiền lớn nhất (luật kinh doanh đơn giản, không cần model)
    probability    chọn giao dịch có xác suất gian lận cao nhất
    expected_loss  chọn giao dịch có "thiệt hại kỳ vọng" = xác suất × số tiền cao nhất
    oracle         biết trước đáp án, chọn các vụ gian lận tiền lớn nhất (trần lý thuyết, không làm được thật)

Giả định (ghi rõ để người đọc tự đánh giá):
    - Kiểm tra trúng vụ gian lận thì chặn được toàn bộ số tiền; bỏ sót thì mất toàn bộ.
    - Mọi lượt kiểm tra tốn công như nhau.
"""

import numpy as np
import pandas as pd

STRATEGIES = ["random", "amount", "probability", "expected_loss", "oracle"]


def strategy_scores(day: pd.DataFrame, strategy: str, rng: np.random.Generator) -> np.ndarray:
    """Điểm xếp hạng của từng giao dịch trong một ngày. Điểm cao = kiểm tra trước.

    `day` cần các cột: amount, probability, is_fraud.
    """
    if strategy == "random":
        return rng.random(len(day))
    if strategy == "amount":
        return day["amount"].to_numpy()
    if strategy == "probability":
        return day["probability"].to_numpy()
    if strategy == "expected_loss":
        return (day["probability"] * day["amount"]).to_numpy()
    if strategy == "oracle":
        return (day["is_fraud"] * day["amount"]).to_numpy()
    raise ValueError(f"Chiến lược không tồn tại: {strategy}. Chọn một trong {STRATEGIES}")


def review_one_day(day: pd.DataFrame, strategy: str, k: int, rng: np.random.Generator) -> dict:
    """Kiểm tra K giao dịch có điểm cao nhất trong ngày, đếm kết quả."""
    scores = strategy_scores(day, strategy, rng)
    k = min(k, len(day))
    chosen = np.argsort(-scores, kind="stable")[:k]   # vị trí của K điểm cao nhất
    checked = day.iloc[chosen]

    caught = checked["is_fraud"] == 1
    return {
        "checked": k,
        "frauds_caught": int(caught.sum()),
        "frauds_total": int(day["is_fraud"].sum()),
        "amount_saved": float(checked.loc[caught, "amount"].sum()),
        "fraud_amount_total": float(day.loc[day["is_fraud"] == 1, "amount"].sum()),
    }


def simulate(transactions: pd.DataFrame, strategy: str, k: int, seed: int = 42) -> pd.DataFrame:
    """Chạy một chiến lược qua TỪNG NGÀY. Trả về bảng: mỗi dòng một ngày."""
    rng = np.random.default_rng(seed)
    rows = []
    for day_number, day in transactions.groupby("day"):
        rows.append({"day": day_number, **review_one_day(day, strategy, k, rng)})
    return pd.DataFrame(rows)


def summarize(daily: pd.DataFrame) -> dict:
    """Tóm tắt kết quả của nhiều ngày."""
    return {
        "frauds_caught_per_day": daily["frauds_caught"].mean(),
        "precision_at_k": daily["frauds_caught"].sum() / daily["checked"].sum(),
        "recall_at_k": daily["frauds_caught"].sum() / daily["frauds_total"].sum(),
        "amount_saved_per_day": daily["amount_saved"].mean(),
        "share_of_fraud_amount_saved": daily["amount_saved"].sum() / daily["fraud_amount_total"].sum(),
    }


def compare_strategies(transactions: pd.DataFrame, k: int, seed: int = 42) -> pd.DataFrame:
    """Chạy mọi chiến lược với cùng K, trả về bảng so sánh."""
    rows = []
    for strategy in STRATEGIES:
        rows.append({"strategy": strategy, **summarize(simulate(transactions, strategy, k, seed))})
    return pd.DataFrame(rows)
