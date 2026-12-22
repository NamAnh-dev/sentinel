"""Chấm điểm giao dịch mới bằng model đã lưu. API và mọi chỗ khác đều gọi file này.

Một "bundle" (file .joblib do src/train.py lưu) gồm model, bộ tạo đặc trưng, bộ hiệu chỉnh xác suất và
phân phối lúc train. Lưu CHUNG một file để không bao giờ ghép nhầm model mới với đặc trưng cũ.
"""

import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, add_time_columns

INPUT_COLUMNS = ["TransactionDT", *NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS, "DeviceType"]


def load_bundle(path: str | Path) -> dict:
    """Đọc bundle và gắn mã phiên bản = 12 ký tự đầu của mã băm file (file đổi là phiên bản đổi)."""
    path = Path(path)
    bundle = joblib.load(path)
    bundle["version"] = f"{path.stem}-{hashlib.sha256(path.read_bytes()).hexdigest()[:12]}"
    return bundle


def to_frame(transactions: list[dict]) -> pd.DataFrame:
    """Danh sách giao dịch (JSON) -> bảng đúng kiểu dữ liệu. Trường không gửi thì coi là thiếu (NaN)."""
    numeric = {"TransactionDT", *NUMERIC_COLUMNS}
    columns = {col: np.array([t.get(col) for t in transactions],
                             dtype="float64" if col in numeric else object)
               for col in INPUT_COLUMNS}
    return add_time_columns(pd.DataFrame(columns))


def score(bundle: dict, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trả về (bảng điểm, bảng đặc trưng). Bảng điểm: xác suất đã hiệu chỉnh và thiệt hại kỳ vọng."""
    X = bundle["features"].transform(df)
    probability = bundle["calibrator"].predict(bundle["model"].predict_proba(X)[:, 1])
    scores = pd.DataFrame({"fraud_probability": probability,
                           "expected_loss": probability * df["TransactionAmt"].to_numpy()}, index=df.index)
    return scores, X


def pick_for_review(scores: pd.DataFrame, k: int) -> np.ndarray:
    """Vị trí k giao dịch có thiệt hại kỳ vọng cao nhất, cao trước (cùng cách chọn với src/decision.py)."""
    return np.argsort(-scores["expected_loss"].to_numpy(), kind="stable")[:k]
