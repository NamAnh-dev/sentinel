"""Tạo đặc trưng (feature) cho model.

Quy tắc quan trọng nhất: mọi thống kê "học từ dữ liệu" (ví dụ: thẻ này xuất hiện bao nhiêu lần)
chỉ được tính trên TRAIN. Nếu tính trên toàn bộ dữ liệu, thông tin từ tương lai sẽ lọt vào
model (gọi là rò rỉ dữ liệu – data leakage) và kết quả test sẽ đẹp giả tạo.
"""

import numpy as np
import pandas as pd

from src.data import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS

# Đặc trưng mới tạo thêm
ENGINEERED_COLUMNS = ["amount_log", "amount_cents", "hour", "email_match", "has_device_info", "card1_count"]
MODEL_CATEGORICAL = CATEGORICAL_COLUMNS + ["DeviceType"]
# card1 là mã thẻ (một ID), không có ý nghĩa lớn/nhỏ, nên thay bằng card1_count
MODEL_NUMERIC = [c for c in NUMERIC_COLUMNS if c != "card1"] + ENGINEERED_COLUMNS
MODEL_FEATURES = MODEL_NUMERIC + MODEL_CATEGORICAL


class FeatureBuilder:
    """Học các thống kê trên train (fit), rồi áp dụng cho bất kỳ phần nào (transform).

    Cách dùng giống scikit-learn:
        builder = FeatureBuilder().fit(train)
        X_train = builder.transform(train)
        X_test = builder.transform(test)
    """

    def fit(self, train: pd.DataFrame) -> "FeatureBuilder":
        # Mỗi mã thẻ xuất hiện bao nhiêu lần trong train
        self.card1_counts = train["card1"].value_counts()
        # Danh sách giá trị của từng cột chữ, để train và test có cùng bộ "category"
        self.categories = {
            col: sorted(train[col].dropna().astype(str).unique()) for col in MODEL_CATEGORICAL
        }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Tạo mọi cột trong một dict rồi mới ghép thành bảng MỘT lần.

        Bản trước thêm từng cột vào DataFrame (X[col] = ...): đúng nhưng chậm, chấm MỘT giao dịch qua API mất
        48 ms chỉ cho bước này, trong khi model chỉ cần 8 ms.
        """
        columns = {col: df[col].to_numpy(dtype="float32") for col in NUMERIC_COLUMNS if col != "card1"}

        amount = df["TransactionAmt"].to_numpy()
        columns["amount_log"] = np.log1p(amount).astype("float32")
        # Phần lẻ của số tiền: giao dịch đổi từ ngoại tệ hay có số lẻ "xấu" như 49.87
        columns["amount_cents"] = (amount % 1).round(3).astype("float32")
        columns["hour"] = df["hour"].to_numpy(dtype="float32")
        # Email người mua và người nhận cùng tên miền? (-1 = thiếu thông tin)
        buyer = df["P_emaildomain"].to_numpy(dtype=object)
        receiver = df["R_emaildomain"].to_numpy(dtype=object)
        both_known = pd.notna(buyer) & pd.notna(receiver)
        same = np.zeros(len(df), dtype=bool)
        same[both_known] = buyer[both_known] == receiver[both_known]
        columns["email_match"] = np.where(both_known, same, -1).astype("float32")
        columns["has_device_info"] = df["DeviceType"].notna().to_numpy(dtype="float32")
        # Mã thẻ chưa từng thấy trong train -> 0 lần
        card_counts = self.card1_counts.reindex(df["card1"], fill_value=0)
        columns["card1_count"] = card_counts.to_numpy(dtype="float32")

        for col in MODEL_CATEGORICAL:
            # Mã số của từng giá trị trong danh sách học từ train; giá trị lạ hoặc thiếu -> -1, tức là NaN
            categories = pd.Index(self.categories[col])
            columns[col] = pd.Categorical.from_codes(categories.get_indexer(df[col]), categories=categories)

        return pd.DataFrame(columns, index=df.index)[MODEL_FEATURES]
