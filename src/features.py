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
        X = pd.DataFrame(index=df.index)
        for col in NUMERIC_COLUMNS:
            if col != "card1":
                X[col] = df[col].astype("float32")

        amount = df["TransactionAmt"]
        X["amount_log"] = np.log1p(amount).astype("float32")
        # Phần lẻ của số tiền: giao dịch đổi từ ngoại tệ hay có số lẻ "xấu" như 49.87
        X["amount_cents"] = (amount % 1).round(3).astype("float32")
        X["hour"] = df["hour"].astype("float32")
        # Email người mua và người nhận cùng tên miền? (-1 = thiếu thông tin)
        both_known = df["P_emaildomain"].notna() & df["R_emaildomain"].notna()
        same = (df["P_emaildomain"] == df["R_emaildomain"]).astype("float32")
        X["email_match"] = np.where(both_known, same, -1).astype("float32")
        X["has_device_info"] = df["DeviceType"].notna().astype("float32")
        # Mã thẻ chưa từng thấy trong train -> 0 lần
        X["card1_count"] = df["card1"].map(self.card1_counts).fillna(0).astype("float32")

        for col in MODEL_CATEGORICAL:
            # Giá trị không có trong train -> đổi thành thiếu (NaN), rồi mới tạo category
            values = df[col].astype("string")
            values = values.where(values.isin(self.categories[col]))
            X[col] = pd.Categorical(values, categories=self.categories[col])

        return X[MODEL_FEATURES]
