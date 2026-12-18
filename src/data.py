"""Đọc dữ liệu IEEE-CIS và chia theo thời gian.

Dữ liệu (tải từ Kaggle, cần chấp nhận luật cuộc thi, KHÔNG được chia sẻ lại):
    data/raw/train_transaction.csv   590.540 giao dịch, 394 cột
    data/raw/train_identity.csv      thông tin thiết bị, chỉ có cho ~24% giao dịch

Chỉ đọc khoảng 40 cột dễ hiểu (bỏ 339 cột V1–V339 đã bị ẩn ý nghĩa), để:
    - đủ nhẹ cho máy 16 GB RAM
    - giải thích được model khi đi phỏng vấn

Vì sao chia theo THỜI GIAN mà không chia ngẫu nhiên?
    Ngoài đời, model học từ quá khứ rồi dự đoán tương lai. Chia ngẫu nhiên sẽ cho model
    "nhìn trộm" các ngày tương lai, kết quả đẹp hơn thực tế.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
PROCESSED_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "transactions.parquet"

SECONDS_PER_DAY = 86_400

CATEGORICAL_COLUMNS = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"] + \
                      [f"M{i}" for i in range(1, 10)]
NUMERIC_COLUMNS = ["TransactionAmt", "card1", "card2", "card3", "card5", "addr1", "dist1"] + \
                  [f"C{i}" for i in range(1, 15)] + [f"D{i}" for i in (1, 2, 3, 4, 10, 15)]
TRANSACTION_COLUMNS = ["TransactionID", "isFraud", "TransactionDT"] + NUMERIC_COLUMNS + CATEGORICAL_COLUMNS

# Chia theo ngày: 126 ngày đầu để train, 28 ngày tiếp theo để validation, 28 ngày cuối để test
TRAIN_LAST_DAY = 126
VAL_LAST_DAY = 154


def load_raw(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Đọc bảng giao dịch (chỉ các cột cần) và nối thêm loại thiết bị từ bảng identity."""
    transaction_path = Path(raw_dir) / "train_transaction.csv"
    if not transaction_path.exists():
        raise FileNotFoundError(
            f"Không thấy {transaction_path}. Tải dữ liệu IEEE-CIS từ Kaggle (xem README)."
        )

    df = pd.read_csv(transaction_path, usecols=TRANSACTION_COLUMNS)

    identity_path = Path(raw_dir) / "train_identity.csv"
    if identity_path.exists():
        identity = pd.read_csv(identity_path, usecols=["TransactionID", "DeviceType"])
        df = df.merge(identity, on="TransactionID", how="left")
    else:
        df["DeviceType"] = np.nan
    return df


def add_time_columns(df: pd.DataFrame) -> pd.DataFrame:
    """TransactionDT là số giây tính từ một mốc bí mật. Đổi ra ngày thứ mấy và giờ trong ngày.

    Mốc thời gian không được công bố, nên "giờ" chỉ đúng tương đối (có thể lệch múi giờ).
    """
    df = df.copy()
    df["day"] = (df["TransactionDT"] // SECONDS_PER_DAY).astype(int)
    df["hour"] = (df["TransactionDT"] // 3600 % 24).astype(int)
    return df


def time_split(df: pd.DataFrame) -> pd.Series:
    """Gán mỗi giao dịch vào train / val / test theo ngày."""
    return pd.Series(
        np.select([df["day"] <= TRAIN_LAST_DAY, df["day"] <= VAL_LAST_DAY], ["train", "val"], "test"),
        index=df.index,
    )


def load_transactions(use_cache: bool = True) -> pd.DataFrame:
    """Đọc dữ liệu đã xử lý. Lần đầu đọc CSV (chậm, ~30 giây) rồi lưu parquet; các lần sau đọc parquet."""
    if use_cache and PROCESSED_PATH.exists():
        return pd.read_parquet(PROCESSED_PATH)

    df = add_time_columns(load_raw())
    df["split"] = time_split(df)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_PATH, index=False)
    return df
