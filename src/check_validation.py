"""Kiểm tra: dùng CHUNG tập validation cho hai việc có làm kết quả đẹp giả không?

Trong src/train.py, 28 ngày validation vừa để dừng sớm LightGBM, vừa để học hiệu chỉnh Platt. Về nguyên tắc,
model đã được chọn cho hợp với các ngày đó, nên xác suất trên chúng có thể hơi lạc quan.
Ở đây tách theo thời gian: 14 ngày đầu để dừng sớm, 14 ngày sau để hiệu chỉnh, rồi so trên cùng 28 ngày test.

Chạy (~2 phút): python -m src.check_validation  ->  reports/validation_split.md
"""

import sys
from pathlib import Path

import pandas as pd

from src.data import load_transactions
from src.decision import compare_strategies
from src.features import FeatureBuilder
from src.model import PlattCalibrator, build_lightgbm, evaluate, fit_lightgbm

REPORT_PATH = Path(__file__).resolve().parents[1] / "reports" / "validation_split.md"
EARLY_STOPPING_DAYS = 14
DAILY_CAPACITY = 100


def split_validation(val: pd.DataFrame, first_days: int = EARLY_STOPPING_DAYS
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chia validation theo thời gian: `first_days` ngày đầu và phần còn lại."""
    is_first = val["day"] < val["day"].min() + first_days
    return val[is_first], val[~is_first]


def run(train, stopping, calibration, test, builder) -> dict:
    """Train với tập dừng sớm và tập hiệu chỉnh cho trước, trả về số liệu trên test."""
    model = fit_lightgbm(build_lightgbm(), builder.transform(train), train["isFraud"],
                         builder.transform(stopping), stopping["isFraud"])
    calibrator = PlattCalibrator().fit(
        model.predict_proba(builder.transform(calibration))[:, 1], calibration["isFraud"])
    probability = calibrator.predict(model.predict_proba(builder.transform(test))[:, 1])

    scored = pd.DataFrame({"day": test["day"].to_numpy(), "amount": test["TransactionAmt"].to_numpy(),
                           "probability": probability, "is_fraud": test["isFraud"].to_numpy()})
    saved = compare_strategies(scored, DAILY_CAPACITY).set_index("strategy")["share_of_fraud_amount_saved"]
    metrics = evaluate(test["isFraud"], probability)
    return {"PR-AUC": f"{metrics['pr_auc']:.3f}", "Brier": f"{metrics['brier']:.4f}",
            "Tiền chặn được: xác suất × tiền": f"{saved['expected_loss']:.1%}",
            "Tiền chặn được: xác suất": f"{saved['probability']:.1%}"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    df = load_transactions()
    train, val, test = (df[df["split"] == name] for name in ["train", "val", "test"])
    builder = FeatureBuilder().fit(train)
    first, second = split_validation(val)

    table = pd.DataFrame({
        "Dùng chung 28 ngày (src/train.py)": run(train, val, val, test, builder),
        "Tách: 14 ngày dừng sớm, 14 ngày hiệu chỉnh": run(train, first, second, test, builder),
    }).T
    lines = ["# Tách validation có làm đổi kết luận không?", "",
             "File này do `python -m src.check_validation` tự sinh ra. Đừng sửa tay.", "",
             f"Cùng 28 ngày test, mỗi ngày kiểm tra {DAILY_CAPACITY} giao dịch.", "",
             table.to_markdown(disable_numparse=True), ""]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
