"""Train một model DEMO trên giao dịch giả, để API và Docker chạy được mà không cần dữ liệu cuộc thi.

Chạy: python -m src.demo_model   ->  models/demo.joblib
"""

from pathlib import Path

import joblib
import pandas as pd

from src.features import FeatureBuilder
from src.model import PlattCalibrator, build_lightgbm, fit_lightgbm
from src.monitor import build_reference
from src.synthetic import make_fake_transactions

DEMO_PATH = Path(__file__).resolve().parents[1] / "models" / "demo.joblib"


def build_demo_bundle(df: pd.DataFrame) -> dict:
    train, val = df[df["split"] == "train"], df[df["split"] == "val"]
    builder = FeatureBuilder().fit(train)
    X_train, X_val = builder.transform(train), builder.transform(val)
    model = fit_lightgbm(build_lightgbm().set_params(n_estimators=100), X_train, train["isFraud"],
                         X_val, val["isFraud"])
    calibrator = PlattCalibrator().fit(model.predict_proba(X_val)[:, 1], val["isFraud"])
    return {"model": model, "features": builder, "calibrator": calibrator, "name": "demo (dữ liệu giả)",
            "reference": build_reference(X_train)}


if __name__ == "__main__":
    DEMO_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(build_demo_bundle(make_fake_transactions()), DEMO_PATH)
    print(f"Saved {DEMO_PATH}")
