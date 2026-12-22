"""Train, đánh giá, và mô phỏng quyết định "mỗi ngày kiểm tra K giao dịch".

Chạy (từ thư mục sentinel):
    python -m src.train

Kết quả:
    reports/results.md                 toàn bộ số liệu (tự sinh, đừng sửa tay)
    reports/strategies_by_k.png        biểu đồ so sánh chiến lược theo K
    models/model.joblib                model được chọn + bộ tạo đặc trưng
    data/processed/test_scored.parquet giao dịch test kèm xác suất (dùng cho app)

Quy trình:
    train (126 ngày) -> học model
    val   (28 ngày)  -> dừng sớm LightGBM, chọn model
    test  (28 ngày cuối) -> chỉ dùng để báo cáo
"""

import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")   # vẽ ra file, không mở cửa sổ
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import load_transactions  # noqa: E402
from src.decision import STRATEGIES, compare_strategies  # noqa: E402
from src.features import FeatureBuilder  # noqa: E402
from src.model import (  # noqa: E402
    PlattCalibrator,
    build_lightgbm,
    build_logistic_regression,
    calibration_table,
    evaluate,
    fit_lightgbm,
    population_stability_index,
    top_feature_contributions,
)
from src.monitor import build_reference  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "results.md"
CHART_PATH = ROOT / "reports" / "strategies_by_k.png"
MODEL_PATH = ROOT / "models" / "model.joblib"
SCORED_PATH = ROOT / "data" / "processed" / "test_scored.parquet"

DAILY_CAPACITY = 100           # số lượt kiểm tra mỗi ngày (câu hỏi chính của project)
K_VALUES = [25, 50, 100, 200, 400]


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # in được tiếng Việt trên Windows, kể cả khi ghi ra file
    df = load_transactions()
    parts = {name: df[df["split"] == name] for name in ["train", "val", "test"]}
    for name, part in parts.items():
        print(f"{name:5s}: {len(part):7,} giao dịch, {part['day'].nunique()} ngày, "
              f"{part['isFraud'].mean():.2%} gian lận")

    builder = FeatureBuilder().fit(parts["train"])
    X = {name: builder.transform(part) for name, part in parts.items()}
    y = {name: part["isFraud"] for name, part in parts.items()}

    # --- 1. Hai model ---------------------------------------------------------
    print("Đang train Logistic Regression...")
    logistic = build_logistic_regression().fit(X["train"], y["train"])
    print("Đang train LightGBM...")
    lightgbm = fit_lightgbm(build_lightgbm(), X["train"], y["train"], X["val"], y["val"])

    models = {"logistic_regression": logistic, "lightgbm": lightgbm}
    probabilities = {name: {part: m.predict_proba(X[part])[:, 1] for part in ["val", "test"]}
                     for name, m in models.items()}

    rows = []
    for name in models:
        val_metrics = evaluate(y["val"], probabilities[name]["val"])
        test_metrics = evaluate(y["test"], probabilities[name]["test"])
        rows.append({"model": name, "val_pr_auc": val_metrics["pr_auc"],
                     **{f"test_{k}": v for k, v in test_metrics.items()}})
    model_table = pd.DataFrame(rows).round(4)
    print(model_table.to_string(index=False))

    # Chọn model theo PR-AUC trên VALIDATION
    best_name = model_table.loc[model_table["val_pr_auc"].idxmax(), "model"]
    best_model = models[best_name]
    print(f"Model được chọn: {best_name}")

    # Hiệu chỉnh xác suất: học trên validation, áp dụng cho test
    calibrator = PlattCalibrator().fit(probabilities[best_name]["val"], y["val"])
    raw_test_probability = probabilities[best_name]["test"]
    test_probability = calibrator.predict(raw_test_probability)
    calibration_summary = pd.DataFrame([
        {"probabilities": "gốc (chưa hiệu chỉnh)", **evaluate(y["test"], raw_test_probability)},
        {"probabilities": "đã hiệu chỉnh (Platt)", **evaluate(y["test"], test_probability)},
    ]).round(4)
    print(calibration_summary.to_string(index=False))

    # --- 2. Ra quyết định trên các ngày test ----------------------------------
    test = pd.DataFrame({
        "day": parts["test"]["day"].to_numpy(),
        "amount": parts["test"]["TransactionAmt"].to_numpy(),
        "probability": test_probability,
        "is_fraud": y["test"].to_numpy(),
        "ProductCD": parts["test"]["ProductCD"].to_numpy(),
        "card4": parts["test"]["card4"].to_numpy(),
        "P_emaildomain": parts["test"]["P_emaildomain"].to_numpy(),
        "hour": parts["test"]["hour"].to_numpy(),
    })
    decision_table = compare_strategies(test, k=DAILY_CAPACITY).round(4)
    # Để so sánh: nếu dùng xác suất CHƯA hiệu chỉnh thì "expected_loss" chặn được bao nhiêu?
    raw_expected_loss = compare_strategies(test.assign(probability=raw_test_probability), k=DAILY_CAPACITY)
    raw_share = raw_expected_loss.set_index("strategy").loc["expected_loss", "share_of_fraud_amount_saved"]
    print(decision_table.to_string(index=False))
    by_k = pd.concat([compare_strategies(test, k).assign(k=k) for k in K_VALUES], ignore_index=True)
    draw_chart(by_k)

    # --- 3. Hiểu model: độ đúng của xác suất, đặc trưng quan trọng, drift -------
    calibration = calibration_table(y["test"], raw_test_probability).join(
        calibration_table(y["test"], test_probability)[["predicted"]].rename(
            columns={"predicted": "predicted_after_platt"}))
    if best_name == "lightgbm":
        sample = X["test"].sample(20_000, random_state=42)
        contributions = top_feature_contributions(best_model, sample)
    else:
        contributions = pd.Series(dtype=float)
    drift = pd.Series({
        col: population_stability_index(X["train"][col], X["test"][col])
        for col in ["amount_log", "card1_count", "C1", "C13", "D1", "D15", "hour", "dist1"]
    }).sort_values(ascending=False).round(3)

    write_report(parts, model_table, best_name, decision_table, raw_share, by_k,
                 calibration, calibration_summary, contributions, drift)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": best_model, "features": builder, "calibrator": calibrator, "name": best_name,
                 "reference": build_reference(X["train"])}, MODEL_PATH)
    SCORED_PATH.parent.mkdir(parents=True, exist_ok=True)
    test.to_parquet(SCORED_PATH, index=False)
    print(f"Đã lưu model vào {MODEL_PATH} và dữ liệu test đã chấm điểm vào {SCORED_PATH}")


def draw_chart(by_k: pd.DataFrame) -> None:
    """Biểu đồ: % số tiền gian lận chặn được theo số lượt kiểm tra mỗi ngày."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for strategy in STRATEGIES:
        rows = by_k[by_k["strategy"] == strategy]
        style = "--" if strategy == "oracle" else "-"
        ax.plot(rows["k"], rows["share_of_fraud_amount_saved"] * 100, style, marker="o", label=strategy)
    ax.axvline(DAILY_CAPACITY, color="gray", linestyle=":", label=f"K = {DAILY_CAPACITY}")
    ax.set_xlabel("Số giao dịch kiểm tra mỗi ngày (K)")
    ax.set_ylabel("% số tiền gian lận chặn được")
    ax.set_title("Chặn được bao nhiêu tiền gian lận với K lượt kiểm tra mỗi ngày? (28 ngày test)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    CHART_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(CHART_PATH, dpi=120)
    plt.close(fig)


def write_report(parts, model_table, best_name, decision_table, raw_share, by_k,
                 calibration, calibration_summary, contributions, drift):
    k_table = by_k.pivot(index="k", columns="strategy", values="share_of_fraud_amount_saved")
    lines = [
        "# Kết quả – Sentinel (IEEE-CIS)",
        "",
        "File này do `python -m src.train` tự sinh ra. Đừng sửa tay.",
        "",
        "## Dữ liệu (chia theo thời gian)",
        "",
        "| Phần | Ngày | Giao dịch | Tỉ lệ gian lận |",
        "| --- | --- | ---: | ---: |",
        *[f"| {name} | {p['day'].min()}–{p['day'].max()} | {len(p):,} | {p['isFraud'].mean():.2%} |"
          for name, p in parts.items()],
        "",
        "## 1. So sánh model",
        "",
        model_table.to_markdown(index=False),
        "",
        f"Model được chọn (theo PR-AUC trên validation): **{best_name}**",
        "",
        f"## 2. Mỗi ngày kiểm tra {DAILY_CAPACITY} giao dịch: chọn cái nào? (28 ngày test)",
        "",
        "Dùng xác suất đã hiệu chỉnh (Platt, học trên validation).",
        "",
        decision_table.to_markdown(index=False),
        "",
        f"So sánh: nếu dùng xác suất CHƯA hiệu chỉnh, `expected_loss` chặn được {raw_share:.1%} "
        "số tiền gian lận.",
        "",
        "## 3. % số tiền gian lận chặn được theo K (số lượt kiểm tra mỗi ngày)",
        "",
        k_table.round(3).to_markdown(),
        "",
        "![Biểu đồ](strategies_by_k.png)",
        "",
        "## 4. Xác suất có đúng không? (calibration, test, 10 nhóm bằng nhau)",
        "",
        "`predicted` = xác suất gốc của model, `actual` = tỉ lệ gian lận thật, "
        "`predicted_after_platt` = sau khi hiệu chỉnh.",
        "",
        calibration.to_markdown(index=False),
        "",
        calibration_summary.to_markdown(index=False),
        "",
        "## 5. Đặc trưng ảnh hưởng nhiều nhất (trung bình |SHAP|, 20.000 giao dịch test)",
        "",
        (contributions.to_frame("mean_abs_shap").to_markdown() if len(contributions)
         else "(chỉ có với LightGBM)"),
        "",
        "## 6. Dữ liệu có thay đổi theo thời gian không? (PSI giữa train và test)",
        "",
        drift.to_frame("psi").to_markdown(),
        "",
    ]
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Đã ghi báo cáo vào {REPORT_PATH}")


if __name__ == "__main__":
    main()
