"""Theo dõi sau triển khai: dữ liệu đang chấm điểm có còn giống lúc train không?

Lúc chạy thật, nhãn gian lận về rất trễ (khách khiếu nại sau nhiều tuần), nên không đo được PR-AUC ngay.
Thứ đo được NGAY là đầu vào và điểm số. Hai dấu hiệu, mỗi đặc trưng một dòng:

    PSI            phân phối giá trị lệch bao nhiêu so với train (< 0,1 ổn; 0,1–0,25 để ý; > 0,25 báo động)
    tỉ lệ thiếu    một cột bỗng trống nhiều thường là đường ống dữ liệu hỏng, không phải khách đổi hành vi.
                   PSI bỏ qua giá trị thiếu nên không thấy lỗi này, phải đo riêng.

Báo động KHÔNG có nghĩa là model sai: nó là lời nhắc để người xem lại, rồi mới quyết định train lại.

Chạy trên 28 ngày test, theo từng tuần, kèm 2 sự cố giả lập:
    python -m src.monitor   ->  reports/monitoring.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import MODEL_NUMERIC

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "monitoring.md"

N_BINS = 10
PSI_WARNING, PSI_ALERT = 0.1, 0.25
MISSING_ALERT = 0.2        # tỉ lệ thiếu tăng thêm từ 20 điểm % trở lên
MIN_ROWS = 1000            # ít dòng hơn thì PSI dao động mạnh vì may rủi, không kết luận
LEVELS = ["ổn", "để ý", "báo động"]


def build_reference(X: pd.DataFrame) -> dict:
    """Tóm tắt phân phối lúc train: mốc chia nhóm, tỉ lệ mỗi nhóm, tỉ lệ thiếu. Nhỏ, lưu kèm model được."""
    reference = {}
    for col in MODEL_NUMERIC:
        values = X[col].dropna().to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, N_BINS + 1))) if len(values) else np.array([])
        inner = edges[1:-1]                                     # hai đầu để mở: giá trị lạ vẫn được đếm
        reference[col] = {"inner_edges": inner, "share": bin_shares(values, inner),
                          "missing": float(X[col].isna().mean())}
    return reference


def bin_shares(values: np.ndarray, inner_edges: np.ndarray) -> np.ndarray:
    """Tỉ lệ giá trị rơi vào từng nhóm."""
    if len(values) == 0:
        return np.full(len(inner_edges) + 1, np.nan)
    counts = np.bincount(np.searchsorted(inner_edges, values, side="right"), minlength=len(inner_edges) + 1)
    return counts / len(values)


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population Stability Index giữa hai bảng tỉ lệ (cộng số rất nhỏ để không lấy log của 0)."""
    if np.isnan(actual).any() or np.isnan(expected).any():
        return float("nan")
    expected, actual = np.clip(expected, 1e-6, None), np.clip(actual, 1e-6, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_table(reference: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Mỗi đặc trưng một dòng: PSI, tỉ lệ thiếu lúc train / bây giờ, mức cảnh báo. Đáng lo nhất đứng đầu."""
    rows = []
    for col, ref in reference.items():
        value = psi(ref["share"], bin_shares(X[col].dropna().to_numpy(dtype=float), ref["inner_edges"]))
        missing = float(X[col].isna().mean())
        level = 0
        if value > PSI_WARNING:
            level = 1
        if value > PSI_ALERT or missing - ref["missing"] >= MISSING_ALERT:
            level = 2
        rows.append({"feature": col, "psi": round(value, 3), "missing_train": round(ref["missing"], 3),
                     "missing_now": round(missing, 3), "level": level})
    table = pd.DataFrame(rows).sort_values(["level", "psi"], ascending=False, ignore_index=True)
    table["level"] = table["level"].map(lambda i: LEVELS[i])
    return table


def summarize(table: pd.DataFrame) -> dict:
    alerts = table.loc[table["level"] == "báo động", "feature"].tolist()
    return {"báo động": len(alerts), "để ý": int((table["level"] == "để ý").sum()),
            "đặc trưng báo động": ", ".join(alerts[:4]) or "–"}


def main() -> None:
    import joblib

    from src.data import load_transactions

    sys.stdout.reconfigure(encoding="utf-8")
    df = load_transactions()
    builder = joblib.load(ROOT / "models" / "model.joblib")["features"]
    reference = build_reference(builder.transform(df[df["split"] == "train"]))
    test = df[df["split"] == "test"]
    week = (test["day"] - test["day"].min()) // 7 + 1

    checks = {f"Tuần {w} của test": test[week == w] for w in sorted(week.unique())}
    last = checks[f"Tuần {week.max()} của test"]
    checks["Sự cố giả lập: số tiền gửi lên bằng xu thay vì đô"] = last.assign(
        TransactionAmt=last["TransactionAmt"] * 100)
    checks["Sự cố giả lập: cột C13 bị trống"] = last.assign(C13=np.nan)

    rows = {name: {"giao dịch": f"{len(part):,}",
                   **summarize(drift_table(reference, builder.transform(part)))}
            for name, part in checks.items()}
    lines = ["# Theo dõi drift trên 4 tuần test", "",
             "File này do `python -m src.monitor` tự sinh ra. Đừng sửa tay.", "",
             f"So {len(reference)} đặc trưng số với lúc train. Báo động khi PSI > {PSI_ALERT} "
             f"hoặc tỉ lệ thiếu tăng từ {MISSING_ALERT:.0%} trở lên.", "",
             pd.DataFrame(rows).T.to_markdown(disable_numparse=True), "",
             "## Tuần cuối: 8 đặc trưng lệch nhiều nhất", "",
             drift_table(reference, builder.transform(last)).head(8).to_markdown(index=False), ""]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
