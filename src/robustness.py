"""Kiểm tra độ vững của kết quả: "xác suất × tiền chặn 63% so với 45%" có phải nhờ may mắn không?

Hai cách kiểm tra, dùng lại file test đã chấm điểm (data/processed/test_scored.parquet, do src.train ghi):

1. Theo từng tuần: chia 28 ngày test thành 4 tuần, xem cách chọn nào thắng ở mỗi tuần.
   Nếu chỉ thắng nhờ 1–2 ngày có vụ gian lận tiền rất lớn thì sẽ thấy tuần thắng tuần thua.
2. Bootstrap theo ngày: lấy ngẫu nhiên có hoàn lại 28 ngày từ 28 ngày test (2.000 lần), mỗi lần tính
   chênh lệch "% tiền chặn được" giữa hai cách chọn. Khoảng 95% của chênh lệch không chứa 0
   thì khác biệt khó là do may mắn với vài ngày cụ thể.
   Lấy mẫu theo NGÀY (không theo giao dịch) vì các giao dịch trong cùng ngày dùng chung 100 lượt kiểm tra.

Chạy:  python -m src.robustness
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.decision import simulate

SCORED_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "test_scored.parquet"
REPORT_PATH = Path(__file__).resolve().parents[1] / "reports" / "robustness.md"
DAILY_CAPACITY = 100
COMPARED = ["probability", "expected_loss", "amount"]


def daily_results(test: pd.DataFrame, strategies: list[str], k: int = DAILY_CAPACITY) -> pd.DataFrame:
    """Kết quả từng ngày của nhiều cách chọn: mỗi dòng một (ngày, cách chọn)."""
    frames = [simulate(test, strategy, k).assign(strategy=strategy) for strategy in strategies]
    return pd.concat(frames, ignore_index=True)


def share_saved(daily: pd.DataFrame) -> float:
    """% tiền gian lận chặn được = tổng tiền chặn được / tổng tiền của mọi vụ gian lận (các ngày đã cho)."""
    total = daily["fraud_amount_total"].sum()
    return float(daily["amount_saved"].sum() / total) if total > 0 else float("nan")


def weekly_table(daily: pd.DataFrame) -> pd.DataFrame:
    """% tiền chặn được của từng cách chọn trong từng tuần (tuần 1 = 7 ngày test đầu tiên)."""
    first_day = daily["day"].min()
    week = (daily["day"] - first_day) // 7 + 1
    table = daily.assign(week=week).groupby(["week", "strategy"]).apply(share_saved, include_groups=False)
    return table.unstack("strategy")


def bootstrap_difference(
    daily: pd.DataFrame, better: str, worse: str, n_rounds: int = 2000, seed: int = 0
) -> dict:
    """Bootstrap theo ngày cho chênh lệch % tiền chặn được giữa hai cách chọn (better − worse).

    Trả về: chênh lệch thật, khoảng 95% (phân vị 2,5 và 97,5) và tỉ lệ lần bootstrap mà better thua.
    """
    days = np.sort(daily["day"].unique())
    a = daily[daily["strategy"] == better].set_index("day").loc[days]
    b = daily[daily["strategy"] == worse].set_index("day").loc[days]
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_rounds):
        picked = rng.choice(len(days), size=len(days), replace=True)
        differences.append(share_saved(a.iloc[picked]) - share_saved(b.iloc[picked]))
    differences = np.array(differences)
    return {
        "difference": share_saved(a) - share_saved(b),
        "low": float(np.percentile(differences, 2.5)),
        "high": float(np.percentile(differences, 97.5)),
        "share_rounds_worse": float((differences <= 0).mean()),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # in được tiếng Việt trên Windows
    if not SCORED_PATH.exists():
        raise FileNotFoundError(f"Không thấy {SCORED_PATH}. Chạy `python -m src.train` trước.")
    test = pd.read_parquet(SCORED_PATH)
    daily = daily_results(test, COMPARED)

    weeks = (weekly_table(daily) * 100).round(1)
    vs_probability = bootstrap_difference(daily, "expected_loss", "probability")
    vs_amount = bootstrap_difference(daily, "expected_loss", "amount")

    def line(name: str, result: dict) -> str:
        return (
            f"| {name} | {result['difference'] * 100:+.1f} điểm % | "
            f"[{result['low'] * 100:+.1f}; {result['high'] * 100:+.1f}] | "
            f"{result['share_rounds_worse'] * 100:.1f}% |"
        )

    report = "\n".join([
        "# Kiểm tra độ vững của kết quả (sinh tự động bởi `python -m src.robustness`)",
        "",
        f"Dữ liệu: {test['day'].nunique()} ngày test, mỗi ngày kiểm tra {DAILY_CAPACITY} giao dịch.",
        "",
        "## 1. % tiền gian lận chặn được theo từng tuần",
        "",
        weeks.to_markdown(),
        "",
        "## 2. Bootstrap theo ngày (2.000 lần): xác suất × tiền tốt hơn bao nhiêu?",
        "",
        "| So với | Chênh lệch | Khoảng 95% | Tỉ lệ lần bootstrap thua |",
        "| --- | ---: | ---: | ---: |",
        line("xếp theo xác suất", vs_probability),
        line("xếp theo số tiền", vs_amount),
        "",
    ])
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
