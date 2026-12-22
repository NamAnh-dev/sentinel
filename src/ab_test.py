"""Thiết kế A/B test: muốn CHỨNG MINH "xác suất × tiền" tốt hơn "xác suất" ngoài đời thì chạy bao nhiêu ngày?

Mô phỏng trên dữ liệu cũ (63% so với 45%) chưa phải bằng chứng cuối cùng: kẻ gian đổi cách làm, người kiểm tra
có thể sai. Trước khi đổi quy trình thật, đội chống gian lận sẽ đòi một thí nghiệm.

VÌ SAO KHÔNG CHIA TỪNG GIAO DỊCH như A/B test nút bấm? Hai nhóm dùng CHUNG 100 lượt kiểm tra mỗi ngày: nhóm A
lấy nhiều lượt thì nhóm B còn ít (interference). Ba cách chia được so:

    theo ngày            mỗi ngày bốc thăm một cách chọn cho cả đội (100 lượt)
    theo thẻ, cố định    mỗi thẻ bốc thăm MỘT lần vào một nhóm, mỗi nhóm có đội riêng 50 lượt, chạy cùng ngày
    theo thẻ, bốc lại    như trên nhưng mỗi ngày bốc thăm lại

Hai cách sau so hai nhóm TRONG cùng một ngày, nên bỏ được dao động "ngày này nhiều gian lận hơn ngày kia".
Nhưng cách cố định có bẫy: nhóm nào lỡ nhận các thẻ gian lận tiền lớn thì hơn ở MỌI ngày. Thứ được bốc thăm
chỉ là 2 nhóm, không phải N ngày, nên t-test theo ngày tự tin quá mức. A/A test bắt được lỗi này.

Chỉ số chính: tiền gian lận chặn được mỗi ngày. Kiểm định: t-test (theo ngày: hai mẫu; theo thẻ: từng cặp).

Cách tính công suất (power): lấy ngẫu nhiên có hoàn lại các ngày từ 28 ngày test, giả lập thí nghiệm N ngày,
lặp nhiều lần, đếm bao nhiêu % số lần ra p < 0,05. Làm thêm A/A test (hai nhóm dùng CÙNG cách chọn): phải ra
~5%, nếu cao hơn thì chính cách chia / kiểm định bị sai.

Chạy (~20 giây): python -m src.ab_test   ->  reports/ab_test.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.data import load_transactions
from src.decision import review_one_day

ROOT = Path(__file__).resolve().parents[1]
SCORED_PATH = ROOT / "data" / "processed" / "test_scored.parquet"
REPORT_PATH = ROOT / "reports" / "ab_test.md"

CONTROL, TREATMENT = "probability", "expected_loss"
CAPACITY = 100
N_CARD_SPLITS = 40                         # số lần chia thẻ khác nhau, để không phụ thuộc một lần bốc thăm
N_EXPERIMENTS = 2000
DURATIONS = [6, 14, 20, 28, 32, 36, 42, 56, 84]   # số chẵn, để chia đều ngày cho hai nhóm
ALPHA, TARGET_POWER = 0.05, 0.8


def saved(day: pd.DataFrame, strategy: str, k: int) -> float:
    """Tiền gian lận chặn được trong một ngày."""
    return review_one_day(day, strategy, k, np.random.default_rng(0))["amount_saved"]


def by_day_table(test: pd.DataFrame) -> np.ndarray:
    """Mảng (ngày, 2): cả đội 100 lượt dùng cách cũ / cách mới thì mỗi ngày chặn được bao nhiêu."""
    return np.array([[saved(day, s, CAPACITY) for s in (CONTROL, TREATMENT)]
                     for _, day in test.groupby("day")])


def by_card_table(test: pd.DataFrame, n_splits: int = N_CARD_SPLITS, seed: int = 0) -> np.ndarray:
    """Mảng (lần chia, ngày, nhóm, cách chọn): hai nhóm thẻ, mỗi nhóm 50 lượt."""
    rng = np.random.default_rng(seed)
    cards = test["card"].unique()
    result = []
    for _ in range(n_splits):
        in_b = test["card"].map(dict(zip(cards, rng.random(len(cards)) < 0.5, strict=True)))
        result.append([[[saved(group, s, CAPACITY // 2) for s in (CONTROL, TREATMENT)]
                        for group in (day[~in_b[day.index]], day[in_b[day.index]])]
                       for _, day in test.groupby("day")])
    return np.array(result)


def power_by_day(table: np.ndarray, n_days: int, same: bool, rng: np.random.Generator) -> float:
    """Tỉ lệ thí nghiệm ra p < 0,05 khi chia theo ngày. same = True là A/A test."""
    half = n_days // 2
    picked = rng.integers(len(table), size=(N_EXPERIMENTS, n_days))
    control = table[picked[:, :half], 0]
    treatment = table[picked[:, half:], 0 if same else 1]
    return float((stats.ttest_ind(control, treatment, axis=1, equal_var=False).pvalue < ALPHA).mean())


def power_by_card(table: np.ndarray, n_days: int, same: bool, rng: np.random.Generator,
                  redraw_daily: bool = True) -> float:
    """Tỉ lệ thí nghiệm ra p < 0,05 khi chia theo thẻ, bốc thăm lại mỗi ngày hoặc giữ nguyên một cách chia."""
    size = (N_EXPERIMENTS, n_days if redraw_daily else 1)
    split = rng.integers(len(table), size=size)
    a = rng.integers(2, size=size)             # bốc thăm nhóm nào giữ cách cũ, nhóm còn lại dùng cách mới
    days = rng.integers(table.shape[1], size=(N_EXPERIMENTS, n_days))
    control = table[split, days, a, 0]
    treatment = table[split, days, 1 - a, 0 if same else 1]
    return float((stats.ttest_rel(control, treatment, axis=1).pvalue < ALPHA).mean())


def days_needed(power: pd.Series) -> str:
    enough = power[power >= TARGET_POWER]
    return f"{enough.index[0]} ngày" if len(enough) else f"hơn {power.index[-1]} ngày"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    test = pd.read_parquet(SCORED_PATH)
    raw = load_transactions()
    test["card"] = raw.loc[raw["split"] == "test", "card1"].to_numpy()   # cùng thứ tự dòng với src/train.py

    day_table, card_table = by_day_table(test), by_card_table(test)
    rng = np.random.default_rng(0)
    rows = {n: {"Theo ngày": power_by_day(day_table, n, False, rng),
                "Theo thẻ, bốc lại": power_by_card(card_table, n, False, rng),
                "Theo thẻ, cố định": power_by_card(card_table, n, False, rng, redraw_daily=False),
                "A/A theo ngày": power_by_day(day_table, n, True, rng),
                "A/A thẻ, bốc lại": power_by_card(card_table, n, True, rng),
                "A/A thẻ, cố định": power_by_card(card_table, n, True, rng, redraw_daily=False)}
            for n in DURATIONS}
    power = pd.DataFrame(rows).T
    shown = power.map(lambda v: f"{v:.0%}").rename_axis("Số ngày chạy")

    gain = day_table[:, 1] - day_table[:, 0]
    card_gain = card_table[:, :, 1, 1] - card_table[:, :, 0, 0]
    lines = [
        "# Thiết kế A/B test cho hàng đợi kiểm tra", "",
        "File này do `python -m src.ab_test` tự sinh ra. Đừng sửa tay.", "",
        f"- Cách cũ (nhóm A): xếp theo xác suất, chặn {day_table[:, 0].mean():,.0f} đô / ngày.",
        f"- Cách mới (nhóm B): xác suất × tiền, chặn {day_table[:, 1].mean():,.0f} đô / ngày "
        f"(+{gain.mean():,.0f}, tức +{gain.mean() / day_table[:, 0].mean():.0%}).",
        "- Dao động tiền chặn được giữa các ngày (độ lệch chuẩn, cách cũ): "
        f"{day_table[:, 0].std(ddof=1):,.0f} đô.",
        f"- Chênh lệch hai nhóm thẻ trong cùng ngày: trung bình {card_gain.mean():,.0f} đô, "
        f"độ lệch chuẩn {card_gain.std(axis=1, ddof=1).mean():,.0f} đô.",
        "", f"## Công suất: xác suất phát hiện ra khác biệt (p < {ALPHA})", "",
        shown.to_markdown(disable_numparse=True), "",
        f"Cần để đạt {TARGET_POWER:.0%}: chia theo ngày **{days_needed(power['Theo ngày'])}**, "
        f"chia theo thẻ bốc lại mỗi ngày **{days_needed(power['Theo thẻ, bốc lại'])}**.", "",
        f"Ba cột A/A (hai nhóm dùng cùng một cách chọn) phải quanh {ALPHA:.0%}. Cột nào cao hơn hẳn thì cách "
        "chia đó **báo khác biệt giả**, và công suất của nó không dùng được.", "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
