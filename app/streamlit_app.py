"""Giao diện Sentinel (Streamlit, 100% Python).

Chạy (từ thư mục sentinel), sau khi đã chạy `python -m src.train`:
    streamlit run app/streamlit_app.py

Hai tab:
    1. Kết quả      : kéo thanh K (số lượt kiểm tra mỗi ngày), xem mỗi chiến lược chặn được bao nhiêu tiền
    2. Làm trưởng phòng : tự chọn giao dịch để kiểm tra, so điểm với model
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decision import compare_strategies  # noqa: E402

SCORED_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "test_scored.parquet"

# Tên ngắn để hiện trên biểu đồ (giải thích chi tiết ở README)
STRATEGY_NAMES = {
    "random": "Ngẫu nhiên",
    "amount": "Tiền lớn nhất",
    "probability": "Xác suất cao nhất",
    "expected_loss": "Xác suất × tiền",
    "oracle": "Biết trước (trần)",
}

GAME_ROWS = 20      # số giao dịch hiện ra mỗi ván
GAME_FRAUDS = 4     # trong đó có bao nhiêu vụ gian lận
GAME_CHECKS = 5     # người chơi được kiểm tra bao nhiêu giao dịch


@st.cache_data
def load_scored() -> pd.DataFrame:
    return pd.read_parquet(SCORED_PATH)


@st.cache_data
def strategy_table(k: int) -> pd.DataFrame:
    return compare_strategies(load_scored(), k=k)


# ---------------------------------------------------------------------------
# Tab 1: Kết quả
# ---------------------------------------------------------------------------

def results_tab() -> None:
    st.subheader("Mỗi ngày chỉ kiểm tra được K giao dịch: nên chọn cái nào?")
    scored = load_scored()
    st.caption(f"Mô phỏng trên {scored['day'].nunique()} ngày cuối (dữ liệu model chưa từng thấy), "
               f"trung bình {len(scored) / scored['day'].nunique():,.0f} giao dịch và "
               f"{scored['is_fraud'].sum() / scored['day'].nunique():.0f} vụ gian lận mỗi ngày.")

    k = st.slider("Số lượt kiểm tra mỗi ngày (K)", min_value=10, max_value=400, value=100, step=10)
    table = strategy_table(k).set_index("strategy").rename(index=STRATEGY_NAMES)
    table.index.name = "Chiến lược"

    chart = (table["share_of_fraud_amount_saved"] * 100).rename("% tiền gian lận chặn được")
    st.bar_chart(chart, horizontal=True, sort=False, x_label="% tiền gian lận chặn được")

    shown = pd.DataFrame({
        "Vụ bắt được / ngày": table["frauds_caught_per_day"].round(1),
        "Tỉ lệ kiểm tra trúng": (table["precision_at_k"] * 100).round(1).astype(str) + "%",
        "Tiền chặn được / ngày ($)": table["amount_saved_per_day"].round(0),
        "% tiền gian lận chặn được": (table["share_of_fraud_amount_saved"] * 100).round(1).astype(str) + "%",
    })
    st.dataframe(shown, width="stretch")
    st.info("Xếp theo **xác suất × tiền** (thiệt hại kỳ vọng) bắt được ÍT vụ hơn xếp theo xác suất, "
            "nhưng chặn được NHIỀU "
            "tiền hơn: nó ưu tiên vụ nghi ngờ vừa phải mà tiền lớn, thay vì vụ chắc chắn mà tiền nhỏ.")


# ---------------------------------------------------------------------------
# Tab 2: Trò chơi
# ---------------------------------------------------------------------------

def new_round(seed: int) -> pd.DataFrame:
    """Lấy 20 giao dịch của cùng một ngày: 4 vụ gian lận + 16 giao dịch thường, xáo trộn."""
    scored = load_scored()
    rng = np.random.default_rng(seed)
    day = rng.choice(scored["day"].unique())
    today = scored[scored["day"] == day]
    frauds = today[today["is_fraud"] == 1].sample(GAME_FRAUDS, random_state=seed)
    normal = today[today["is_fraud"] == 0].sample(GAME_ROWS - GAME_FRAUDS, random_state=seed)
    return pd.concat([frauds, normal]).sample(frac=1, random_state=seed).reset_index(drop=True)


def amount_saved(round_df: pd.DataFrame, chosen: pd.Series) -> float:
    """Tổng tiền gian lận chặn được trong các giao dịch đã chọn."""
    picked = round_df[chosen]
    return float(picked.loc[picked["is_fraud"] == 1, "amount"].sum())


def game_tab() -> None:
    st.subheader("Bạn là trưởng phòng chống gian lận")
    st.caption(f"Có {GAME_ROWS} giao dịch, trong đó {GAME_FRAUDS} vụ là gian lận (ngoài đời chỉ ~3,5%). "
               f"Bạn được kiểm tra {GAME_CHECKS} giao dịch. Chọn sao cho chặn được nhiều tiền nhất!")

    if "game_seed" not in st.session_state:
        st.session_state.game_seed = 0
    if st.button("Ván mới"):
        st.session_state.game_seed += 1

    round_df = new_round(st.session_state.game_seed)
    view = pd.DataFrame({
        "Kiểm tra?": False,
        "Số tiền ($)": round_df["amount"].round(2),
        "Loại sản phẩm": round_df["ProductCD"],
        "Thẻ": round_df["card4"],
        "Email người mua": round_df["P_emaildomain"].fillna("(trống)"),
        "Giờ": round_df["hour"],
    })
    edited = st.data_editor(view, hide_index=True, disabled=list(view.columns[1:]),
                            key=f"game_table_{st.session_state.game_seed}")
    chosen = edited["Kiểm tra?"].to_numpy()

    if chosen.sum() != GAME_CHECKS:
        st.write(f"Đã chọn {int(chosen.sum())}/{GAME_CHECKS} giao dịch.")
        return

    model_choice = np.zeros(len(round_df), dtype=bool)
    expected_loss = round_df["probability"] * round_df["amount"]
    model_choice[np.argsort(-expected_loss.to_numpy())[:GAME_CHECKS]] = True

    you, model = amount_saved(round_df, chosen), amount_saved(round_df, model_choice)
    total = float(round_df.loc[round_df["is_fraud"] == 1, "amount"].sum())
    left, right = st.columns(2)
    left.metric("Bạn chặn được", f"${you:,.2f}", f"{you / total:.0%} tổng tiền gian lận", delta_color="off")
    right.metric("Model chặn được", f"${model:,.2f}", f"{model / total:.0%} tổng tiền gian lận",
                 delta_color="off")
    if you > model:
        st.success("Bạn thắng model! 🎉")
    elif you == model:
        st.info("Hoà!")
    else:
        st.error("Model thắng ván này.")

    with st.expander("Xem đáp án"):
        answer = view.drop(columns="Kiểm tra?").assign(
            **{"Gian lận?": np.where(round_df["is_fraud"] == 1, "✔", ""),
               "Model chọn": np.where(model_choice, "✔", ""),
               "Xác suất model": (round_df["probability"] * 100).round(1).astype(str) + "%"})
        st.dataframe(answer, hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="Sentinel", page_icon="🛡️", layout="centered")
    st.title("🛡️ Sentinel – chống gian lận theo chi phí")
    if not SCORED_PATH.exists():
        st.error("Chưa có dữ liệu đã chấm điểm. Chạy `python -m src.train` trước (xem README).")
        return
    tab_results, tab_game = st.tabs(["Kết quả", "Làm trưởng phòng"])
    with tab_results:
        results_tab()
    with tab_game:
        game_tab()


main()
