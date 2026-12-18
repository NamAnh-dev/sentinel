"""Hai model được so sánh và các hàm đánh giá.

    1. Logistic Regression: đơn giản, dễ giải thích, làm mốc so sánh.
    2. LightGBM: nhiều cây quyết định ghép lại, thường mạnh nhất với dữ liệu dạng bảng.

Lưu ý quan trọng: KHÔNG dùng class_weight="balanced" ở đây.
Bước ra quyết định cần XÁC SUẤT ĐÚNG (p = 0.1 nghĩa là ~10% số giao dịch như vậy là gian lận),
để tính "thiệt hại kỳ vọng = p × số tiền". Cân bằng lớp làm xác suất bị thổi phồng.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import MODEL_CATEGORICAL, MODEL_NUMERIC

SEED = 42


def build_logistic_regression():
    """Cột số: điền giá trị thiếu bằng trung vị, chuẩn hoá. Cột chữ: one-hot (giá trị hiếm gộp chung)."""
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="missing"),
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100),
    )
    preprocess = ColumnTransformer([
        ("numeric", numeric, MODEL_NUMERIC),
        ("categorical", categorical, MODEL_CATEGORICAL),
    ])
    return make_pipeline(preprocess, LogisticRegression(max_iter=2000))


def build_lightgbm():
    """LightGBM tự xử lý giá trị thiếu và cột kiểu category, không cần one-hot."""
    return lgb.LGBMClassifier(
        n_estimators=2000,        # tối đa; early stopping sẽ dừng sớm hơn
        learning_rate=0.05,
        num_leaves=64,
        min_child_samples=100,    # mỗi lá cần ít nhất 100 giao dịch, tránh học thuộc
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        verbose=-1,
    )


def fit_lightgbm(model, X_train, y_train, X_val, y_val):
    """Train LightGBM, dừng khi PR-AUC trên validation không tăng thêm sau 100 vòng."""
    model.fit(
        X_train, y_train,
        eval_X=X_val,
        eval_y=y_val,
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


class PlattCalibrator:
    """Hiệu chỉnh xác suất bằng Platt scaling: p_mới = sigmoid(a * logit(p_cũ) + b).

    Học a, b trên VALIDATION (dữ liệu model chưa thấy lúc train). Vì đây là hàm đồng biến,
    thứ tự xếp hạng theo xác suất KHÔNG đổi; chỉ giá trị xác suất đúng hơn. Điều đó quan trọng
    khi nhân xác suất với số tiền để ra "thiệt hại kỳ vọng".
    """

    def fit(self, probabilities, y_true) -> "PlattCalibrator":
        self.model = LogisticRegression().fit(self._logit(probabilities), y_true)
        return self

    def predict(self, probabilities) -> np.ndarray:
        return self.model.predict_proba(self._logit(probabilities))[:, 1]

    @staticmethod
    def _logit(probabilities) -> np.ndarray:
        p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)


def evaluate(y_true, probabilities) -> dict:
    """Các chỉ số không phụ thuộc ngưỡng.

    - pr_auc : diện tích dưới đường Precision–Recall, hợp với dữ liệu lệch (3,5% gian lận)
    - roc_auc: khả năng xếp giao dịch gian lận cao hơn giao dịch thường
    - brier  : sai số bình phương của xác suất, càng nhỏ càng tốt (đo độ "đúng" của xác suất)
    """
    return {
        "pr_auc": average_precision_score(y_true, probabilities),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "brier": brier_score_loss(y_true, probabilities),
    }


def calibration_table(y_true, probabilities, n_bins: int = 10) -> pd.DataFrame:
    """So xác suất model đưa ra với tỉ lệ gian lận thật, theo từng nhóm xác suất.

    Model "đúng xác suất" thì hai cột predicted và actual gần nhau.
    Chia nhóm theo phân vị (mỗi nhóm cùng số giao dịch), vì phần lớn xác suất rất nhỏ.
    """
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(probabilities)})
    df["bin"] = pd.qcut(df["p"], q=n_bins, duplicates="drop")
    table = df.groupby("bin", observed=True).agg(
        n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    return table.reset_index(drop=True).round(4)


def top_feature_contributions(model, X: pd.DataFrame, n: int = 10) -> pd.Series:
    """Đặc trưng nào ảnh hưởng nhiều nhất tới dự đoán (trung bình |SHAP|).

    LightGBM tự tính được giá trị SHAP (pred_contrib=True), không cần cài thêm thư viện shap.
    SHAP của một đặc trưng = nó đẩy dự đoán lên/xuống bao nhiêu so với mức trung bình.
    """
    contributions = model.predict(X, pred_contrib=True)   # cột cuối là giá trị gốc (bias)
    mean_abs = np.abs(contributions[:, :-1]).mean(axis=0)
    return pd.Series(mean_abs, index=X.columns).sort_values(ascending=False).head(n).round(4)


def population_stability_index(expected, actual, n_bins: int = 10) -> float:
    """PSI: phân phối của một đặc trưng đã thay đổi bao nhiêu giữa train và test (drift).

    Quy ước hay dùng: < 0.1 ổn định, 0.1–0.25 thay đổi vừa, > 0.25 thay đổi lớn.
    Chia nhóm theo phân vị của train; giá trị thiếu được bỏ qua.
    """
    expected = pd.Series(expected).dropna().to_numpy(dtype=float)
    actual = pd.Series(actual).dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:       # đặc trưng gần như chỉ có 1 giá trị
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    expected_share = np.histogram(expected, edges)[0] / len(expected)
    actual_share = np.histogram(actual, edges)[0] / len(actual)
    # Thêm số rất nhỏ để không lấy log của 0
    expected_share = np.clip(expected_share, 1e-6, None)
    actual_share = np.clip(actual_share, 1e-6, None)
    return float(np.sum((actual_share - expected_share) * np.log(actual_share / expected_share)))
