"""API chấm điểm giao dịch.

Chạy:  uvicorn app.api:app --port 8000      rồi mở http://localhost:8000/docs
Hoặc:  docker compose up --build

    GET  /health   sống chưa, đang dùng model nào
    POST /score    chấm một loạt giao dịch
    POST /review   chọn k giao dịch nên kiểm tra (xác suất × tiền cao nhất)
    GET  /drift    các giao dịch gần đây có còn giống lúc train không

Chọn model: tìm model.joblib rồi tới demo.joblib trong các thư mục MODEL_DIRS (mặc định: models/).
"""

import logging
import os
import time
from collections import deque
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, create_model

from src.data import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS
from src.monitor import MIN_ROWS, drift_table
from src.scoring import load_bundle, pick_for_review, score, to_frame

MODEL_DIRS = os.environ.get("MODEL_DIRS", str(Path(__file__).resolve().parents[1] / "models"))
MAX_BATCH = 1000
RECENT_ROWS = 20_000      # số giao dịch gần nhất giữ lại để đo drift (~1 tuần)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("sentinel")

# Mỗi giao dịch: TransactionDT và TransactionAmt bắt buộc, còn lại được thiếu (dữ liệu thật thiếu rất nhiều).
# extra="forbid": gõ sai tên trường thì báo lỗi 422, thay vì âm thầm coi là thiếu rồi chấm sai.
Transaction = create_model(
    "Transaction",
    __config__=ConfigDict(extra="forbid", allow_inf_nan=False),
    TransactionDT=(float, Field(ge=0, description="số giây tính từ mốc của bộ dữ liệu")),
    TransactionAmt=(float, Field(gt=0, description="số tiền (đô la)")),
    **{col: (float | None, None) for col in NUMERIC_COLUMNS if col != "TransactionAmt"},
    **{col: (str | None, None) for col in [*CATEGORICAL_COLUMNS, "DeviceType"]},
)


class ScoreRequest(BaseModel):
    transactions: list[Transaction] = Field(min_length=1, max_length=MAX_BATCH)


class ReviewRequest(ScoreRequest):
    k: int = Field(default=100, ge=1, description="số giao dịch đội kiểm tra xem được")


def find_model(folders: str) -> Path:
    """Model thật ở bất kỳ thư mục nào cũng được ưu tiên hơn model demo."""
    paths = [Path(folder) / name for name in ("model.joblib", "demo.joblib")
             for folder in folders.split(os.pathsep)]
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("Chưa có model. Chạy python -m src.train, hoặc python -m src.demo_model để thử.")


def create_app(bundle: dict | None = None) -> FastAPI:
    """Tạo app. Test truyền bundle vào; chạy thật thì đọc từ file một lần lúc khởi động."""
    app = FastAPI(title="Sentinel")
    bundle = bundle or load_bundle(find_model(MODEL_DIRS))
    recent: deque[pd.DataFrame] = deque()   # chỉ nằm trong bộ nhớ của MỘT tiến trình, khởi động lại là mất

    def score_and_remember(request: ScoreRequest) -> pd.DataFrame:
        scores, X = score(bundle, to_frame([t.model_dump() for t in request.transactions]))
        recent.append(X)
        while sum(len(part) for part in recent) - len(recent[0]) >= RECENT_ROWS:
            recent.popleft()
        return scores.round(6)

    @app.middleware("http")
    async def log_latency(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        # Không ghi nội dung giao dịch vào log: đó là dữ liệu khách hàng
        log.info("%s %s %s %.1fms", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - start) * 1000)
        return response

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model": bundle["name"], "model_version": bundle.get("version", "test")}

    @app.post("/score")
    def score_endpoint(request: ScoreRequest) -> dict:
        return {"model_version": bundle.get("version", "test"),
                "scores": score_and_remember(request).to_dict("records")}

    @app.post("/review")
    def review_endpoint(request: ReviewRequest) -> dict:
        scores = score_and_remember(request)
        return {"model_version": bundle.get("version", "test"),
                "review": [{"position": int(i), **scores.iloc[i].to_dict()}
                           for i in pick_for_review(scores, request.k)]}

    @app.get("/drift")
    def drift_endpoint() -> dict:
        n = sum(len(part) for part in recent)
        if "reference" not in bundle:
            raise HTTPException(503, "Model lưu từ trước khi có phần theo dõi. Chạy lại python -m src.train")
        if n < MIN_ROWS:
            return {"rows": n, "status": f"chưa đủ dữ liệu (cần {MIN_ROWS})", "features": []}
        table = drift_table(bundle["reference"], pd.concat(recent))
        flagged = table[table["level"] != "ổn"]
        return {"rows": n, "status": table["level"].iloc[0],
                "features": flagged.astype(object).where(flagged.notna(), None).to_dict("records")}

    return app


def __getattr__(name: str):
    """Chỉ nạp model khi uvicorn thật sự cần `app`: import file này trong test thì không cần file model."""
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
