"""Đo độ trễ của API đang chạy (docker compose up, hoặc uvicorn).

Chạy (~30 giây): python -m src.benchmark_api   ->  reports/api_latency.md

Đo từ phía người gọi, gồm cả thời gian đóng gói JSON và đi qua mạng nội bộ. Báo p50 và p95,
không báo trung bình: trung bình che mất những lần chậm, mà người dùng thì nhớ những lần chậm.
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.scoring import INPUT_COLUMNS
from src.synthetic import make_fake_transactions

REPORT_PATH = Path(__file__).resolve().parents[1] / "reports" / "api_latency.md"
# (số giao dịch mỗi lần gọi, tổng số lần gọi, số người gọi cùng lúc)
SCENARIOS = [(1, 300, 1), (1, 300, 8), (100, 100, 1), (1000, 30, 1)]
WARM_UP_CALLS = 20


def make_payload(size: int) -> dict:
    part = make_fake_transactions(n_days=10, per_day=100)[INPUT_COLUMNS].head(size).astype(object)
    return {"transactions": part.where(part.notna(), None).to_dict("records")}


def measure(client: httpx.Client, size: int, calls: int, callers: int) -> dict:
    payload = make_payload(size)

    def one_call(_) -> float:
        start = time.perf_counter()
        client.post("/score", json=payload).raise_for_status()
        return (time.perf_counter() - start) * 1000

    for i in range(WARM_UP_CALLS):       # vài lần đầu luôn chậm hơn, không tính
        one_call(i)
    start = time.perf_counter()
    with ThreadPoolExecutor(callers) as pool:
        times = list(pool.map(one_call, range(calls)))
    total = time.perf_counter() - start
    return {"giao dịch / lần gọi": size, "người gọi cùng lúc": callers,
            "p50 (ms)": f"{np.percentile(times, 50):.0f}", "p95 (ms)": f"{np.percentile(times, 95):.0f}",
            "giao dịch / giây": f"{size * calls / total:,.0f}"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    with httpx.Client(base_url=args.url, timeout=30) as client:
        health = client.get("/health").json()
        table = pd.DataFrame([measure(client, *scenario) for scenario in SCENARIOS])
    lines = ["# Độ trễ của API", "",
             "File này do `python -m src.benchmark_api` tự sinh ra. Đừng sửa tay.", "",
             f"Model: {health['model']} (`{health['model_version']}`). Một tiến trình uvicorn trong Docker, "
             "gọi từ cùng máy (laptop).", "",
             table.to_markdown(index=False, disable_numparse=True), ""]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
