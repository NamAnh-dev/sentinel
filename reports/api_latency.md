# Độ trễ của API

File này do `python -m src.benchmark_api` tự sinh ra. Đừng sửa tay.

Model: lightgbm (`model-421b798438c0`). Một tiến trình uvicorn trong Docker, gọi từ cùng máy (laptop).

| giao dịch / lần gọi   | người gọi cùng lúc   | p50 (ms)   | p95 (ms)   | giao dịch / giây   |
|:----------------------|:---------------------|:-----------|:-----------|:-------------------|
| 1                     | 1                    | 29         | 44         | 32                 |
| 1                     | 8                    | 238        | 409        | 32                 |
| 100                   | 1                    | 31         | 37         | 3,003              |
| 1000                  | 1                    | 116        | 189        | 7,805              |
