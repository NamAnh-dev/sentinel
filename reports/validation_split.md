# Tách validation có làm đổi kết luận không?

File này do `python -m src.check_validation` tự sinh ra. Đừng sửa tay.

Cùng 28 ngày test, mỗi ngày kiểm tra 100 giao dịch.

|                                            | PR-AUC   | Brier   | Tiền chặn được: xác suất × tiền   | Tiền chặn được: xác suất   |
|:-------------------------------------------|:---------|:--------|:----------------------------------|:---------------------------|
| Dùng chung 28 ngày (src/train.py)          | 0.532    | 0.0227  | 63.4%                             | 45.0%                      |
| Tách: 14 ngày dừng sớm, 14 ngày hiệu chỉnh | 0.531    | 0.0226  | 62.9%                             | 43.5%                      |
