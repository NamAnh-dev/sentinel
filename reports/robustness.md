# Kiểm tra độ vững của kết quả (sinh tự động bởi `python -m src.robustness`)

Dữ liệu: 28 ngày test, mỗi ngày kiểm tra 100 giao dịch.

## 1. % tiền gian lận chặn được theo từng tuần

|   week |   amount |   expected_loss |   probability |
|-------:|---------:|----------------:|--------------:|
|      1 |     31.1 |            64   |          48.2 |
|      2 |     35.3 |            63.6 |          40.6 |
|      3 |     32.4 |            59.4 |          47.6 |
|      4 |     50.4 |            66.2 |          43.9 |

## 2. Bootstrap theo ngày (2.000 lần): xác suất × tiền tốt hơn bao nhiêu?

| So với | Chênh lệch | Khoảng 95% | Tỉ lệ lần bootstrap thua |
| --- | ---: | ---: | ---: |
| xếp theo xác suất | +18.4 điểm % | [+14.1; +23.4] | 0.0% |
| xếp theo số tiền | +25.1 điểm % | [+18.8; +31.4] | 0.0% |
