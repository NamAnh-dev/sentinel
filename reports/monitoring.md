# Theo dõi drift trên 4 tuần test

File này do `python -m src.monitor` tự sinh ra. Đừng sửa tay.

So 32 đặc trưng số với lúc train. Báo động khi PSI > 0.25 hoặc tỉ lệ thiếu tăng từ 20% trở lên.

|                                                   | giao dịch   | báo động   | để ý   | đặc trưng báo động                       |
|:--------------------------------------------------|:------------|:-----------|:-------|:-----------------------------------------|
| Tuần 1 của test                                   | 19,811      | 0          | 0      | –                                        |
| Tuần 2 của test                                   | 21,038      | 0          | 0      | –                                        |
| Tuần 3 của test                                   | 19,941      | 0          | 0      | –                                        |
| Tuần 4 của test                                   | 17,752      | 0          | 1      | –                                        |
| Sự cố giả lập: số tiền gửi lên bằng xu thay vì đô | 17,752      | 3          | 1      | TransactionAmt, amount_log, amount_cents |
| Sự cố giả lập: cột C13 bị trống                   | 17,752      | 1          | 1      | C13                                      |

## Tuần cuối: 8 đặc trưng lệch nhiều nhất

| feature   |   psi |   missing_train |   missing_now | level   |
|:----------|------:|----------------:|--------------:|:--------|
| C9        | 0.101 |           0     |         0     | để ý    |
| D15       | 0.066 |           0.16  |         0.077 | ổn      |
| D4        | 0.047 |           0.291 |         0.218 | ổn      |
| C12       | 0.04  |           0     |         0     | ổn      |
| D10       | 0.036 |           0.144 |         0.078 | ổn      |
| C8        | 0.034 |           0     |         0     | ổn      |
| C10       | 0.034 |           0     |         0     | ổn      |
| D1        | 0.034 |           0.001 |         0.002 | ổn      |
