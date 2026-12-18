# Kết quả – Sentinel (IEEE-CIS)

File này do `python -m src.train` tự sinh ra. Đừng sửa tay.

## Dữ liệu (chia theo thời gian)

| Phần | Ngày | Giao dịch | Tỉ lệ gian lận |
| --- | --- | ---: | ---: |
| train | 1–126 | 434,176 | 3.51% |
| val | 127–154 | 77,822 | 3.39% |
| test | 155–182 | 78,542 | 3.53% |

## 1. So sánh model

| model               |   val_pr_auc |   test_pr_auc |   test_roc_auc |   test_brier |
|:--------------------|-------------:|--------------:|---------------:|-------------:|
| logistic_regression |       0.2896 |        0.2306 |         0.8113 |       0.0305 |
| lightgbm            |       0.5796 |        0.5316 |         0.9144 |       0.0228 |

Model được chọn (theo PR-AUC trên validation): **lightgbm**

## 2. Mỗi ngày kiểm tra 100 giao dịch: chọn cái nào? (28 ngày test)

Dùng xác suất đã hiệu chỉnh (Platt, học trên validation).

| strategy      |   frauds_caught_per_day |   precision_at_k |   recall_at_k |   amount_saved_per_day |   share_of_fraud_amount_saved |
|:--------------|------------------------:|-----------------:|--------------:|-----------------------:|------------------------------:|
| random        |                  3.9643 |           0.0396 |        0.04   |                565.527 |                        0.037  |
| amount        |                  6.4286 |           0.0643 |        0.0649 |               5857.46  |                        0.3828 |
| probability   |                 51.1429 |           0.5114 |        0.5162 |               6880.34  |                        0.4496 |
| expected_loss |                 34.0714 |           0.3407 |        0.3439 |               9699.54  |                        0.6339 |
| oracle        |                 88.5    |           0.885  |        0.8933 |              15139     |                        0.9893 |

So sánh: nếu dùng xác suất CHƯA hiệu chỉnh, `expected_loss` chặn được 62.9% số tiền gian lận.

## 3. % số tiền gian lận chặn được theo K (số lượt kiểm tra mỗi ngày)

|   k |   amount |   expected_loss |   oracle |   probability |   random |
|----:|---------:|----------------:|---------:|--------------:|---------:|
|  25 |    0.102 |           0.34  |    0.713 |         0.145 |    0.009 |
|  50 |    0.205 |           0.484 |    0.88  |         0.273 |    0.02  |
| 100 |    0.383 |           0.634 |    0.989 |         0.45  |    0.037 |
| 200 |    0.525 |           0.773 |    1     |         0.643 |    0.08  |
| 400 |    0.652 |           0.881 |    1     |         0.779 |    0.144 |

![Biểu đồ](strategies_by_k.png)

## 4. Xác suất có đúng không? (calibration, test, 10 nhóm bằng nhau)

`predicted` = xác suất gốc của model, `actual` = tỉ lệ gian lận thật, `predicted_after_platt` = sau khi hiệu chỉnh.

|    n |   predicted |   actual |   predicted_after_platt |
|-----:|------------:|---------:|------------------------:|
| 7855 |      0.0005 |   0.0013 |                  0.0007 |
| 7854 |      0.0012 |   0.0028 |                  0.0017 |
| 7854 |      0.0019 |   0.0028 |                  0.0028 |
| 7854 |      0.0029 |   0.0041 |                  0.0041 |
| 7854 |      0.0041 |   0.0057 |                  0.006  |
| 7854 |      0.0058 |   0.0061 |                  0.0084 |
| 7854 |      0.0085 |   0.0087 |                  0.0123 |
| 7854 |      0.0136 |   0.0204 |                  0.0197 |
| 7854 |      0.0276 |   0.0462 |                  0.04   |
| 7855 |      0.233  |   0.2551 |                  0.2788 |

| probabilities         |   pr_auc |   roc_auc |   brier |
|:----------------------|---------:|----------:|--------:|
| gốc (chưa hiệu chỉnh) |   0.5316 |    0.9144 |  0.0228 |
| đã hiệu chỉnh (Platt) |   0.5316 |    0.9144 |  0.0227 |

## 5. Đặc trưng ảnh hưởng nhiều nhất (trung bình |SHAP|, 20.000 giao dịch test)

|                |   mean_abs_shap |
|:---------------|----------------:|
| C13            |          0.276  |
| C5             |          0.2607 |
| TransactionAmt |          0.2072 |
| P_emaildomain  |          0.1958 |
| card1_count    |          0.1846 |
| C14            |          0.1799 |
| C1             |          0.1742 |
| amount_cents   |          0.149  |
| card6          |          0.1477 |
| D4             |          0.1444 |

## 6. Dữ liệu có thay đổi theo thời gian không? (PSI giữa train và test)

|             |   psi |
|:------------|------:|
| D15         | 0.051 |
| D1          | 0.026 |
| C13         | 0.02  |
| hour        | 0.016 |
| C1          | 0.011 |
| card1_count | 0.005 |
| amount_log  | 0.004 |
| dist1       | 0.004 |
