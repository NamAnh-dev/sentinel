# Thiết kế A/B test cho hàng đợi kiểm tra

File này do `python -m src.ab_test` tự sinh ra. Đừng sửa tay.

- Cách cũ (nhóm A): xếp theo xác suất, chặn 6,880 đô / ngày.
- Cách mới (nhóm B): xác suất × tiền, chặn 9,700 đô / ngày (+2,819, tức +41%).
- Dao động tiền chặn được giữa các ngày (độ lệch chuẩn, cách cũ): 2,493 đô.
- Chênh lệch hai nhóm thẻ trong cùng ngày: trung bình 1,355 đô, độ lệch chuẩn 2,743 đô.

## Công suất: xác suất phát hiện ra khác biệt (p < 0.05)

| Số ngày chạy   | Theo ngày   | Theo thẻ, bốc lại   | Theo thẻ, cố định   | A/A theo ngày   | A/A thẻ, bốc lại   | A/A thẻ, cố định   |
|:---------------|:------------|:--------------------|:--------------------|:----------------|:-------------------|:-------------------|
| 6              | 7%          | 14%                 | 23%                 | 3%              | 3%                 | 9%                 |
| 14             | 28%         | 42%                 | 49%                 | 5%              | 4%                 | 21%                |
| 20             | 41%         | 61%                 | 61%                 | 5%              | 5%                 | 28%                |
| 28             | 61%         | 76%                 | 67%                 | 4%              | 5%                 | 34%                |
| 32             | 67%         | 84%                 | 69%                 | 5%              | 5%                 | 38%                |
| 36             | 72%         | 87%                 | 71%                 | 4%              | 5%                 | 38%                |
| 42             | 81%         | 93%                 | 73%                 | 5%              | 5%                 | 44%                |
| 56             | 91%         | 97%                 | 78%                 | 5%              | 5%                 | 50%                |
| 84             | 98%         | 100%                | 82%                 | 5%              | 5%                 | 57%                |

Cần để đạt 80%: chia theo ngày **42 ngày**, chia theo thẻ bốc lại mỗi ngày **32 ngày**.

Ba cột A/A (hai nhóm dùng cùng một cách chọn) phải quanh 5%. Cột nào cao hơn hẳn thì cách chia đó **báo khác biệt giả**, và công suất của nó không dùng được.
