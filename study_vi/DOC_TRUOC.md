# Đọc trước – Sentinel

Đọc theo thứ tự: `data.py` → `features.py` → `decision.py` → `model.py` → `train.py`. Khoảng 45 phút.
Mở kèm `reports/results.md` để đối chiếu với số liệu thật.

---

## 1. Câu hỏi của project

Không phải "model đúng bao nhiêu %", mà là: **mỗi ngày chỉ kiểm tra được 100 giao dịch, chọn cái nào để
giảm thiệt hại nhiều nhất?** Model chỉ là công cụ; thứ được đo là **số tiền chặn được**.

## 2. Ba quy tắc chống "kết quả đẹp giả tạo"

1. **Chia theo thời gian** (`time_split`): train là quá khứ, test là tương lai. Chia ngẫu nhiên thì model
   được "nhìn trộm" tương lai.
2. **Học thống kê chỉ trên train** (`FeatureBuilder.fit`): ví dụ "thẻ này xuất hiện bao nhiêu lần" chỉ đếm trong train.
   Test có thẻ lạ thì ghi 0. Có test kiểm tra: `test_card_count_is_learned_from_train_only`.
3. **Chọn model bằng validation, báo cáo bằng test.** Test chỉ dùng để báo cáo.

## 3. `decision.py`: phần quan trọng nhất

Mỗi cách chọn chỉ là một cách **chấm điểm** giao dịch, rồi lấy K điểm cao nhất mỗi ngày:

| Cách chọn | Điểm |
| --- | --- |
| `probability` | xác suất gian lận p |
| `expected_loss` | p × số tiền (thiệt hại kỳ vọng nếu bỏ qua) |
| `amount` | số tiền |
| `oracle` | biết trước: tiền của vụ gian lận, 0 nếu không gian lận |

Đọc `test_review_one_day_picks_the_right_transaction`: 4 giao dịch tự đặt, tính tay được
cách nào chọn giao dịch nào. Đây là cách viết test cho logic kinh doanh: **ví dụ nhỏ, tính tay được**.

## 4. Vì sao không dùng `class_weight="balanced"`?

Cân bằng lớp làm model "nghĩ" gian lận phổ biến hơn thực tế, nên xác suất bị thổi phồng. Xếp theo p thì
không sao (thứ tự gần như giữ nguyên), nhưng **p × tiền** cần p đúng. Bảng calibration trong report cho thấy
model gốc lại đánh giá **thấp** một chút; hiệu chỉnh Platt sửa được phần nào nhưng chỉ cải thiện rất ít.

## 5. SHAP và PSI trong một câu

- **SHAP:** mỗi đặc trưng đẩy dự đoán lên hay xuống bao nhiêu. LightGBM tự tính được (`pred_contrib=True`).
- **PSI:** phân phối của một đặc trưng đã thay đổi bao nhiêu giữa train và test. Trên 0,25 là đáng lo.

## 6. Bài tập nhỏ

1. Thêm chiến lược `"probability_then_amount"`: lọc các giao dịch có p > 0,3, rồi xếp theo số tiền.
   Viết test với 4 giao dịch tính tay trước.
2. Đổi `DAILY_CAPACITY` thành 50 rồi chạy lại `python -m src.train`. Khoảng cách giữa `probability`
   và `expected_loss` thay đổi thế nào? Vì sao?
3. Chơi 5 ván "Làm trưởng phòng". Bạn thắng model mấy ván? Bạn dựa vào dấu hiệu gì?

## 7. Câu hỏi phỏng vấn có thể gặp

- *PR-AUC 0,53 có thấp không?* So với mức đoán bừa 0,035 thì gấp 15 lần. Quan trọng hơn: với 100 lượt
  kiểm tra/ngày, cách chọn của em chặn được 63% tiền gian lận, so với 38% nếu chỉ chọn giao dịch tiền lớn.
- *Vì sao bắt ít vụ hơn mà em vẫn chọn cách đó?* Vì mục tiêu là giảm thiệt hại tiền. Nhưng em sẽ hỏi lại
  bên kinh doanh: nếu mục tiêu là bảo vệ nhiều khách hàng nhất thì nên xếp theo xác suất.
- *Model của em có dùng được cho ngân hàng Việt Nam không?* Chưa: dữ liệu là thương mại điện tử Mỹ.
  Cách làm (chia theo thời gian, đo bằng tiền, mô phỏng năng lực kiểm tra) thì dùng lại được.
