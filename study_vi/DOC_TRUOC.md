# Hướng dẫn học Sentinel (đọc trước khi mở code)

Thời lượng gợi ý: **2 tuần** (tuần 1–2 của `LO_TRINH_HOC.md`), mỗi buổi 60–90 phút.
Mở kèm hai file số liệu thật: [`reports/results.md`](../reports/results.md) và
[`reports/robustness.md`](../reports/robustness.md). Mọi con số trong file này lấy từ hai file đó.

Mục tiêu khi học xong: **không nhìn code**, bạn giải thích được (1) vì sao chia dữ liệu theo thời gian,
(2) PR-AUC 0,53 nghĩa là gì, (3) vì sao "xác suất × tiền" chặn được nhiều tiền hơn dù bắt ít vụ hơn,
(4) vì sao kết quả đó không phải do may mắn.

---

## 1. Project này trả lời câu hỏi gì?

Không phải "model đúng bao nhiêu %", mà là: **mỗi ngày đội chống gian lận chỉ kiểm tra được 100 giao dịch
(trong khoảng 2.800 giao dịch / ngày), nên chọn 100 cái nào để giảm thiệt hại tiền nhiều nhất?**

Model chỉ là công cụ. Thứ được đo cuối cùng là **% số tiền gian lận chặn được**.

| Cách chọn 100 giao dịch / ngày | Vụ bắt được / ngày | % tiền gian lận chặn được |
| --- | ---: | ---: |
| Ngẫu nhiên | 4,0 | 3,7% |
| Tiền lớn nhất (luật, không cần model) | 6,4 | 38,3% |
| Xác suất gian lận cao nhất | **51,1** | 45,0% |
| **Xác suất × tiền** (thiệt hại kỳ vọng) | 34,1 | **63,4%** |
| Biết trước đáp án (trần lý thuyết) | 88,5 | 98,9% |

Điểm "lạ" phải hiểu được: cách thắng **bắt ít vụ hơn** (34 so với 51) nhưng **chặn nhiều tiền hơn** (63% so với 45%).

## 2. Role hướng tới và kỹ năng project chứng minh

| Role | Kỹ năng | Ở đâu trong code |
| --- | --- | --- |
| **Data Scientist** (chính) | Biến dự đoán thành quyết định có ràng buộc năng lực; chọn metric theo mục tiêu kinh doanh | `src/decision.py` |
| Data Scientist | Đánh giá trung thực: chia theo thời gian, val để chọn, test để báo cáo; bootstrap | `src/data.py`, `src/robustness.py` |
| ML Engineer | Chống rò rỉ dữ liệu bằng fit / transform; test cho logic | `src/features.py`, `tests/` |
| ML Engineer | Hiệu chỉnh xác suất, SHAP, theo dõi drift (PSI) | `src/model.py` |

Dòng CV (tiếng Anh): xem mục 11.

## 3. Kiến thức nền cần học (theo thứ tự)

Học đến đâu, mở code phần đó đến đấy. Nguồn miễn phí ghi trong ngoặc.

1. **Bảng nhầm lẫn 2×2, precision, recall** — tự tính tay từ 4 ô TP, FP, FN, TN. (StatQuest: "ROC and AUC";
   Google ML Crash Course: Classification)
2. **Vì sao accuracy vô nghĩa khi gian lận chỉ 3,5%:** đoán "không gian lận" cho mọi giao dịch đã đúng 96,5%.
3. **ROC-AUC và PR-AUC:** ROC-AUC = xác suất một vụ gian lận được xếp cao hơn một giao dịch thường.
   PR-AUC tập trung vào lớp hiếm; mức "đoán bừa" của PR-AUC bằng đúng tỉ lệ gian lận (≈ 0,035 ở đây).
4. **Chia train / validation / test theo thời gian** và khái niệm **rò rỉ dữ liệu (data leakage)**.
5. **Cây quyết định → gradient boosting → LightGBM** (StatQuest: "Gradient Boost Part 1–4"), early stopping.
6. **Logistic regression** như một mốc so sánh; one-hot encoding; chuẩn hoá.
7. **Calibration** (xác suất có "đúng" không) và **Platt scaling**; Brier score.
8. **Giá trị kỳ vọng:** thiệt hại kỳ vọng = p × số tiền.
9. **Bootstrap** và khoảng tin cậy 95% (StatQuest: "Bootstrapping Main Ideas").
10. **SHAP** (đóng góp của từng đặc trưng) và **PSI** (đo dữ liệu thay đổi theo thời gian).

## 4. Đọc code theo thứ tự

Với mỗi file, tự trả lời 4 câu: *nhận gì? trả gì? vì sao cần? test nào bảo vệ nó?*

| # | File | Nhận → trả | Điều cần hiểu | Test bảo vệ |
| --- | --- | --- | --- | --- |
| 1 | `src/data.py` | CSV Kaggle → bảng có cột `day`, `hour`, `split` | Chỉ lấy ~40 cột dễ giải thích (bỏ 339 cột V ẩn nghĩa). `TransactionDT` là số giây → ngày thứ mấy. Train ngày 1–126, val 127–154, test 155–182 | `test_time_split_boundaries`, `test_split_never_mixes_days` |
| 2 | `src/features.py` | bảng → ma trận đặc trưng | Lớp `FeatureBuilder` kiểu scikit-learn: `fit` **chỉ trên train** (đếm số lần thẻ xuất hiện, danh sách giá trị chữ), `transform` cho mọi phần. Thẻ lạ ở test → đếm 0. Giá trị chữ lạ → thiếu (NaN). 6 đặc trưng tự tạo: `amount_log`, `amount_cents`, `hour`, `email_match`, `has_device_info`, `card1_count` | `test_card_count_is_learned_from_train_only`, `test_unseen_category_becomes_missing` |
| 3 | `src/model.py` | đặc trưng → xác suất | Hai model: Logistic Regression (mốc) và LightGBM (dừng sớm theo PR-AUC trên val). **Không** dùng `class_weight="balanced"`. `PlattCalibrator` học trên val. Các hàm `evaluate`, `calibration_table`, `top_feature_contributions` (SHAP), `population_stability_index` | `test_models_train_and_learn_the_fake_signal`, `test_platt_calibration_keeps_the_ranking`, `test_psi_*` |
| 4 | `src/decision.py` | xác suất + tiền → số tiền chặn được mỗi ngày | **File quan trọng nhất.** Mỗi chiến lược chỉ là một cách *chấm điểm*; mỗi ngày lấy K điểm cao nhất. `simulate` chạy từng ngày, `summarize` cộng lại | `test_review_one_day_picks_the_right_transaction` (4 giao dịch, tính tay được), `test_never_checks_more_than_k`, `test_no_strategy_beats_oracle_on_any_day` |
| 5 | `src/train.py` | chạy toàn bộ quy trình → `reports/results.md`, biểu đồ, model | Đọc hàm `main()` từ trên xuống: chia → đặc trưng → 2 model → chọn theo **val** → Platt → mô phỏng trên **test** → SHAP, PSI → ghi báo cáo | (chạy thật, không có test riêng) |
| 6 | `src/robustness.py` | file test đã chấm điểm → `reports/robustness.md` | Hai kiểm tra "có phải may mắn không": bảng theo từng tuần, và **bootstrap theo ngày** (không theo giao dịch, vì giao dịch cùng ngày dùng chung 100 lượt) | `test_share_saved_matches_hand_calculation`, `test_bootstrap_detects_no_difference_for_same_strategy` |
| 7 | `app/streamlit_app.py` | file test đã chấm điểm → giao diện | Tab "Kết quả" (kéo thanh K) và tab "Làm trưởng phòng" (bạn tự chọn giao dịch, so với model) | `tests/test_streamlit_app.py` |

| 8 | `src/scoring.py` + `app/api.py` | JSON giao dịch → điểm | Model, đặc trưng, hiệu chỉnh lưu **chung một file**. Gõ sai tên trường thì báo lỗi, không âm thầm coi là thiếu | `test_api_gives_the_same_scores_as_the_offline_pipeline` |
| 9 | `src/monitor.py` | đặc trưng lúc train / bây giờ → mức báo động | Nhãn về trễ nên phải theo dõi **đầu vào**. PSI không thấy cột bị trống | `test_drift_catches_wrong_unit_and_empty_column` |
| 10 | `src/ab_test.py` | kết quả từng ngày → số ngày cần chạy | Đơn vị bốc thăm, interference, A/A test | `test_a_a_test_exposes_a_fixed_card_split` |

Mẹo đọc: mở `src/synthetic.py` trước — nó tạo **dữ liệu giả nhỏ** để test chạy trong vài giây mà không cần
file Kaggle 600 MB. Hiểu dữ liệu giả là hiểu code mong đợi gì.

## 5. Đọc số liệu: từng bảng trong `reports/` nói gì?

**Bảng dữ liệu:** train 434.176 giao dịch (3,51% gian lận), val 77.822 (3,39%), test 78.542 (3,53%).
Tỉ lệ gần nhau → không có thay đổi lớn về tỉ lệ gian lận giữa các giai đoạn.

**Bảng 1 – So sánh model:**

| Model | PR-AUC val | PR-AUC test | ROC-AUC test | Brier test |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0,290 | 0,231 | 0,811 | 0,0305 |
| LightGBM | 0,580 | **0,532** | 0,914 | 0,0228 |

- PR-AUC 0,53 so với mức đoán bừa 0,035 là **gấp ~15 lần**.
- Val (0,58) cao hơn test (0,53) là bình thường: val đã được dùng để dừng sớm và chọn model nên hơi "lạc quan".
  Đó chính là lý do **chỉ báo cáo số trên test**.

**Bảng 2 – Chọn 100 giao dịch / ngày:** đã tóm tắt ở mục 1. Thêm hai cột cần hiểu:
`precision_at_k` (trong 100 lượt, bao nhiêu % trúng gian lận) và `recall_at_k` (bắt được bao nhiêu % số vụ).

**Bảng 3 – Theo K:** "xác suất × tiền" thắng ở **mọi** K (25 → 400). Với K = 25 nó chặn 34% tiền, gấp hơn
2 lần "xác suất" (14,5%). K càng nhỏ, chọn khôn càng quan trọng.

**Bảng 4 – Calibration:** trong hầu hết 10 nhóm, xác suất model đưa ra *thấp hơn* tỉ lệ thật một chút
(ví dụ nhóm cao nhất: dự đoán 0,233, thật 0,255). Platt sửa được phần nào. PR-AUC và ROC-AUC **không đổi**
sau Platt vì Platt giữ nguyên thứ tự; chỉ Brier đổi (0,0228 → 0,0227). Nếu dùng xác suất chưa hiệu chỉnh,
"xác suất × tiền" chặn 62,9% thay vì 63,4%.

**Bảng 5 – SHAP:** `C13`, `C5`, số tiền, tên miền email người mua, `card1_count` ảnh hưởng nhiều nhất.
Lưu ý: SHAP nói model *dựa vào* gì, **không** nói đặc trưng đó *gây ra* gian lận.

**Bảng 6 – PSI:** mọi đặc trưng được kiểm tra đều < 0,1 (cao nhất `D15` = 0,051) → dữ liệu test không lệch
nhiều so với train.

**`robustness.md`:**
- Theo tuần: "xác suất × tiền" thắng **cả 4 tuần** (59,4–66,2%), "xác suất" chỉ 40,6–48,2%.
- Bootstrap theo ngày (2.000 lần): chênh lệch **+18,4 điểm %**, khoảng 95% **[+14,1; +23,4]**, không lần nào thua.
  So với "tiền lớn nhất": +25,1 điểm %, khoảng [+18,8; +31,4].

## 6. Logic quan trọng nhất (phải nói được không cần nhìn)

1. **Ba quy tắc chống kết quả đẹp giả tạo:** chia theo thời gian; thống kê đặc trưng chỉ học trên train;
   val để chọn, test chỉ để báo cáo.
2. **Vì sao "xác suất × tiền" thắng:** mục tiêu là *tiền*, không phải *số vụ*. Một vụ 2.000 $ với p = 0,3 có
   thiệt hại kỳ vọng 600 $, đáng kiểm tra hơn một vụ 20 $ với p = 0,9 (18 $).
3. **Vì sao không cân bằng lớp:** cân bằng lớp thổi phồng xác suất. Xếp theo p thì gần như không sao,
   nhưng p × tiền cần p *đúng giá trị*.
4. **Vì sao bootstrap theo ngày:** đơn vị quyết định là ngày (100 lượt / ngày). Lấy mẫu từng giao dịch sẽ
   phá ràng buộc đó và cho khoảng tin cậy hẹp giả tạo.
5. **Đổi mục tiêu thì đổi chiến lược:** nếu ngân hàng muốn *bảo vệ nhiều khách nhất* (không phải nhiều tiền
   nhất) thì "xác suất" lại là lựa chọn đúng. Câu trả lời tốt là hỏi lại mục tiêu kinh doanh.

## 7. Chạy lại từ đầu

```powershell
cd D:\Kaggle\Project\sentinel
python -m venv venv; .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q                      # 52 test, không cần dữ liệu thật, vài giây
python -m src.train                      # cần data/raw (xem README), khoảng 2–3 phút
python -m src.robustness                 # vài giây
python -m streamlit run app/streamlit_app.py
```

Dữ liệu IEEE-CIS đã có sẵn trong `data/raw/` trên máy bạn (không đưa lên GitHub vì luật cuộc thi).
Chạy lại `src.train` mà số trong `reports/results.md` khác file này → tin file `reports/`, sửa file này.

## 8. Bài tập (dễ → khó)

**Tuần 1 (hiểu dữ liệu và đánh giá):**
1. Tính tay precision và recall của "xác suất" ở K = 100 từ bảng 2 (34 / 51 / 88 vụ…) rồi so với cột trong report.
2. Tự viết `time_split(df, cutoff_day)` trả về hai bảng train / test, **không nhìn** `src/data.py`. Viết 1 test:
   không ngày nào nằm ở cả hai phần.
3. Mở `src/synthetic.py`, giải thích dữ liệu giả được tạo thế nào và vì sao model "học được tín hiệu giả".
4. **Phá có chủ đích:** trong `src/train.py`, đổi `FeatureBuilder().fit(parts["train"])` thành
   `FeatureBuilder().fit(df)` (học đặc trưng trên **toàn bộ** dữ liệu, kể cả test). Chạy lại `python -m src.train`
   và so PR-AUC test, % tiền chặn được với bản gốc. Rồi chạy `pytest`: vì sao **không** test nào đỏ?
   (Gợi ý: `test_card_count_is_learned_from_train_only` kiểm tra lớp `FeatureBuilder`, không kiểm tra
   `train.py` gọi nó với dữ liệu nào → test tốt cũng có điểm mù.) Nhớ hoàn tác bằng `git checkout src/train.py`.

**Tuần 2 (từ xác suất tới quyết định):**
5. Thêm chiến lược `"probability_then_amount"`: lọc giao dịch có p > 0,3, rồi xếp theo tiền. Viết test với
   4 giao dịch tính tay **trước**, rồi mới viết code.
6. Đổi `DAILY_CAPACITY` thành 50, chạy lại `python -m src.train`. Khoảng cách giữa hai chiến lược thay đổi thế nào? Vì sao?
7. Thử `class_weight="balanced"` trong `build_lightgbm`, chạy lại. Bảng calibration và % tiền chặn được đổi ra sao?
   Kết quả có khớp lý thuyết ở mục 6.3 không?
8. Chơi 5 ván "Làm trưởng phòng" trong app. Bạn thắng model mấy ván, dựa vào dấu hiệu gì?
9. (Khó) Thêm chi phí mỗi lượt kiểm tra (ví dụ 5 $ / lượt) và chỉ kiểm tra khi thiệt hại kỳ vọng > chi phí.
   Có ngày nào nên kiểm tra **ít hơn** 100 không?

## 9. Câu hỏi phỏng vấn có thể gặp (kèm ý trả lời)

- **PR-AUC 0,53 có thấp không?** Mức đoán bừa là 0,035, nên gấp ~15 lần. Quan trọng hơn: với 100 lượt / ngày,
  cách chọn của em chặn 63% tiền gian lận so với 38% nếu chỉ chọn giao dịch tiền lớn.
- **Vì sao không dùng accuracy?** Gian lận chỉ 3,5%; đoán "không gian lận" hết đã đúng 96,5%.
- **Vì sao bắt ít vụ hơn mà em vẫn chọn cách đó?** Vì mục tiêu là tiền. Nếu mục tiêu là số khách được bảo vệ,
  em sẽ xếp theo xác suất. Em sẽ hỏi lại bên kinh doanh mục tiêu nào quan trọng hơn.
- **Sao em biết không phải may mắn?** Thắng cả 4 tuần; bootstrap theo ngày cho khoảng 95% [+14,1; +23,4] điểm %.
- **Vì sao bootstrap theo ngày, không theo giao dịch?** Vì 100 lượt kiểm tra là ràng buộc theo ngày.
- **Vì sao chia theo thời gian?** Ngoài đời model học quá khứ, đoán tương lai; chia ngẫu nhiên là nhìn trộm tương lai.
- **Rò rỉ dữ liệu là gì, em chặn nó thế nào?** Thống kê học từ tương lai lọt vào train. Em dùng fit / transform
  và có test `test_card_count_is_learned_from_train_only`.
- **Platt scaling để làm gì? Sao PR-AUC không đổi?** Sửa giá trị xác suất cho đúng hơn; nó là hàm đồng biến
  nên không đổi thứ tự, mà PR-AUC chỉ phụ thuộc thứ tự.
- **Vì sao bỏ 339 cột V?** Ý nghĩa bị ẩn, không giải thích được; bỏ đi cũng nhẹ máy hơn. Đó là đánh đổi: có thể
  mất một ít độ chính xác.
- **Đưa lên production em sẽ theo dõi gì?** PSI của đặc trưng chính, calibration theo tuần, % tiền chặn được
  thực tế, và tỉ lệ gian lận để biết khi nào train lại.
- **Vì sao không chia A/B theo từng giao dịch?** Hai nhóm dùng chung 100 lượt kiểm tra, nhóm này lấy nhiều thì nhóm kia
  còn ít. Em chia theo thẻ và bốc thăm lại mỗi ngày, cần khoảng 32 ngày.
- **A/A test là gì, em dùng làm gì?** Cho hai nhóm dùng y hệt cách chọn; phải báo "khác biệt" khoảng 5% số lần. Cách chia thẻ
  cố định báo tới 34%, nên em loại nó dù nghe hợp lý.
- **API chậm thì em làm gì?** Đo từng bước trước khi sửa. Em từng đoán sai là do LightGBM; đo ra là do bước tạo đặc trưng.
- **Model dùng được cho ngân hàng Việt Nam không?** Chưa: dữ liệu là thương mại điện tử Mỹ. Cách làm thì dùng lại được.

## 10. Giới hạn (nói thẳng trong phỏng vấn sẽ được đánh giá cao)

- Dữ liệu thương mại điện tử Mỹ (IEEE-CIS), **không** phải ngân hàng Việt Nam.
- Chưa dùng 339 cột V; điểm số có thể thấp hơn các lời giải Kaggle dùng hết cột.
- Giả định đơn giản: kiểm tra trúng thì chặn **toàn bộ** tiền, mọi lượt kiểm tra tốn công như nhau,
  nhãn gian lận đúng 100%.
- Thời gian test chỉ 28 ngày; mốc thời gian gốc bị ẩn nên cột "giờ" chỉ đúng tương đối.
- Mô phỏng trên dữ liệu quá khứ, chưa có phản hồi thật từ người kiểm tra.

## 11. Dòng CV mẫu (tiếng Anh)

> **Sentinel – cost-aware fraud review prioritisation** (LightGBM, IEEE-CIS, Streamlit)
> - Trained LightGBM with a time-based split (PR-AUC 0.53 vs 0.23 logistic regression) and simulated a
>   100-reviews-per-day queue over 28 unseen days.
> - Ranking by expected loss (probability × amount) saved 63% of fraud dollars vs 45% by probability and 38% by
>   amount alone; the gap held in all 4 test weeks and under a day-level bootstrap (95% CI +14 to +23 points).
> - Added Platt calibration (fit on validation), SHAP and PSI drift checks; 52 tests incl. capacity and leakage guards.

## 12. Tự kiểm tra trước khi sang EV Charge

- ☐ Vẽ được sơ đồ quy trình (chia → đặc trưng → model → chọn bằng val → Platt → mô phỏng trên test) không nhìn code.
- ☐ Giải thích được cả 6 bảng trong `results.md` và 2 bảng trong `robustness.md`.
- ☐ Làm xong bài tập 2, 4, 5 (có test xanh).
- ☐ Trả lời trôi 8/11 câu ở mục 9, nói thành tiếng.
- ☐ Nói pitch 30 giây bằng tiếng Anh (dựa trên dòng CV mục 11).
