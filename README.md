# Sentinel – mỗi ngày chỉ kiểm tra được 100 giao dịch, chọn cái nào?

*[English version](README.en.md)*

> Model chống gian lận không chỉ để "đoán đúng", mà để giúp ra quyết định khi nguồn lực có hạn.
> Mỗi ngày có ~2.800 giao dịch và ~100 vụ gian lận, nhưng đội kiểm tra chỉ xem được 100 giao dịch.
> Project so sánh các cách chọn, và đo số tiền gian lận chặn được thay vì chỉ đo độ chính xác.

**In English:** A fraud team can only review 100 transactions per day: which ones? On IEEE-CIS data with a time-based split, LightGBM (test PR-AUC 0.53) ranks transactions. Ranking by probability x amount blocks 63.4% of fraud dollars on unseen days, versus 45.0% when ranking by probability alone and 3.7% at random. The gap holds in all 4 test weeks and under a day-level bootstrap (+18.4 points, 95% interval +14.1 to +23.4). Also: a scoring API in Docker (p50 29 ms per call), drift monitoring that catches two injected incidents, and an A/B test design whose A/A check rejects a naive card-level split. Includes a Streamlit dashboard and a game where you pick transactions against the model. Python, 52 tests.

**Trạng thái:** bản đầu tiên đã chạy xong. Đã đo trên dữ liệu thật (IEEE-CIS),
52 test, `ruff` không báo lỗi. Có giao diện Streamlit với dashboard và trò chơi "Làm trưởng phòng".

## Kết quả chính (28 ngày cuối, model chưa từng thấy)

Mỗi ngày kiểm tra 100 giao dịch:

| Cách chọn | Vụ bắt được / ngày | Kiểm tra trúng | Tiền chặn được / ngày | % tiền gian lận chặn được |
| --- | ---: | ---: | ---: | ---: |
| Ngẫu nhiên | 4,0 | 4,0% | $566 | 3,7% |
| Tiền lớn nhất (luật đơn giản, không cần model) | 6,4 | 6,4% | $5.857 | 38,3% |
| Xác suất gian lận cao nhất | **51,1** | **51,1%** | $6.880 | 45,0% |
| **Xác suất × tiền** (thiệt hại kỳ vọng) | 34,1 | 34,1% | **$9.700** | **63,4%** |
| Biết trước đáp án (trần lý thuyết) | 88,5 | 88,5% | $15.139 | 98,9% |

**Đọc bảng này thế nào:**
- Mọi cách chọn đều kiểm tra đúng **100 giao dịch mỗi ngày** (ngày nào ít hơn 100 thì kiểm tra hết), trên cùng 28 ngày test.
- **% tiền gian lận chặn được** = tổng tiền của các vụ gian lận bị kiểm tra trúng / tổng tiền của **mọi vụ gian lận**
  trong 28 ngày đó (không tính tiền của giao dịch thường).
- Giả định: kiểm tra trúng thì chặn được toàn bộ số tiền, bỏ sót thì mất toàn bộ, mọi lượt kiểm tra tốn công như nhau
  (chưa tính chi phí làm phiền khách bị kiểm tra nhầm, xem "Giới hạn").

**Có phải nhờ may mắn không?** ([`reports/robustness.md`](reports/robustness.md), `python -m src.robustness`)
*Xác suất × tiền* thắng *xác suất* ở **cả 4 tuần** test (59–66% so với 41–48%). Bootstrap theo ngày (lấy mẫu lại
28 ngày, 2.000 lần): chênh lệch +18,4 điểm %, khoảng 95% **[+14,1; +23,4]**, không lần nào thua.

Điều mình thấy thú vị nhất: xếp theo *xác suất × tiền* bắt được ít vụ hơn (34 so với 51 vụ mỗi ngày),
nhưng chặn được nhiều tiền hơn ($9.700 so với $6.880 mỗi ngày). Nó ưu tiên vụ "nghi ngờ vừa phải nhưng
tiền lớn" thay vì vụ "gần chắc chắn nhưng chỉ vài đô". Chọn cách nào là quyết định kinh doanh: muốn
bảo vệ nhiều khách hàng nhất, hay giảm thiệt hại tiền nhiều nhất?

![% tiền gian lận chặn được theo K](reports/strategies_by_k.png)

Chi tiết đầy đủ: [`reports/results.md`](reports/results.md).

## Cách hoạt động: model và cách chia dữ liệu

```
dữ liệu theo ngày → chia theo thời gian (train 126 / val 28 / test 28 ngày) → đặc trưng (học thống kê chỉ trên train)
  → LightGBM (dừng sớm theo val) → hiệu chỉnh Platt (học trên val) → mỗi ngày xếp hạng, kiểm tra 100 giao dịch
  → mô phỏng 28 ngày test → so 5 cách chọn
```
Ba bước có mục tiêu khác nhau: model **dự đoán xác suất**, hiệu chỉnh làm **xác suất đúng hơn** (không đổi thứ tự),
bước xếp hạng **chọn giao dịch cần kiểm tra** theo mục tiêu kinh doanh.

| Model | PR-AUC (val) | PR-AUC (test) | ROC-AUC (test) | Brier (test) |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0,290 | 0,231 | 0,811 | 0,0305 |
| **LightGBM** | **0,580** | **0,532** | **0,914** | **0,0228** |

Tỉ lệ gian lận khoảng 3,5%, nên một model đoán bừa có PR-AUC khoảng 0,035.

- **Chia theo thời gian:** 126 ngày đầu để train, 28 ngày tiếp theo để validation (dừng sớm, chọn model),
  28 ngày cuối để test.
- Không dùng `class_weight="balanced"`, vì bước ra quyết định cần xác suất đúng để nhân với số tiền.
- **Validation làm hai việc (dừng sớm và hiệu chỉnh), có làm đẹp kết quả không?** Đã thử tách theo thời gian, 14 ngày
  đầu để dừng sớm, 14 ngày sau để hiệu chỉnh ([`reports/validation_split.md`](reports/validation_split.md)): tiền chặn
  được 62,9% (dùng chung: 63,4%), xếp theo xác suất 43,5% (45,0%). Kết luận không đổi.
- **Hiệu chỉnh xác suất (Platt scaling, học trên validation):** model gốc đánh giá thấp xác suất ở các nhóm giữa
  (đoán 2,8% khi thực tế 4,6%). Hiệu chỉnh chỉ giúp rất ít: tiền chặn được tăng từ 62,9% lên 63,4%,
  Brier từ 0,0228 xuống 0,0227. Mình vẫn ghi lại vì không phải bước "chuẩn" nào cũng tạo khác biệt lớn.
- Đặc trưng quan trọng nhất (trung bình |SHAP|, LightGBM tự tính): C13, C5, số tiền, tên miền email,
  số lần thẻ xuất hiện, C14, C1, phần lẻ của số tiền.
- **Drift (PSI giữa train và test):** mọi đặc trưng được kiểm tra đều < 0,06, tức ổn định trong 6 tháng dữ liệu.

## Đưa vào chạy thật: API, theo dõi, A/B test

**Chạy API bằng một lệnh** (ảnh Docker có sẵn model demo train trên giao dịch giả; có model thật thì tự dùng):

```powershell
docker compose up --build        # rồi mở http://localhost:8000/docs
```

| Đường dẫn | Làm gì |
| --- | --- |
| `POST /score` | Xác suất gian lận và thiệt hại kỳ vọng cho tối đa 1.000 giao dịch |
| `POST /review` | Chọn k giao dịch nên kiểm tra |
| `GET /drift` | Các giao dịch gần đây có còn giống lúc train không |
| `GET /health` | Đang dùng model nào, phiên bản nào (mã băm của file model) |

**Tối ưu độ trễ** ([`reports/api_latency.md`](reports/api_latency.md)). Bản đầu mất 58 ms cho một giao dịch, 663 ms khi 8 người
gọi cùng lúc. Đoán đầu tiên (LightGBM giành nhau nhân CPU, ép về 1 luồng) **sai**: đo lại gần như không đổi. Đo từng
bước mới thấy model chỉ mất 8 ms, còn bước tạo đặc trưng mất 48 ms vì thêm từng cột vào DataFrame. Viết lại bước đó
(kết quả giống hệt trên 156.364 giao dịch thật): **29 ms và 238 ms**.

**Theo dõi drift** ([`reports/monitoring.md`](reports/monitoring.md)). 4 tuần test không có báo động nhầm; hai sự cố giả lập (gửi số
tiền bằng xu thay vì đô, cột C13 bị trống) đều bị bắt. PSI bỏ qua giá trị thiếu nên phải đo riêng tỉ lệ thiếu.

**Thiết kế A/B test** ([`reports/ab_test.md`](reports/ab_test.md)). Muốn chứng minh "xác suất × tiền" tốt hơn ngoài đời thì chạy bao lâu?

| Cách chia | Báo khác biệt giả (A/A test, 28 ngày; phải ~5%) | Số ngày cần (công suất 80%) |
| --- | ---: | ---: |
| Mỗi ngày một cách chọn cho cả đội | 4% | 42 |
| Chia thẻ một lần, giữ cố định | **34%** | không dùng được |
| Chia thẻ, bốc thăm lại mỗi ngày | 5% | **32** |

Chia thẻ cố định nghe hợp lý nhưng sai: nhóm lỡ nhận thẻ gian lận tiền lớn sẽ hơn ở mọi ngày, nên t-test tự tin quá mức.

## Chạy thử

```powershell
cd sentinel
pip install -r requirements.txt
python -m src.train                        # khoảng 2–3 phút
python -m src.robustness                   # kiểm tra độ vững (vài giây)
python -m src.monitor                      # theo dõi drift theo tuần
python -m src.ab_test                      # thiết kế A/B test (~20 giây)
python -m src.benchmark_api                # đo độ trễ (cần API đang chạy)
python -m streamlit run app/streamlit_app.py
```

Dữ liệu: tải IEEE-CIS Fraud Detection từ Kaggle (phải đăng nhập và chấp nhận luật cuộc thi), giải nén
`train_transaction.csv` và `train_identity.csv` vào `data/raw/`. Luật cuộc thi không cho chia sẻ lại dữ liệu,
nên thư mục `data/` không được đưa lên GitHub.

Giao diện có 2 tab:
- **Kết quả:** kéo thanh K (số lượt kiểm tra mỗi ngày), xem mỗi cách chọn chặn được bao nhiêu tiền.
- **Làm trưởng phòng:** 20 giao dịch, 4 vụ gian lận, bạn được kiểm tra 5. Chọn rồi so điểm với model.

## Cấu trúc

| File | Làm gì |
| --- | --- |
| `src/data.py` | Đọc ~40 cột dễ hiểu (bỏ V1–V339 đã bị ẩn ý nghĩa), nối loại thiết bị, chia theo thời gian, lưu parquet |
| `src/features.py` | `FeatureBuilder`: học thống kê trên train (fit), áp dụng cho mọi phần (transform), tránh rò rỉ dữ liệu |
| `src/model.py` | Logistic Regression, LightGBM, hiệu chỉnh Platt, bảng calibration, SHAP, PSI |
| `src/decision.py` | Mô phỏng "mỗi ngày kiểm tra K giao dịch" với 5 cách chọn |
| `src/train.py` | Chạy toàn bộ, ghi `reports/results.md` và biểu đồ |
| `src/robustness.py` | Kiểm tra độ vững: kết quả theo tuần, bootstrap theo ngày, ghi `reports/robustness.md` |
| `src/check_validation.py` | Kiểm tra việc dùng chung validation cho hai việc |
| `src/scoring.py`, `app/api.py` | Chấm điểm giao dịch mới, API FastAPI |
| `src/monitor.py` | Drift: PSI và tỉ lệ thiếu của từng đặc trưng |
| `src/ab_test.py` | Công suất và A/A test cho 3 cách chia nhóm |
| `src/synthetic.py`, `src/demo_model.py` | Giao dịch giả và model demo cho test / Docker |
| `app/streamlit_app.py` | Dashboard + trò chơi |
| `tests/` | 52 test: dữ liệu giả cho logic, ví dụ tính tay cho phần ra quyết định (giới hạn K, mẫu số, không vượt "biết trước đáp án"), Platt giữ thứ tự, bootstrap, AppTest cho giao diện |

## Giới hạn

- **Không phải dữ liệu ngân hàng Việt Nam.** IEEE-CIS là giao dịch thương mại điện tử của Vesta (Mỹ).
- Giả định đơn giản: kiểm tra trúng thì chặn được toàn bộ số tiền, bỏ sót thì mất toàn bộ, mọi lượt
  kiểm tra tốn công như nhau. Ngoài đời còn chi phí làm phiền khách hàng thật bị kiểm tra nhầm.
- Nhãn `isFraud` theo định nghĩa của cuộc thi (dựa trên chargeback), có thể trễ hoặc sót.
- Chưa dùng 339 cột V và các đặc trưng "nhận diện khách hàng" mà đội thắng cuộc thi dùng; PR-AUC có thể cao hơn nhiều.
- API chưa có đăng nhập, và phần drift chỉ nhớ các giao dịch gần nhất trong bộ nhớ của một tiến trình (khởi động lại là mất).
- Số ngày A/B test tính từ 28 ngày dữ liệu cũ: ngoài đời dao động có thể khác.
- "Giờ" trong ngày chỉ đúng tương đối, vì mốc thời gian của dữ liệu không được công bố.
- Ở chế độ chơi, tỉ lệ gian lận được tăng lên 20% (4/20) cho dễ chơi; ngoài đời chỉ ~3,5%.

## Bước tiếp theo

1. Thêm chi phí làm phiền khách hàng bị kiểm tra nhầm vào mô phỏng, xem cách chọn nào còn tốt nhất.
2. Thử thêm các cột V và đặc trưng "nhận diện khách hàng", đo xem PR-AUC tăng bao nhiêu
   và tiền chặn được có tăng theo không.
3. Cho bạn bè chơi "Làm trưởng phòng", so điểm trung bình của người với model.

## Giấy phép

Code dùng giấy phép [MIT](LICENSE). Dữ liệu và model bên thứ ba giữ giấy phép riêng của nguồn gốc.
