# API chấm điểm. Ảnh có sẵn model DEMO (train trên giao dịch giả) nên ai cũng chạy được ngay:
#     docker compose up --build        rồi mở http://localhost:8000/docs
# Có model thật (python -m src.train) thì docker-compose.yml tự gắn thư mục models/ vào và dùng nó.
FROM python:3.12-slim

# LightGBM cần thư viện OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv
# Cài thư viện trước khi chép code: sửa code thì Docker không phải cài lại từ đầu
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY app/api.py app/api.py
RUN python -m src.demo_model

# Không chạy bằng root
RUN useradd --create-home sentinel
USER sentinel

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
