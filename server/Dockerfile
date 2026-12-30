FROM python:3.12-slim
WORKDIR /app
ENV TF_CPP_MIN_LOG_LEVEL=2
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Public VGG16 weights (about 600 MB), so that the application starts without internet
RUN python -c "from keras.applications import VGG16; VGG16(); VGG16(include_top=False)"
COPY . .
CMD ["gunicorn", "--bind", "0.0.0.0:9091", "--workers", "1", "--threads", "4", "--timeout", "120", "app:app"]
