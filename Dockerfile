FROM python:3.11-slim

LABEL maintainer="Group 20 - Visionaries"
LABEL description="Multimodal Traffic State Prediction — MSML640 Spring 2026"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 git wget \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONWARNINGS="ignore::UserWarning,ignore::DeprecationWarning"
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY requirements.txt .

# Use torch 2.4.0 which supports numpy 2.x, install from PyPI (not pytorch.org)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        "torch==2.4.0" \
        "torchvision==0.19.0" && \
    pip install --no-cache-dir \
        "scikit-learn>=1.3.0" \
        "scipy>=1.11.0" \
        "ultralytics>=8.0.0" \
        "opencv-python-headless>=4.8.0" \
        "pandas>=2.0.0" \
        "pyarrow>=12.0.0" \
        "PyYAML>=6.0" \
        "tqdm>=4.65.0" \
        "matplotlib>=3.7.0" \
        "seaborn>=0.12.0" \
        "Pillow>=10.0.0" \
        "streamlit>=1.25.0" \
        "plotly>=5.15.0"

# Verify torch + numpy work together
RUN python -c "import numpy; import torch; import sklearn; print('numpy:', numpy.__version__, 'torch:', torch.__version__); t=torch.tensor([1.0,2.0]); print('tensor->list:', t.tolist())"

COPY . .

RUN mkdir -p outputs/checkpoints outputs/results outputs/plots dataset/processed

EXPOSE 8501

RUN mkdir -p /root/.streamlit && \
    printf '[server]\nheadless = true\naddress = "0.0.0.0"\nport = 8501\n' \
    > /root/.streamlit/config.toml

RUN python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')" || true

CMD ["streamlit", "run", "dashboard/app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]