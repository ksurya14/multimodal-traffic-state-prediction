# 🚦 From Sight to Insight: Multimodal Traffic State Prediction

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4-red)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-green)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![Docker](https://img.shields.io/badge/Docker-Container-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 📌 Overview

Traffic congestion monitoring traditionally relies on expensive fixed infrastructure such as loop detectors and radar sensors. This project presents a **multimodal traffic state prediction system** that classifies traffic into **Free**, **Moderate**, or **Congested** using only:

* 📷 A single traffic camera image
* 🌦 Weather information
* ⏰ Time-of-day context

The system combines computer vision, density estimation, multimodal learning, and graph neural networks to produce accurate traffic-state predictions while remaining lightweight and deployable.

---

## 🎯 Objectives

* Detect vehicles from a single traffic image
* Generate Gaussian density maps
* Incorporate weather-aware contextual information
* Model spatial relationships using Scene Graph Attention Networks
* Predict traffic state in real time
* Provide an interactive Streamlit dashboard for visualization

---

## 🏗️ System Architecture

<p align="center">
<img src="assets/architecture.png" width="900">
</p>

The complete pipeline consists of five stages:

```text
Input Image
      │
      ▼
YOLOv8 Vehicle Detection
      │
      ▼
Gaussian Density Map
      │
      ▼
Weather & Time Encoder
      │
      ▼
MLP Feature Fusion
      │
      ▼
Random Forest Classifier
      │
      ▼
Traffic State Prediction
```

---

## 🔬 Methodology

### 1. Vehicle Detection

* YOLOv8m
* COCO pretrained weights
* Four vehicle classes:

  * Car
  * Truck
  * Bus
  * Motorcycle

---

### 2. Density Estimation

Gaussian Density Maps are generated using detected vehicle centroids to capture spatial traffic distribution.

Extracted features include:

* Peak Density
* Mean Density
* Density Standard Deviation
* High Density Region Fraction
* Spatial Entropy
* Vehicle Count
* Weighted Vehicle Count

---

### 3. Weather Encoder

Contextual information is encoded using:

* Sunny
* Cloudy
* Rainy

combined with sinusoidal time embeddings.

---

### 4. Multimodal Fusion

Image-derived density features are fused with weather embeddings through a lightweight MLP.

---

### 5. Traffic Classification

The fused representation is classified into:

* 🟢 Free
* 🟡 Moderate
* 🔴 Congested

using a Random Forest classifier.

---

## 🧠 Model Variants

| Variant | Description                         |
| ------- | ----------------------------------- |
| **B1**  | Rule-based baseline                 |
| **B2**  | Spatial Density Features            |
| **B3**  | Weather-Aware Feature Fusion        |
| **B4**  | Scene Graph Attention Network       |
| **B5**  | Weather-Gated Scene Graph Attention |

---

## 📊 Results

| Model | Macro-F1  | Accuracy  |
| ----- | --------- | --------- |
| B1    | 0.564     | 0.644     |
| B2    | 0.609     | 0.647     |
| B3*   | 1.000     | 1.000     |
| B4    | **0.943** | **0.939** |
| B5    | 0.928     | 0.925     |

> **Note:** B3 achieves perfect performance in a controlled benchmark setting due to ground-truth feature-label correlation. B4 and B5 provide deployment-realistic performance using YOLO-derived features.

---

## 🌦 Weather-wise Performance

| Weather | Best Model | Macro-F1 |
| ------- | ---------- | -------- |
| Sunny   | B4         | 0.946    |
| Cloudy  | B5         | 0.907    |
| Rainy   | B4         | 0.777    |

---

## 💻 Dashboard

The Streamlit application provides:

* Vehicle Detection Overlay
* Gaussian Density Heatmap
* Traffic State Prediction
* Prediction Confidence Scores
* Natural Language Summary
* Architecture Visualization
* Ablation Study
* Model Selection (B1–B5)

<p align="center">
<img src="assets/dashboard.png" width="900">
<img src="assets/dashboard_reference_2.png" width="900">
</p>

---

## 📂 Repository Structure

```text
multimodal-traffic-state-prediction/

├── assets/
├── configs/
├── dashboard/
├── data/
├── evaluation/
├── models/
├── scripts/
├── Images_to_test/
├── Dockerfile
├── requirements.txt
├── run_all.py
└── README.md
```

---

## ⚙️ Installation

Clone the repository

```bash
git clone https://github.com/ksurya14/multimodal-traffic-state-prediction.git

cd multimodal-traffic-state-prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Run the Project

Run the complete pipeline

```bash
python run_all.py
```

Launch Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

Using Docker

```bash
docker build -t traffic-state .

docker run traffic-state
```

---

## 📦 Dataset

This project uses:

* UA-DETRAC
* BDD100K Weather Classification

The datasets are **not included** in this repository because of GitHub storage limitations.

---

## 🛠 Tech Stack

* Python
* PyTorch
* YOLOv8
* Scikit-learn
* OpenCV
* NumPy
* Pandas
* Streamlit
* Docker

---

## 🔮 Future Work

* Temporal prediction using LSTM/Transformers
* Night-time traffic prediction
* Live CCTV deployment
* Edge-device optimization
* Improved weather adaptation
* Larger multi-city evaluation

---

## 📖 References

* Ultralytics YOLOv8
* UA-DETRAC Dataset
* BDD100K Dataset
* Graph Attention Networks (GAT)
* BLIP-2

---

## 👨‍💻 Authors

**Suryateja Konduri**
M.S. Data Science, University of Maryland

---

## 📄 License

This project is released under the MIT License.
