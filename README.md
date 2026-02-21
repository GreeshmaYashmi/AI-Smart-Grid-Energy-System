# ⚡ AI Smart Grid Energy Forecasting & Anomaly Detection System

An end-to-end AI-driven energy monitoring and optimization system designed for Smart Grids, Industries, Campuses, and Data Centers.

This project combines Machine Learning, Deep Learning, Real-Time Streaming, and Explainable AI into a production-style dashboard application.

---

## 🚀 Project Overview

Modern energy systems face:

- Unpredictable demand spikes  
- Energy wastage  
- Peak load instability  
- Lack of real-time anomaly monitoring  

This system provides:

✔ Energy Consumption Forecasting  
✔ Real-Time Anomaly Detection  
✔ Dynamic Threshold Control  
✔ Optimization & Peak Load Recommendation  
✔ SHAP Explainability  
✔ Interactive Dashboard  

---

## 🧠 AI Components Implemented

### 🔹 Machine Learning
- Ridge Regression (Energy Forecasting)
- Isolation Forest (Anomaly Detection)

### 🔹 Deep Learning
- LSTM (Time-Series Forecasting)

### 🔹 Feature Engineering
- Lag Features (1, 24, 168 hours)
- Time-based Features (hour, day, month, weekend)
- Scaling and preprocessing pipeline

### 🔹 Explainable AI
- SHAP Feature Importance Analysis

---

## 🏗 System Architecture
Smart Meter Data
↓
Data Preprocessing & Feature Engineering
↓
ML / LSTM Forecasting Model
↓
Isolation Forest Anomaly Detection
↓
Optimization Engine
↓
Flask Real-Time Dashboard (Plotly)

## 
---

## 📊 Dashboard Features

- Live animated energy graph
- Real-time anomaly score monitoring
- Dynamic anomaly threshold slider
- Red alert glow on anomaly
- Optimization engine panel
- System status classification:
  - Stable
  - Warning
  - Critical
- Estimated cost savings

---

## ⚙ Optimization Logic

The system:

- Monitors peak load utilization
- Compares current load with rolling average
- Classifies system status
- Suggests load reduction
- Estimates potential savings

---

## 📂 Project Structure
energy-ai-project/
│
├── app/
│ ├── app.py
│ └── templates/
│ └── index.html
│
├── src/
│ ├── preprocessing.py
│ ├── anomaly_detection.py
│ ├── ml_model.py
│ ├── lstm_model.py
│
├── data/
│ └── processed/
│
├── models/
│
├── README.md
└── requirements.txt


---

## 🛠 Tech Stack

- Python
- Scikit-learn
- TensorFlow / Keras
- SHAP
- Flask
- Plotly
- Pandas / NumPy

---
## 📈 Evaluation Metrics

RMSE / MAE (Forecasting)

Percentile-based anomaly detection

Peak load utilization %

Estimated cost savings

## 🌍 Real-World Applications

Smart Cities

Industrial Energy Monitoring

Data Centers

Campus Energy Optimization

Power Utilities

##  Future Improvements

Reinforcement Learning for load balancing

IoT-based real-time streaming

Cloud deployment (AWS / Azure)

Demand response modeling

Carbon footprint optimization
---------------------------------
