# 📊 Enterprise Retail Forecasting Intelligence

Multi-Model AI Forecasting • Confidence Bands • Anomaly Detection • Inventory Risk Intelligence

Built with Python, SARIMA, Prophet, Plotly & Streamlit.

---

## 🚀 Project Overview

This project simulates a real enterprise-grade retail forecasting system that:

* Compares multiple time series models
* Automatically selects the best model using RMSE
* Generates confidence intervals
* Detects demand anomalies
* Simulates inventory planning
* Calculates volatility-adjusted risk
* Presents executive KPIs in an interactive dashboard

The system is structured like a production analytics pipeline.

---

## 🧠 Business Objective

Retail businesses must answer:

* What will demand look like in the next 30–90 days?
* Which forecasting model is most reliable?
* Are we at risk of stockouts or overstock?
* How volatile is demand?
* How should inventory be adjusted?

This system integrates forecasting and inventory intelligence into one decision-support dashboard.

---

## 🏗️ System Architecture

```
Data Generation
      ↓
Preprocessing
      ↓
Multi-Model Forecasting
 (Holt-Winters | SARIMA | Prophet)
      ↓
RMSE-Based Model Selection
      ↓
Confidence Interval Estimation
      ↓
Anomaly Detection
      ↓
Inventory Simulation
      ↓
Executive Dashboard (Streamlit)
```

---

## 📈 Models Implemented

| Model        | Purpose                          |
| ------------ | -------------------------------- |
| Holt-Winters | Baseline seasonal forecasting    |
| SARIMA       | Seasonal autoregressive modeling |
| Prophet      | Advanced additive forecasting    |

Best model is selected automatically per Store–Product pair.

---

## 📊 Key Features

* Multi-model comparison with ranking
* Confidence interval visualization
* Anomaly overlay on forecast
* Revenue delta vs previous period
* Volatility-adjusted inventory risk scoring
* Financial metric formatting (₹)
* Model persistence in `/models`
* Production-style folder structure

---

## 🗂 Project Structure

```
Sales-Forecasting-Analytics/
│
├── data/
├── models/
├── outputs/
├── src/
│     ├── main.py
│     ├── data_generation.py
│     ├── preprocessing.py
│     ├── eda.py
│     ├── forecasting_model.py
│     ├── model_selection.py
│     ├── evaluation.py
│     ├── prophet_model.py
│     ├── anomaly_detection.py
│     ├── cross_validation.py
│     ├── insight_generator.py
│     └── inventory_simulation.py
│
├── dashboard/
│     └── app.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/girishshenoy16/Enterprise-Retail-Forecasting-Intelligence.git
cd Sales-Forecasting-Analytics
```

### 2️⃣ Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Mac/Linux
```

### 3️⃣ Install dependencies

```bash
python.exe -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## ▶️ Run the System

### Step 1 — Generate forecasts

```bash
python src/main.py
```

### Step 2 — Launch dashboard

```bash
streamlit run dashboard/app.py
```

---

## 📌 Example Output

* Projected Revenue (45 days): ₹8,299.62
* Revenue Growth vs Previous Period: +₹1,180.87 (16.6%)
* Inventory Gap Ratio: 22.2%
* Demand Volatility: 8.6%
* Risk Classification: Low (Volatility Adjusted)
* Best Model: Prophet

---

## 🎯 What This Project Demonstrates

* Time series modeling expertise
* Model comparison & evaluation
* Business KPI translation
* Risk modeling using volatility
* Production-style ML architecture
* Model persistence & artifact management
* Interactive executive dashboard design

---

## 🔮 Future Improvements

* Stockout probability modeling
* Automated retraining pipeline
* Model versioning
* CI/CD integration
* Real retail dataset integration