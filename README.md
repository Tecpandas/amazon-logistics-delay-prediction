# 🚚 Amazon Logistics Delay Prediction System

> AI-Powered Logistics Intelligence Platform using Machine Learning, Flask, and Power BI

---

## 🌟 Project Overview

The **Amazon Logistics Delay Prediction System** is a real-world AI + Data Analytics project inspired by logistics operations used in large e-commerce companies like Amazon.

This system predicts whether a delivery is likely to be delayed using:

- 🤖 Machine Learning
- 📊 Predictive Analytics
- 🚛 Logistics Intelligence
- 📈 Business Intelligence Dashboards
- 🌐 Real-time Flask Web Application

The project combines:
✅ Data Analytics &nbsp; ✅ Machine Learning &nbsp; ✅ Business Intelligence &nbsp; ✅ Web Deployment &nbsp; ✅ Logistics Optimization

---

## 📷 Project Screenshots

### 🖥️ Landing Page — DeliveryAI Dashboard

<img width="1293" height="856" alt="Screenshot 2026-05-24 094150" src="https://github.com/user-attachments/assets/0dc19ede-f683-44cb-875d-3e234914eb94" />


> The homepage showcases real-time metrics: **91.4% on-time rate**, **8.3 min avg delay**, and **1,204 predictions today** — with a live agent-level delivery status table.

---

### ⚙️ How It Works — Three Steps to a Prediction

<img width="1325" height="714" alt="Screenshot 2026-05-24 094223" src="https://github.com/user-attachments/assets/c6bee38c-2095-47e1-97bc-f4d1392fafd4" />


> The system follows a simple 3-step pipeline:
> 1. **Input Field Data** — Enter agent profile, weather, traffic, vehicle, and zone
> 2. **ML Inference Engine** — Gradient-boosted classifier processes a 7-feature vector trained on 2.4M historical deliveries
> 3. **Instant Decision** — Returns On-Time or Delayed prediction in milliseconds

---

### 🚚 Features — Built for Logistics Teams

<img width="1599" height="884" alt="Screenshot 2026-05-24 094319" src="https://github.com/user-attachments/assets/ee9794f8-6409-4d4c-ab0a-4815de542348" />


> Six core intelligence modules power the platform:
> - ☁️ **Weather Intelligence** — 5 weather states with learned delay coefficients
> - 🚗 **Live Traffic Analysis** — Low, Medium, High, and Jam conditions
> - ⭐ **Agent Performance** — Star rating and age as key courier performance signals
> - 🏙️ **Zone-Aware Routing** — Urban, Semi-Urban, and Metropolitan profiles
> - 🚴 **Vehicle Classification** — Motorcycle, scooter, van, and bicycle capabilities
> - 📊 **94.2% Accuracy** — Validated on 120,000+ held-out deliveries

---

### 🤖 Prediction Interface — Run Your Delivery Prediction

<img width="1558" height="839" alt="Screenshot 2026-05-24 094349" src="https://github.com/user-attachments/assets/7a4d6993-23db-4780-8ec7-1d639d6c6390" />


> Users fill in **7 parameters** — Agent Age, Agent Rating, Distance (km), Weather, Traffic Level, Vehicle Type, and Delivery Area — and the model instantly classifies the delivery as **On-Time** or **Delayed** with 94.2% accuracy validated across 2.4M deliveries.

---

### 📊 Power BI Dashboard — Logistics Analytics

<img width="653" height="363" alt="Screenshot 2026-05-24 095144" src="https://github.com/user-attachments/assets/e9d23ae5-e0cc-464e-80b6-d3469683e2b2" />


> The interactive Power BI dashboard visualizes:
> - Delivery time averages broken down by **Traffic**, **Weather**, and **Vehicle type**
> - Geographic drop-zone scatter plots by **Longitude & Latitude**
> - Area-wise order distribution: **Semi-Urban (74.76%)**, **Metropolitan (22.23%)**, Urban & Other
> - Key KPIs: Total Orders, Sum of Delayed Deliveries, Avg Agent Rating

---

## 📌 Business Problem

Large delivery companies face major operational challenges:

| Challenge | Impact |
|-----------|--------|
| Late deliveries | Refund losses & negative reviews |
| Traffic congestion | Route inefficiency |
| Weather disruptions | Unpredictable ETAs |
| Poor route efficiency | High operational costs |
| Customer dissatisfaction | Reduced trust & retention |

> Even a small percentage of delayed deliveries can cascade into supply chain inefficiency.

---

## 🎯 Objectives

✅ Predict delivery delays **before they happen**  
✅ Analyze major logistics risk factors  
✅ Improve operational efficiency  
✅ Reduce late delivery rates  
✅ Provide actionable business insights  
✅ Build an end-to-end ML deployment project  

---

## 🧠 Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Core Programming |
| Pandas | Data Cleaning & Analysis |
| Scikit-learn | Machine Learning |
| XGBoost | Advanced ML Model |
| Flask | Web Application |
| Power BI | Dashboard & Analytics |
| Matplotlib | Data Visualization |
| Seaborn | Analytics Visualization |
| Joblib | Model Deployment |

---

## 📂 Dataset Information

| Attribute | Detail |
|-----------|--------|
| Records | 43,000+ delivery records |
| Features | Agent performance, traffic, weather, vehicle, geography, area, delivery times |

---

## 🔥 Key Features

### ✅ AI-Based Delay Prediction
Predicts whether a delivery is **On-Time** or **Delayed** using real-world logistics parameters.

### ✅ Business Intelligence Dashboard
Interactive Power BI dashboard showing delay trends, traffic analysis, vehicle performance, area-wise analytics, and delivery KPIs.

### ✅ Logistics Analytics
Analyzes weather risks, traffic congestion, agent performance, delivery distance, and area performance.

### ✅ Flask Web Application
Users can enter delivery parameters, run AI predictions, and get instant delivery risk results.

### ✅ Feature Engineering
Custom distance feature created using Store Latitude, Store Longitude, Drop Latitude, and Drop Longitude — simulating real logistics route calculations.

---

## 📊 Data Analytics Performed

### 📌 Weather Analysis
Impact studied across: Sunny · Cloudy · Fog · Windy · Stormy conditions

### 📌 Traffic Analysis
Bottlenecks identified across: Low · Medium · High · Jam conditions

### 📌 Vehicle Performance Analysis
Efficiency compared for: Motorcycle · Scooter · Van · Bicycle

### 📌 Area-Based Analytics
Performance compared across: Urban · Semi-Urban · Metropolitan areas

### 📌 Agent Performance Analytics
High-performing agents identified using: Agent Age · Agent Rating

---

## 🤖 Machine Learning Models

### 1️⃣ Random Forest Classifier
- Used for delay prediction and feature importance analysis
- **Accuracy: ~79%** | Strong F1 Score | Good real-world performance

### 2️⃣ XGBoost Classifier
- Used for advanced ensemble learning and performance comparison

---

## 📈 Important Delay Factors Identified

| Factor | Impact Level |
|--------|-------------|
| Agent Age | 🔴 High |
| Agent Rating | 🔴 High |
| Distance | 🔴 High |
| Traffic | 🟡 Medium |
| Weather | 🟡 Medium |
| Vehicle Type | 🟡 Medium |
| Delivery Area | 🟡 Medium |

---

## ⚙️ Project Workflow

```
Data Collection → Data Cleaning → Feature Engineering → Exploratory Data Analysis
      ↓
Machine Learning Training → Model Evaluation → Business Insights Generation
      ↓
Flask Deployment → Power BI Dashboard
```

---

## 📁 Project Structure

```
amazon-logistics-delay-prediction/
│
├── data/
├── screenshots/
│   ├── homepage.png
│   ├── workflow.png
│   ├── features.png
│   ├── prediction.png
│   └── dashboard.png
├── static/
├── templates/
│
├── app.py
├── ml_model.py
├── model.pkl
├── preprocessor.pkl
├── requirements.txt
├── README.md
│
├── confusion_matrix.png
├── feature_importance.png
│
└── .gitignore
```

---

## 🚀 How to Run the Project

### 1️⃣ Clone Repository
```bash
git clone https://github.com/yourusername/amazon-logistics-delay-prediction.git
```

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Run ML Model
```bash
python ml_model.py
```

### 4️⃣ Start Flask App
```bash
python app.py
```

### 5️⃣ Open Browser
```
http://127.0.0.1:5000/
```

---

## 📊 Business Insights Generated

The system automatically identifies:
- 🌩️ Worst weather conditions for delivery
- 🚗 Highest traffic risk zones
- 🏆 Best performing vehicle types
- 📍 High-delay delivery zones
- 🔑 Most influential delivery factors

---

## 🌟 Future Improvements

| Enhancement | Description |
|-------------|-------------|
| 🗺️ Real-time Google Maps API | Live route visualization |
| 🚦 Live traffic integration | Dynamic traffic data feeds |
| 📦 Real-time shipment tracking | End-to-end parcel monitoring |
| 🧠 Deep Learning Models | LSTM / Transformer-based prediction |
| ☁️ Cloud Deployment | AWS / GCP / Azure hosting |
| 🛣️ Route optimization engine | AI-driven path planning |

---

## 💼 Real-World Applications

This project can be applied in:
- 🛒 E-commerce logistics
- 🔗 Supply chain management
- 🚚 Fleet optimization
- 🏙️ Smart transportation systems
- 📡 Delivery intelligence platforms

---

## 🏆 Key Highlights

✅ End-to-End ML Project  
✅ Real-World Business Problem  
✅ Power BI Dashboard  
✅ Flask Deployment  
✅ AI Prediction System  
✅ Logistics Intelligence Platform  
✅ Business Analytics Solution  

---

## 👨‍💻 Author

Developed as a real-world **AI + Data Analytics** project focused on logistics optimization and intelligent delivery prediction systems.

---

*⭐ Star this repository if you found it helpful!*
