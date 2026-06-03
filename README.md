# 🍽️ Restaurant Intelligence System

## Overview

Restaurant Intelligence System is a Machine Learning project that analyzes restaurant data and provides intelligent insights through:

* ⭐ Restaurant Rating Prediction
* 🍽️ Restaurant Recommendation System
* 🍜 Cuisine Classification
* 📍 Location-Based Analysis

The project combines machine learning, recommendation systems, data visualization, and interactive deployment using Streamlit.

---

## Features

### ⭐ Task 1: Restaurant Rating Prediction

Predicts restaurant aggregate ratings using:

* City
* Cuisine
* Average Cost for Two
* Price Range
* Votes
* Table Booking Availability
* Online Delivery Availability

**Model:** Random Forest Regressor

**Performance:**

* R² Score: 0.9552
* MAE: 0.2058
* RMSE: 0.3192

---

### 🍽️ Task 2: Restaurant Recommendation System

Content-based recommendation engine that suggests restaurants based on:

* Preferred Cuisine
* City
* Price Range

**Techniques Used:**

* TF-IDF Vectorization
* Cosine Similarity

---

### 🍜 Task 3: Cuisine Classification

Classifies restaurants into cuisine categories using machine learning.

**Cuisine Categories:**

* American
* Bakery
* Cafe
* Chinese
* Continental
* Fast Food
* Mithai
* North Indian
* South Indian
* Street Food

**Model:** Random Forest Classifier

**Evaluation Metrics:**

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

---

### 📍 Task 4: Location-Based Analysis

Geographical analysis of restaurant distribution using:

* City-wise Restaurant Distribution
* Average Rating by City
* Price Range Analysis
* Interactive Maps
* Heatmaps

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib
* Seaborn
* Folium
* Streamlit
* Joblib

---

## Project Structure

```text
Restaurant_Intelligence_System
│
├── app.py
├── dataset
│   └── Dataset.csv
│
├── Task1_Rating_Prediction
├── Task2_Recommendation_System
├── Task3_Cuisine_Classification
├── Task4_Location_Analysis
│
└── requirements.txt
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/jishnujs0202-stack/Restaurant_Intelligence_System.git
cd Restaurant_Intelligence_System
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Streamlit App:

```bash
streamlit run app.py
```

---

## Results

### Rating Prediction

* R² Score: 0.9552
* Highly accurate prediction of restaurant ratings.

### Recommendation System

* Personalized restaurant recommendations based on user preferences.

### Cuisine Classification

* Multi-class cuisine prediction using restaurant attributes.

### Location Analysis

* City-level restaurant insights and geographical visualization.

---
Deployment

The project is deployed using Streamlit Community Cloud.

Live Application:
https://restaurantintelligencesystem-riauncspfhhjstmhk7rflv.streamlit.app/

## Future Improvements

* Deep Learning-based Rating Prediction
* Hybrid Recommendation System
* Real-time Restaurant Data Integration
* Cloud Deployment
* Interactive Dashboard Enhancements

---

## Author

**J S Jishnu **

B.Tech CSE (AI & Data Engineering)

GitHub: https://github.com/jishnujs0202-stack
