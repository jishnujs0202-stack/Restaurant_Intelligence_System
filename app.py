import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Restaurant Intelligence System",
    page_icon="🍽️",
    layout="wide"
)

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv("dataset/Dataset.csv")
    df["Cuisines"] = df["Cuisines"].fillna("Unknown")
    df["City"] = df["City"].fillna("Unknown")
    return df

df = load_data()

# =========================
# LOAD RATING MODEL
# =========================
@st.cache_resource
def load_rating_model():
    return joblib.load("Task1_Rating_Prediction/rating_model.pkl")

rating_model = load_rating_model()

# =========================
# RECOMMENDATION SETUP
# =========================
df["Features"] = (
    df["Cuisines"].astype(str) + " " +
    df["City"].astype(str) + " " +
    df["Price range"].astype(str)
)

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["Features"])

def recommend_restaurants(cuisine, city, price_range, top_n=5):
    query = f"{cuisine} {city} {price_range}"
    query_vector = tfidf.transform([query])

    similarity_scores = cosine_similarity(
        query_vector,
        tfidf_matrix
    ).flatten()

    top_indices = similarity_scores.argsort()[::-1]

    recommendations = df.iloc[top_indices]

    recommendations = recommendations[
        recommendations["Aggregate rating"] >= 3.0
    ]

    return recommendations[[
        "Restaurant Name",
        "City",
        "Cuisines",
        "Average Cost for two",
        "Price range",
        "Aggregate rating",
        "Votes"
    ]].head(top_n)

# =========================
# SIDEBAR
# =========================
st.sidebar.title("🍽️ Restaurant Intelligence")
page = st.sidebar.radio(
    "Select Module",
    [
        "🏠 Dashboard",
        "⭐ Rating Prediction",
        "🍽 Recommendation System",
        "🍜 Cuisine Classification",
        "📍 Location Analysis"
    ]
)

# =========================
# DASHBOARD
# =========================
if page == "🏠 Dashboard":
    st.title("🍽️ Restaurant Intelligence System")

    st.write("""
    This project analyzes restaurant data and provides machine learning-based
    insights for rating prediction, restaurant recommendation, cuisine classification,
    and location-based analysis.
    """)

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Restaurants", df.shape[0])
    col2.metric("Total Cities", df["City"].nunique())
    col3.metric("Total Cuisines", df["Cuisines"].nunique())
    col4.metric("Average Rating", round(df["Aggregate rating"].mean(), 2))

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

# =========================
# RATING PREDICTION
# =========================
elif page == "⭐ Rating Prediction":
    st.title("⭐ Restaurant Rating Prediction")

    st.write("Predict the aggregate rating of a restaurant using selected features.")

    city = st.selectbox("Select City", sorted(df["City"].unique()))
    cuisine = st.selectbox("Select Cuisine", sorted(df["Cuisines"].unique()))
    cost = st.number_input("Average Cost for Two", min_value=0, value=500)
    price_range = st.selectbox("Price Range", sorted(df["Price range"].unique()))
    votes = st.number_input("Votes", min_value=0, value=100)
    table_booking = st.selectbox("Has Table Booking", ["Yes", "No"])
    online_delivery = st.selectbox("Has Online Delivery", ["Yes", "No"])

    if st.button("Predict Rating"):
        temp_df = df.copy()

        from sklearn.preprocessing import LabelEncoder

        le_city = LabelEncoder()
        le_cuisine = LabelEncoder()
        le_booking = LabelEncoder()
        le_delivery = LabelEncoder()

        temp_df["City"] = le_city.fit_transform(temp_df["City"])
        temp_df["Cuisines"] = le_cuisine.fit_transform(temp_df["Cuisines"])
        temp_df["Has Table booking"] = le_booking.fit_transform(temp_df["Has Table booking"])
        temp_df["Has Online delivery"] = le_delivery.fit_transform(temp_df["Has Online delivery"])

        city_encoded = le_city.transform([city])[0]
        cuisine_encoded = le_cuisine.transform([cuisine])[0]
        booking_encoded = le_booking.transform([table_booking])[0]
        delivery_encoded = le_delivery.transform([online_delivery])[0]

        input_data = pd.DataFrame([[
            city_encoded,
            cuisine_encoded,
            cost,
            price_range,
            votes,
            booking_encoded,
            delivery_encoded
        ]], columns=[
            "City",
            "Cuisines",
            "Average Cost for two",
            "Price range",
            "Votes",
            "Has Table booking",
            "Has Online delivery"
        ])

        prediction = rating_model.predict(input_data)[0]

        st.success(f"Predicted Restaurant Rating: ⭐ {round(prediction, 2)}")

# =========================
# RECOMMENDATION SYSTEM
# =========================
elif page == "🍽 Recommendation System":
    st.title("🍽 Restaurant Recommendation System")

    cuisine = st.selectbox("Select Preferred Cuisine", sorted(df["Cuisines"].unique()))
    city = st.selectbox("Select City", sorted(df["City"].unique()))
    price_range = st.selectbox("Select Price Range", sorted(df["Price range"].unique()))

    if st.button("Get Recommendations"):
        recommendations = recommend_restaurants(
            cuisine,
            city,
            price_range
        )

        st.subheader("Top Recommended Restaurants")

        for _, row in recommendations.iterrows():
            st.markdown(f"### {row['Restaurant Name']}")
            st.write(f"📍 City: {row['City']}")
            st.write(f"🍴 Cuisine: {row['Cuisines']}")
            st.write(f"💰 Cost for Two: ₹{row['Average Cost for two']}")
            st.write(f"🏷 Price Range: {row['Price range']}")
            st.write(f"⭐ Rating: {row['Aggregate rating']}")
            st.write(f"🗳 Votes: {row['Votes']}")
            st.divider()

# =========================
# CUISINE CLASSIFICATION
# =========================
elif page == "🍜 Cuisine Classification":
    st.title("🍜 Cuisine Classification")

    st.write("""
    This module classifies restaurants into cuisine categories using machine learning.
    The model was trained using restaurant features such as city, rating, cost,
    votes, table booking, and online delivery.
    """)

    st.info("""
    Cuisine classification is challenging because many cuisines have similar
    ratings, costs, and service features. The dataset also has class imbalance,
    with North Indian cuisine appearing much more frequently than others.
    """)

    st.subheader("Cuisine Distribution")

    cuisine_data = df["Cuisines"].dropna().str.split(", ").explode()
    top_cuisines = cuisine_data.value_counts().head(10)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=top_cuisines.values, y=top_cuisines.index, ax=ax)
    ax.set_title("Top 10 Cuisines")
    ax.set_xlabel("Number of Restaurants")
    ax.set_ylabel("Cuisine")

    st.pyplot(fig)

    st.write("""
    The classification model was evaluated using accuracy, precision, recall,
    F1-score, and confusion matrix in the Task 3 notebook.
    """)

# =========================
# LOCATION ANALYSIS
# =========================
elif page == "📍 Location Analysis":
    st.title("📍 Location-Based Restaurant Analysis")

    st.subheader("Top 10 Cities by Number of Restaurants")

    city_counts = df["City"].value_counts().head(10)

    fig1, ax1 = plt.subplots(figsize=(10, 5))
    sns.barplot(x=city_counts.values, y=city_counts.index, ax=ax1)
    ax1.set_xlabel("Number of Restaurants")
    ax1.set_ylabel("City")
    ax1.set_title("Top 10 Cities by Restaurant Count")

    st.pyplot(fig1)

    st.subheader("Top Cities by Average Rating")

    city_rating = (
        df.groupby("City")["Aggregate rating"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    sns.barplot(x=city_rating.values, y=city_rating.index, ax=ax2)
    ax2.set_xlabel("Average Rating")
    ax2.set_ylabel("City")
    ax2.set_title("Top Cities by Average Rating")

    st.pyplot(fig2)

    st.subheader("Cities with Highest Average Price Range")

    price_city = (
        df.groupby("City")["Price range"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    fig3, ax3 = plt.subplots(figsize=(10, 5))
    sns.barplot(x=price_city.values, y=price_city.index, ax=ax3)
    ax3.set_xlabel("Average Price Range")
    ax3.set_ylabel("City")
    ax3.set_title("Average Price Range by City")

    st.pyplot(fig3)

    st.write("""
    Location analysis shows that restaurants are highly concentrated in major
    cities. Ratings and price ranges also vary depending on city and locality.
    """)