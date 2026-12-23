# 🚗 Car Price Prediction

A Machine Learning web application that predicts the selling price of used cars using **Linear Regression** and **Lasso Regression**, deployed with **Streamlit**.

---

## 📌 Project Overview

This project analyzes a dataset of used cars to predict their market selling price based on key features such as manufacturing year, present price, kilometers driven, fuel type, seller type, and transmission. It includes data exploration, correlation analysis, model training/evaluation, and an interactive web app for real-time predictions.

---

## 📂 Repository Structure

| File / Folder | Description |
| :--- | :--- |
| `app.py` | Streamlit web application script for interactive predictions |
| `Car Price Prediction (Linear & Lasso Regression).ipynb` | Jupyter Notebook covering EDA, preprocessing, model training, and evaluation |
| `car_data.csv` | Dataset used for training and testing the models |
| `car_prediction_model.pkl` | Saved/serialized machine learning model |
| `requirements.txt` | Python dependencies required to run the project |
| `.streamlit/config.toml` | Custom Streamlit theme/configuration |
| `Numeric data Correlation Heat map.png` | Heatmap visualizing correlations between numerical features |
| `car_price_evaluation.png` | Actual vs. Predicted car prices evaluation plot |

---

## 📊 Visualizations

### Feature Correlation Heatmap
![Numeric Data Correlation Heatmap](Numeric%20data%20Correlation%20Heat%20map.png)

### Model Evaluation
![Car Price Evaluation](car_price_evaluation.png)

---

## 🛠️ Tech Stack

- **Language:** Python
- **Data Analysis & Visualization:** Pandas, NumPy, Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn (Linear Regression & Lasso Regression)
- **Web Framework:** Streamlit

---
## Try Demo ![Demo Version](https://car-price-with-jo-prediction.streamlit.app/)
   ``bash
   git clone [https://github.com/JosephBotros47/Car_Price_prediction.git](https://github.com/JosephBotros47/Car_Price_prediction.git)
   cd Car_Price_prediction
