# Flight-Price-Prediction
Flight Price Prediction model built using Random Forest Regressor, featuring end-to-end EDA, feature engineering, and hyperparameter tuning.

# ✈️ Flight Price Prediction - ML Model

An end-to-end Machine Learning project that predicts flight ticket prices based on historical flight parameters including departure time, total stops, duration, source, and destination.

This repository focuses purely on the **Data Science pipeline**: data cleaning, Exploratory Data Analysis (EDA), feature engineering, hyperparameter tuning with `RandomizedSearchCV`, model evaluation, and serialization using `pickle`.

---

## 📌 Project Overview
Flight ticket pricing is volatile and driven by multiple non-linear factors. This project parses raw flight data, transforms complex date-time attributes into usable features, and trains a **Random Forest Regressor** to estimate ticket fares accurately.

### 🔑 Key Highlights
* **Data Preprocessing & Cleaning:** Handled missing values, null entries, and inconsistent data types.
* **Feature Engineering:** Extracted hour/minute features from departure/arrival times, converted flight durations into total minutes, and encoded categorical variables (One-Hot Encoding for airlines/routes).
* **Hyperparameter Tuning:** Optimized `n_estimators`, `max_depth`, `min_samples_split`, and `min_samples_leaf` using `RandomizedSearchCV`.
* **Model Serialization:** Exported the final trained model (`flight_rf.pkl`) via `pickle` for quick re-use and downstream integration.

---

## 🛠️ Tech Stack & Libraries
* **Language:** Python 3.x
* **Data Manipulation:** Pandas, NumPy
* **Visualization:** Seaborn, Matplotlib
* **Machine Learning:** Scikit-Learn (`RandomForestRegressor`, `RandomizedSearchCV`, `train_test_split`)
* **Model Export:** Pickle
