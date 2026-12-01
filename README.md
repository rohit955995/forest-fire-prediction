# 🔥 Forest Fire Burned-Area Prediction

An end-to-end Machine Learning project that predicts the estimated area burned by forest fires using meteorological and environmental conditions. The project includes Exploratory Data Analysis (EDA), feature engineering, model training, hyperparameter tuning, evaluation, and an interactive Streamlit web application.

## 🌐 Live Application

Run the application locally using Streamlit:

```bash
streamlit run app.py
```

## 📌 Project Overview

Forest fires can cause significant environmental and economic damage. Understanding the relationship between weather conditions and burned area can support research into forest fire behavior.

This project uses Machine Learning regression techniques to estimate the burned area (in hectares) based on weather observations and Fire Weather Index (FWI) components.

**Problem Type:** Regression

**Target Variable:** `area` (burned area in hectares)

## 🎯 Objectives

- Analyze forest fire data using Exploratory Data Analysis.
- Understand relationships between environmental variables and burned area.
- Apply feature engineering and data preprocessing.
- Train and compare multiple regression models.
- Optimize model performance using GridSearchCV.
- Evaluate predictions using MAE, RMSE, and R².
- Build an interactive Streamlit prediction application.

## 📂 Dataset

**Dataset:** Forest Fires Dataset

**Source:** UCI Machine Learning Repository

The dataset contains 517 observations and 13 original columns.

### Features

| Feature | Description |
|---|---|
| X, Y | Spatial coordinates |
| month | Month of the observation |
| day | Day of the week |
| FFMC | Fine Fuel Moisture Code |
| DMC | Duff Moisture Code |
| DC | Drought Code |
| ISI | Initial Spread Index |
| temp | Temperature (°C) |
| RH | Relative Humidity (%) |
| wind | Wind speed |
| rain | Rainfall (mm/m²) |
| area | Burned area (hectares) |

## 🛠️ Technologies Used

- **Programming:** Python
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Persistence:** Joblib
- **Web Application:** Streamlit
- **Development Environment:** Jupyter Notebook, VS Code
- **Version Control:** Git and GitHub

## 🔍 Project Workflow

### 1. Data Loading and Understanding
- Loaded the original dataset.
- Inspected dimensions, data types, and statistical summaries.
- Checked missing values and duplicate records.

### 2. Exploratory Data Analysis
- Univariate and multivariate analysis.
- Distribution and skewness analysis.
- Correlation analysis.
- Outlier investigation.
- Analysis of zero and positive burned-area values.
- Visualization of weather and environmental patterns.

### 3. Data Preprocessing and Feature Engineering
- Removed duplicate records.
- Checked missing values.
- Applied cyclic encoding to the month feature using sine and cosine transformations.
- Encoded categorical day values using OneHotEncoder.
- Applied StandardScaler to numerical features where required.
- Used a preprocessing pipeline to maintain consistent transformations.

### 4. Target Transformation

The burned-area target variable is highly right-skewed.

Applied logarithmic transformation:

```python
y_log = np.log1p(y)
```

The transformation reduced target skewness from approximately 12.80 to 1.22.

Predictions were converted back to the original hectare scale using the inverse transformation.

### 5. Model Training and Comparison

The following regression algorithms were explored:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Support Vector Regression (SVR)
- Extra Trees Regressor
- Gradient Boosting Regressor

Hyperparameter optimization was performed using GridSearchCV with 5-fold cross-validation for selected models.

### 6. Model Evaluation

Evaluation metrics:

- **MAE:** Mean Absolute Error
- **RMSE:** Root Mean Squared Error
- **R² Score:** Coefficient of Determination

## 📊 Model Performance

The selected Gradient Boosting model trained with a logarithmic target transformation produced the following test results:

| Metric | Result |
|---|---:|
| MAE | 7.40 |
| RMSE | 19.85 |
| R² Score | -0.024 |

Baseline comparison:

| Metric | Baseline | Gradient Boosting |
|---|---:|---:|
| MAE | 14.52 | 7.40 |
| RMSE | 20.86 | 19.85 |
| R² | -0.130 | -0.024 |

**Important observation:** Although Gradient Boosting improved MAE and RMSE compared with the baseline, its negative R² score indicates that the model does not yet provide strong predictive performance on the test set. The dataset is relatively small and the target contains extreme values, which makes accurate burned-area prediction challenging.

These results are reported transparently and should not be interpreted as proof of operational fire-prediction capability.

## 🌳 Feature Importance

The selected Gradient Boosting model identified these features as the most important:

| Feature | Importance |
|---|---:|
| Temperature | 20.69% |
| DMC | 12.89% |
| Relative Humidity | 12.78% |
| Wind Speed | 11.38% |
| X Coordinate | 8.80% |
| FFMC | 5.61% |
| ISI | 5.59% |
| DC | 5.50% |

Temperature was the most influential feature according to this model's feature-importance analysis. Feature importance indicates model reliance, not causation.

## 💻 Streamlit Web Application

An interactive web application allows users to enter environmental and weather conditions and obtain an estimated burned area.

### Application Features

- Temperature input.
- Relative humidity input.
- Wind speed and rainfall input.
- Fire Weather Index component inputs.
- Location coordinates.
- Month and day selection.
- Burned-area prediction in hectares.

### Run Locally

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/forest-fire-prediction.git
```

Navigate into the project:

```bash
cd forest-fire-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Streamlit:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

## 📁 Project Structure

```text
forest-fire-prediction/
│
├── app.py
│
├── models/
│   └── forest_fire_model.pkl
│
├── notebooks/
│   └── forest_fire_analysis.ipynb
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 💾 Saved Model

The selected trained model is saved using Joblib:

```python
import joblib

joblib.dump(best_gb, "models/forest_fire_model.pkl")
```

The saved model includes the fitted preprocessing and regression pipeline, along with the target transformation.

## 🚀 Future Improvements

- Experiment with additional regression algorithms.
- Investigate methods for handling extreme target values.
- Improve generalization through robust validation strategies.
- Explore more advanced feature engineering.
- Investigate alternative target distributions and modeling approaches.
- Improve the Streamlit dashboard with visual analytics.
- Deploy the application using Streamlit Community Cloud.

## ⚠️ Disclaimer

This project is developed for educational and research purposes. Its predictions are estimates based on a limited historical dataset and should not be used for real-world emergency response, fire management, or safety-critical decisions.

## 👨‍💻 Author

**Rohit Yadav**

B.Tech Computer Science and Engineering  
Specialization: Artificial Intelligence and Machine Learning

- GitHub: https://github.com/rohit955995
- LinkedIn: https://linkedin.com/in/rohit-yadav-0001cr
- LeetCode: https://leetcode.com/u/_Rohit_yadav/

---

⭐ If you find this project interesting, consider giving the repository a star!
