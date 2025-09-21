# Task 2 – End-to-End ML Pipeline with Scikit-learn

## 🎯 Objective
Build a reusable and production-ready machine learning pipeline for predicting customer churn using the **Telco Customer Churn Dataset**.
## ⚙️ Methodology / Approach
1. **Dataset**: Kaggle Telco Customer Churn dataset (7043 rows, 21 columns).
2. **Preprocessing**:
   * Handle missing values
   * Encode categorical variables using **OneHotEncoder**
   * Scale numerical features
   * Combine steps using **Scikit-learn `Pipeline` + `ColumnTransformer`**
3. **Models**:
   * Logistic Regression
   * Random Forest
4. **Hyperparameter Tuning**:
   * **GridSearchCV** with 5-fold Stratified CV
   * Primary metric: **F1-score** (handles imbalance better)
5. **Evaluation**:
   * Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC
   * Visuals: ROC curves, Confusion Matrix
6. **Model Export**:
   * Save best pipeline using **joblib**
   * Reload model for production predictions
## 📊 Key Results / Observations
* **Logistic Regression (best params)**:
  * Balanced class weights, L2 penalty, lbfgs solver
  * F1 ≈ **0.63** (CV)
* **Random Forest (best params)**:\
  * Tuned n\_estimators, max\_depth, min\_samples\_split
  * F1 ≈ **0.67** (CV)
* **Observations**:\
  * Random Forest slightly outperformed Logistic Regression.
  * Logistic Regression is simpler, faster, and interpretable.
  * Both pipelines are **production-ready** and exportable.
## 🚀 Skills Gained
* Building **end-to-end ML pipelines** in Scikit-learn
* Applying **GridSearchCV** for hyperparameter tuning
* Interpreting evaluation metrics and visualizations
* Exporting models for **real-world deployment**
## ▶️ How to Run
### 1. Setup Environment
Open Google Colab and install required libraries (already included in notebook):
```bash
pip install scikit-learn pandas matplotlib seaborn joblib
```
### 2. Get Kaggle Dataset
* Go to [Kaggle Account Settings](https://www.kaggle.com/account)
* Click **Create API Token** → Download `kaggle.json`
* Upload it in Colab when prompted by the notebook
### 3. Run Notebook
* The notebook will:
  * Download dataset automatically from Kaggle
  * Preprocess and clean data
  * Train Logistic Regression & Random Forest pipelines
  * Run GridSearchCV for tuning
  * Evaluate metrics & plot curves
  * Save best pipeline to disk
### 4. Reuse Model
Example:
```python
import joblib
model = joblib.load("best_churn_model.pkl")
preds = model.predict(new_data)
```
---

Do you also want me to include **sample predictions example** (like the one you showed with probabilities) inside the README
