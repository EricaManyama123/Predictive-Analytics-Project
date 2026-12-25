# LoanIQ – Loan Approval Prediction System

## Project Overview

LoanIQ is a machine learning project that predicts whether a loan application is likely to be **approved or rejected** based on the information provided about an applicant.

The project uses financial and personal information, including annual income, credit score, loan amount, loan term, education and asset values, to identify patterns associated with loan approval decisions.

I developed this project to understand how machine learning can be applied to a real-world banking problem. It covers the main stages of an end-to-end machine learning workflow, starting with understanding the business problem and exploring the dataset, followed by data preparation, model development, evaluation, improvement and building a web application for predictions.

The final system, LoanIQ, allows users to enter applicant information through a web interface and receive a predicted loan approval outcome.

---

## 1. Business and Problem Understanding

### Business Context

Loan approval is an important process in banking and financial institutions. When someone applies for a loan, the bank needs to assess the applicant's financial situation and credit history before making a decision.

This assessment may involve several factors, such as income, credit score, requested loan amount, repayment period and the value of assets owned by the applicant.

Reviewing these factors is necessary because lending decisions involve financial risk. Machine learning can help identify patterns in previous applications and provide predictions that may support the decision-making process.

### Problem Statement

The main problem addressed in this project is whether information about a loan applicant can be used to predict the likely outcome of their loan application.

The central question is:

**Can machine learning predict whether a loan application will be approved or rejected based on the applicant's available information?**

This is a **supervised binary classification problem** because the model learns from historical applications with known outcomes and predicts one of two classes:

- Approved
- Rejected

### Project Objective

The objective is to develop a machine learning model that can predict loan application outcomes using the available applicant information.

The project also aims to compare different classification algorithms, understand the factors influencing predictions and build a simple application through which users can interact with the trained model.

---

## 2. Data Collection and Understanding

### Dataset Description

The dataset used in this project is `loan_approval_dataset.xls`.

It contains **4,269 loan application records and 13 columns** describing applicants and their loan applications.

The dataset includes numerical and categorical variables. The `loan_status` column is the target variable, while the remaining columns provide information used to make predictions.

### Dataset Features

| Column | Description |
|---|---|
| `loan_id` | Unique identifier for each loan application. |
| `no_of_dependents` | Number of people financially dependent on the applicant. |
| `education` | Applicant's education level. |
| `self_employed` | Indicates whether the applicant is self-employed. |
| `income_annum` | Applicant's annual income. |
| `loan_amount` | Amount of money requested by the applicant. |
| `loan_term` | Loan repayment period. |
| `cibil_score` | Credit score representing the applicant's credit history. |
| `residential_assets_value` | Value of residential properties owned by the applicant. |
| `commercial_assets_value` | Value of commercial or business properties. |
| `luxury_assets_value` | Value of luxury assets owned by the applicant. |
| `bank_asset_value` | Value of the applicant's bank-related assets. |
| `loan_status` | Loan application outcome: Approved or Rejected. |

The `loan_id` column is an identifier and is not used as a predictive feature. The `loan_status` column is used as the target variable.

### Initial Data Exploration

I started by loading the dataset using Python and pandas. I then examined the first few records, dataset dimensions, column names, data types and general structure.

The data understanding process also involved checking:

- Missing values
- Duplicate records
- Numerical and categorical columns
- Distribution of the target variable
- Descriptive statistics
- Relationships between numerical features

This helped me understand the structure of the dataset and identify areas that needed attention before model development.

---

## 3. Data Cleaning and Preparation

Before training the models, I examined the dataset for quality issues and prepared it for machine learning.

The main preparation activities included:

### Handling Invalid Values

During data inspection, I identified negative values in the `residential_assets_value` column. Since a negative property asset value was not considered valid for this project, these values were treated as missing values.

The affected values were replaced with `NaN`, allowing the preprocessing pipeline to handle them consistently.

### Checking Missing and Duplicate Records

I checked the dataset for missing values and duplicate records to understand whether additional cleaning was required.

### Feature Selection

The `loan_id` column was excluded from the model inputs because it is an identifier rather than a meaningful financial feature.

The `loan_status` column was separated as the target variable.

### Training and Testing Split

The dataset was divided into training and testing sets using an **80:20 split**.

Stratified splitting was used to maintain the distribution of the target classes in both datasets. A random state of 42 was used to make the split reproducible.

### Preprocessing

I created separate preprocessing steps for numerical and categorical features.

**Numerical features:**
- Missing values were handled using median imputation.
- Numerical values were scaled using `StandardScaler`.

**Categorical features:**
- Missing values were handled using most-frequent imputation.
- Categorical values were converted into numerical representations using `OneHotEncoder`.
- `handle_unknown="ignore"` was used to handle categories that might appear in unseen data.

A `ColumnTransformer` was used to combine the numerical and categorical preprocessing pipelines.

The preprocessing steps were fitted using the training data and then applied to the test data. This helped prevent data leakage from the test set into the training process.

---

## 4. Exploratory Data Analysis and Feature Understanding

After understanding and preparing the dataset, I performed Exploratory Data Analysis (EDA) to identify patterns and relationships between the variables.

The analysis included:

- Examining the distribution of approved and rejected applications.
- Studying the distribution of numerical features.
- Comparing applicant financial characteristics.
- Creating a correlation heatmap to understand relationships between numerical variables.
- Investigating how income, loan amount, credit score and asset values relate to one another.

### Key Observations

Some of the relationships observed during the analysis included:

- Annual income had a strong positive correlation with loan amount (approximately 0.93).
- Annual income also showed a strong positive relationship with luxury asset value (approximately 0.93).
- Annual income and bank asset value had a positive correlation (approximately 0.85).
- Loan amount was positively correlated with luxury assets (approximately 0.86) and bank assets (approximately 0.79).
- Residential and commercial asset values showed a moderate positive relationship (approximately 0.41).
- CIBIL score had very weak linear correlations with the other numerical variables.

These observations helped me understand the relationships within the dataset before moving to model development.

The correlations describe relationships between variables; they do not automatically establish that one variable causes a loan to be approved or rejected.

---

## 5. Model Development

Once the dataset was prepared, I moved to model development.

I experimented with different classification algorithms to compare their ability to predict loan approval outcomes.

The models considered included:

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

### Logistic Regression

Logistic Regression was used as a baseline classification model. It estimates the probability of an application belonging to a particular class and uses a classification threshold to produce the final prediction.

### Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees. It uses the combined results to make a final classification.

### XGBoost Classifier

XGBoost is a gradient boosting algorithm that builds decision trees sequentially. Each new tree attempts to improve the errors made by the previous trees.

It was included to test whether a boosting-based model could achieve better predictive performance than the other approaches.

### Model Comparison

The models were compared using cross-validation and ROC-AUC scores.

The cross-validation results from the model comparison were:

| Model | Cross-validation ROC-AUC |
|---|---:|
| Logistic Regression | 0.966442 |
| Random Forest | 0.997091 |
| XGBoost | 0.997354 |

XGBoost achieved the highest cross-validation ROC-AUC among the three models in this comparison. It was therefore selected for further tuning and evaluation.

---

## 6. Model Improvement and Hyperparameter Tuning

After selecting XGBoost, I worked on improving its performance through hyperparameter tuning.

Hyperparameters are settings that control how a machine learning algorithm learns. Instead of choosing these values randomly, I used `GridSearchCV` to test different combinations and identify a suitable configuration.

### Parameters Tuned

The tuning process considered:

- `n_estimators`: Number of boosting trees.
- `max_depth`: Maximum depth of each tree.
- `learning_rate`: Controls how much each new tree contributes to the model.

The parameter grid contained:

- `n_estimators`: 100 and 200
- `max_depth`: 3 and 5
- `learning_rate`: 0.05 and 0.1

This produced eight parameter combinations.

I used **5-fold Stratified Cross-Validation** and ROC-AUC as the scoring metric to compare the configurations.

The tuning results were saved in:

`artifacts/xgboost_tuning_results.csv`

This file contains the tested parameter combinations, their cross-validation scores, standard deviations and ranking.

### CIBIL Score Monotonic Constraint

Another improvement involved the CIBIL score.

Since a higher CIBIL score generally represents a stronger credit history, I introduced a positive monotonic constraint for the CIBIL feature in XGBoost.

This constraint ensures that, when other input features are held constant, increasing the CIBIL score cannot reduce the model's predicted approval probability.

The purpose was to make the model's behaviour more consistent with the expected relationship between credit score and creditworthiness.

It does not mean that a high CIBIL score automatically guarantees approval. The model still considers the other applicant features when making its prediction.

---

## 7. Model Evaluation and Selection

After model training and improvement, I evaluated the selected XGBoost model using the held-out test dataset.

The test dataset was not used to fit the model, allowing me to assess its performance on data that it had not seen during training.

### Evaluation Results

The final evaluation results recorded for the selected model were:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 98.13% |
| Precision | 97.77% |
| Recall | 99.25% |
| F1-score | 98.50% |
| ROC-AUC | 99.86% |

### Understanding the Results

- **Accuracy:** The percentage of all predictions that were correct.
- **Precision:** How many applications predicted as approved were actually approved.
- **Recall:** How many of the actual approved applications the model correctly identified.
- **F1-score:** A balance between precision and recall.
- **ROC-AUC:** Measures how well the model distinguishes between the two classes across different classification thresholds.

### Confusion Matrix

The confusion matrix for the test dataset was:

| | Predicted Rejected | Predicted Approved |
|---|---:|---:|
| Actual Rejected | 311 | 12 |
| Actual Approved | 4 | 527 |

This means:

- 311 rejected applications were correctly predicted as rejected.
- 527 approved applications were correctly predicted as approved.
- 12 rejected applications were incorrectly predicted as approved.
- 4 approved applications were incorrectly predicted as rejected.

The results show strong performance on the held-out test dataset. However, these results come from the dataset used in this project and should not be treated as a guarantee of performance on real banking applications.

---

## 8. Model Interpretation

Apart from predicting loan outcomes, I also wanted to understand how the model uses applicant information.

Feature importance was used to examine which input features contributed most to the trained model's predictions.

This provides a way to explore the factors the model relies on, rather than looking only at its final accuracy.

The CIBIL monotonic constraint was also introduced as part of making the model's behaviour more consistent with the expected relationship between credit score and approval probability.

Feature importance should be interpreted carefully. It describes the model's use of information and does not necessarily prove that a feature causes a loan approval decision.

---

## 9. Model Saving and Prediction Pipeline

Once the model development and evaluation stages were completed, I saved the trained model and the preprocessing components so that they could be reused without training everything again.

The project uses saved model artifacts, including:

- `artifacts/model.pkl`
- `artifacts/preprocessor.pkl`

The trained model is saved as a pipeline containing the required preprocessing and classification steps, while the preprocessor is also saved separately.

I also worked on organizing the prediction process into reusable components so that new applicant information can be passed through the same preparation steps before a prediction is generated.

This helps keep the training and prediction processes consistent.

---

## 10. Web Application and Deployment

To make the project easier to use, I developed a web application called **LoanIQ** using Flask.

The application provides a user interface where an applicant's information can be entered and submitted for prediction.

### Main Application Components

- **Flask:** Handles application requests and connects the web interface to the prediction pipeline.
- **HTML:** Provides the structure of the web pages.
- **CSS:** Controls the appearance and layout of the interface.
- **JavaScript:** Supports interactive behaviour on the frontend.
- **Saved model artifacts:** Used to generate predictions without retraining the model.

### Prediction Workflow

The application follows this general process:

1. The user enters the applicant's information.
2. The form sends the information to the Flask application.
3. The application passes the input to the prediction pipeline.
4. The saved preprocessing and trained model are used to process the information and generate a prediction.
5. The predicted loan outcome is returned and displayed to the user.

The application is intended as a demonstration of how a trained machine learning model can be connected to a usable interface.

### Deployment

The project is being prepared for deployment using Render, with the existing GitHub repository connected to the service.

The project dependencies are maintained in `requirements.txt` to support application setup in the deployment environment.

---

## 11. Project Structure

The project is organized into different folders to separate data, notebooks, reusable components, saved artifacts and application files.

```text
Predictive-Analytics-Project/
│
├── artifacts/
│   ├── raw.csv
│   ├── train.csv
│   ├── test.csv
│   ├── model.pkl
│   ├── preprocessor.pkl
│   ├── best_model.pkl
│   ├── model_comparison.csv
│   ├── model_comparison_cv.csv
│   ├── xgboost_tuning_results.csv
│   ├── feature_importance.csv
│   └── feature_importance.png
│
├── data/
│   └── loan_approval_dataset.xls
│
├── notebooks/
│   ├── data_Understanding.ipynb
│   └── model_building.ipynb
│
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   ├── model_trainer.py
│   │   ├── model_comparison.py
│   │   ├── model_interpretation.py
│   │   ├── model_tuning.py
│   │   ├── xgboost_tuning.py
│   │   └── predict.py
│   │
│   ├── pipeline/
│   │   └── predict_pipeline.py
│   │
│   ├── logger.py
│   └── exception.py
│
├── templates/
│   └── index.html
│
├── flask_app.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

The structure separates the main responsibilities of the project:

- `data/` stores the original dataset.
- `notebooks/` contains the exploration and model development work.
- `src/components/` contains the main data processing and modelling components.
- `src/pipeline/` contains the prediction pipeline.
- `artifacts/` stores processed data, trained models and evaluation outputs.
- `templates/` contains the web interface.
- `flask_app.py` connects the Flask application to the prediction process.
- `requirements.txt` lists the Python dependencies.

---

## 12. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing, model training and evaluation |
| XGBoost | Gradient boosting classification |
| Matplotlib / Seaborn | Data visualization |
| Jupyter Notebook | Data exploration and experimentation |
| Flask | Backend web application |
| HTML, CSS and JavaScript | Frontend development |
| Git and GitHub | Version control and project repository |
| Render | Application deployment platform |

---

## 13. Future Improvements

Although the project covers the main stages of an end-to-end machine learning workflow, there are still opportunities to improve it.

Possible future improvements include:

- Testing the model with additional and more diverse loan application data.
- Exploring additional classification algorithms.
- Improving model explainability using techniques such as SHAP.
- Monitoring model performance after deployment.
- Checking for changes in incoming data and possible data drift.
- Improving data validation and handling of unusual applicant inputs.
- Adding automated testing and model retraining workflows.
- Evaluating the model for fairness and potential bias before any real-world lending use.

---

## Project Workflow

The overall workflow followed in this project is:

**Business Understanding → Data Collection → Data Understanding → Data Cleaning and Preparation → Exploratory Data Analysis → Feature Engineering and Preprocessing → Model Development → Model Comparison → Hyperparameter Tuning → Model Evaluation → Model Interpretation → Model Saving → Prediction Pipeline → Flask Web Application → Deployment**

---

## Final Note

LoanIQ demonstrates how machine learning can be used to explore and predict loan approval outcomes using historical application data.

The project goes beyond simply training a classification model. It brings together data understanding, preparation, experimentation, model evaluation, improvement and application development in one workflow.

Through this project, I have gained practical experience in building a machine learning solution from the initial business problem to a web-based prediction application.

**LoanIQ – Using data to support better understanding of loan approval decisions.**
