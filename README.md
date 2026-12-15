# Machine Learning & Predictive Analytics Portfolio

A collection of practical machine-learning projects focused on business analytics and healthcare risk prediction. The repository currently contains a Customer Churn Prediction workflow and a Diabetes Risk Prediction workflow.

## Projects

| Project | Problem | Approach | Dataset |
|---|---|---|---|
| [Customer Churn Prediction](#1-customer-churn-prediction) | Identify customers who may discontinue a telecom service | Classification models and churn-driver analysis | Synthetic telecom dataset (5,000 records, as documented in the project) |
| [Diabetes Risk Prediction](#2-diabetes-risk-prediction) | Estimate diabetes risk from diagnostic measurements | Data cleaning, imputation, classification and feature importance | Pima Indians Diabetes dataset (768 records) |

## 1. Customer Churn Prediction

**Goal:** Build a classification workflow to identify customers who may be at risk of leaving a telecom provider.

**Workflow**
1. Prepare customer-level data and inspect data quality.
2. Encode categorical features and engineer model-ready inputs.
3. Split data into training and test sets; scale features where required.
4. Train and compare Logistic Regression, Random Forest and Gradient Boosting.
5. Evaluate with accuracy, recall, ROC-AUC, cross-validation and a confusion matrix.
6. Review churn-related patterns such as contract type, tenure, monthly charges and support availability.

**Dataset note:** The project documentation describes a synthetic dataset of 5,000 records. Results should therefore be interpreted as a learning exercise, not as evidence of performance on a production telecom population.

## 2. Diabetes Risk Prediction

**Goal:** Explore whether diagnostic measurements can help classify diabetes outcomes in a public benchmark dataset.

**Workflow**
1. Load and inspect the Pima Indians Diabetes dataset.
2. Treat clinically implausible zero values in selected measurements as missing, then impute.
3. Prepare and scale features as appropriate for the selected model.
4. Train a Random Forest classifier.
5. Evaluate using precision, recall, F1-score, ROC-AUC and a classification report.
6. Examine feature importance to understand which inputs influence predictions.

**Responsible-use note:** This is an educational machine-learning project, not a medical diagnostic tool. It must not be used to make clinical decisions. The dataset has known population and representativeness limitations.

## Repository Contents

- `customer_churn_prediction_&_Diabetes_Risk_Detection_.ipynb` — combined exploratory and modelling notebook.
- `customer_churn_prediction_&_diabetes_risk_detection_.py` — Python implementation.

## Tech Stack

- **Language:** Python
- **Data:** Pandas, NumPy
- **Machine learning:** scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebook / Google Colab

## Skills Demonstrated

Data cleaning · Exploratory data analysis · Feature engineering · Classification · Model evaluation · Cross-validation · Data visualization · Predictive analytics · Responsible AI

## Run Locally

```bash
git clone https://github.com/kulkarnielder-ux/customer-churn-prediction-Diabetes-Risk-Detection.git
cd customer-churn-prediction-Diabetes-Risk-Detection
python -m venv .venv
```

Activate the virtual environment, then install the libraries:

```bash
# Windows
.venv\\Scripts\\activate

# macOS / Linux
source .venv/bin/activate

pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook
```

## Next Improvements

- Separate the two projects into dedicated, focused repositories.
- Add a reproducible requirements file and dataset/source instructions.
- Add baseline comparisons, tuned models and clearly reported test metrics.
- Add explainability (for example, SHAP) where appropriate.
- Add tests and a documented inference workflow.

## Author

**Omkar Kulkarni**  
Data Analytics · Machine Learning · Predictive Modelling

[Portfolio](https://omkar-kulkarni-portfolio.omkar260205.chatgpt.site/) · [GitHub](https://github.com/kulkarnielder-ux)
