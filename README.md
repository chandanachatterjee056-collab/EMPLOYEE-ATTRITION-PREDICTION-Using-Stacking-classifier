# Employee Attrition Prediction Using Ensemble Machine Learning

## 1. Project Overview

Employee Attrition Prediction is a supervised machine learning classification project designed to predict whether an employee is likely to leave an organization.

Employee turnover creates significant challenges for organizations, including recruitment expenses, employee replacement costs, productivity loss, and reduced organizational knowledge.

This project uses historical employee information, including demographic characteristics, job satisfaction, salary, work experience, and workplace conditions, to identify potential employee attrition.

The primary objective is to develop and compare four tree-based ensemble machine learning algorithms to determine the most effective model for predicting employee attrition.

**Project Type:** Supervised Machine Learning  
**Problem Type:** Binary Classification  
**Primary Algorithm:** Gradient Boosting Classifier  
**Environment:** Google Colab / Jupyter Notebook  
**Programming Language:** Python

---

## 2. Project Objectives

- Analyze employee information using Exploratory Data Analysis (EDA).
- Identify important factors associated with employee attrition.
- Perform data cleaning and preprocessing.
- Encode categorical variables and scale numerical features.
- Develop a Gradient Boosting Classification model.
- Compare Gradient Boosting with Random Forest, AdaBoost, and XGBoost.
- Evaluate model performance using classification metrics.
- Identify important features influencing attrition predictions.
- Save the trained model for future predictions.

---

## 3. Dataset Description

**Dataset Name:** HR Employee Attrition Dataset

**Dataset File:** `HR_Employee_Attrition.csv`

**Dataset Dimensions:** 1,470 rows × 35 columns.

The dataset contains employee-related information covering demographics, professional experience, compensation, job satisfaction, and workplace conditions.

### Target Variable

| Variable | Description |
|---|---|
| Attrition | Whether the employee left the organization |

Target encoding:

- `Yes = 1` (Employee left)
- `No = 0` (Employee remained)

### Feature Categories

| Category | Features |
|---|---|
| Demographics | Age, Gender, MaritalStatus, Education, EducationField |
| Workplace | Department, JobRole, JobLevel, JobInvolvement |
| Experience | TotalWorkingYears, YearsAtCompany, YearsInCurrentRole |
| Satisfaction | JobSatisfaction, EnvironmentSatisfaction, RelationshipSatisfaction |
| Compensation | MonthlyIncome, DailyRate, HourlyRate, MonthlyRate |
| Work Conditions | OverTime, BusinessTravel, WorkLifeBalance |
| Career Development | YearsSinceLastPromotion, TrainingTimesLastYear |
| Other | StockOptionLevel, NumCompaniesWorked, PerformanceRating |

### Target Distribution

- Total employees: 1,470
- Employees who left: 237
- Employees who stayed: 1,233

The dataset has an imbalanced target distribution, making recall, precision, F1-score, and ROC-AUC important evaluation metrics.

---

## 4. Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and preprocessing |
| XGBoost | Gradient boosting implementation |
| Joblib | Model serialization |
| Google Colab | Development environment |

---

## 5. Machine Learning Algorithms

Four ensemble classification algorithms are implemented and compared.

### 1. Gradient Boosting Classifier

Gradient Boosting is the primary algorithm used in this project.

It builds an ensemble of decision trees sequentially. Each new tree attempts to correct the errors made by the previous ensemble.

Advantages:
- Handles complex nonlinear relationships.
- Combines multiple weak learners.
- Can provide strong predictive performance.

### 2. Random Forest Classifier

Random Forest combines multiple decision trees using bootstrap sampling and random feature selection.

Advantages:
- Reduces overfitting compared with individual decision trees.
- Handles nonlinear relationships.
- Provides feature importance scores.

### 3. AdaBoost Classifier

AdaBoost is an ensemble algorithm that trains weak learners sequentially, increasing attention to previously misclassified observations.

Advantages:
- Combines multiple weak classifiers.
- Can improve classification performance.
- Provides a relatively simple boosting approach.

### 4. XGBoost Classifier

XGBoost is an optimized gradient boosting framework designed for efficient and scalable machine learning.

Advantages:
- Regularization support.
- Efficient training.
- Handles complex feature interactions.
- Supports class imbalance adjustments.

---

## 6. Project Workflow

The complete project follows these steps:

1. Import necessary Python libraries.
2. Load the HR Employee Attrition dataset.
3. Perform initial data inspection.
4. Check missing values and duplicate records.
5. Perform Exploratory Data Analysis.
6. Visualize employee attrition distributions.
7. Analyze categorical and numerical features.
8. Remove uninformative identifier and constant columns.
9. Encode the target variable.
10. Apply One-Hot Encoding to categorical features.
11. Apply StandardScaler to numerical features.
12. Split the dataset into training and testing sets.
13. Train four ensemble classification models.
14. Generate predictions on unseen test data.
15. Evaluate classification performance.
16. Compare model performance.
17. Identify important features.
18. Save trained models and prediction results.

---

## 7. Data Preprocessing

The following preprocessing techniques are implemented:

### Removal of Unnecessary Columns

The following columns are removed:

- EmployeeCount
- EmployeeNumber
- StandardHours
- Over18

These columns are either constant or identifiers and are not useful predictive features in this implementation.

### Missing Value Handling

- Numerical features: Median imputation.
- Categorical features: Most frequent value imputation.

### Categorical Encoding

One-Hot Encoding is used to transform categorical variables into numerical representations.

### Feature Scaling

StandardScaler is applied to numerical features to standardize their distributions.

### Train-Test Split

The dataset is divided into:

- Training dataset: 80%
- Testing dataset: 20%

Stratified splitting preserves the approximate target class distribution.

---

## 8. Model Evaluation Metrics

The four models are evaluated using the following metrics:

| Metric | Description |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted attrition cases that are actually attrition cases |
| Recall | Proportion of actual attrition cases correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| ROC-AUC | Measures the model's ability to distinguish between the two classes |

### Evaluation Visualizations

The project generates:

- Employee attrition distribution chart.
- Numerical feature distributions.
- Correlation heatmap.
- Categorical feature analysis.
- Boxplots for important numerical features.
- Model performance comparison charts.
- ROC curve comparison.
- Confusion matrix.
- Feature importance visualization.

---

## 9. Model Comparison

The project compares all four algorithms using the same training and testing datasets.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Gradient Boosting | Generated during execution | Generated during execution | Generated during execution | Generated during execution | Generated during execution |
| Random Forest | Generated during execution | Generated during execution | Generated during execution | Generated during execution | Generated during execution |
| AdaBoost | Generated during execution | Generated during execution | Generated during execution | Generated during execution | Generated during execution |
| XGBoost | Generated during execution | Generated during execution | Generated during execution | Generated during execution | Generated during execution |

**Best Model Selection:** The model with the highest F1-score is selected as the best-performing model in the implementation.

Actual performance results should be updated after executing the notebook.

---

## 10. Feature Importance Analysis

Feature importance is extracted from the selected tree-based model.

The analysis helps identify employee characteristics that contribute most to the model's predictions.

Potentially relevant feature groups include:

- Employee age and work experience.
- Monthly income and compensation.
- Job satisfaction.
- Overtime requirements.
- Distance from home.
- Years at the company.
- Work-life balance.
- Career progression.

Feature importance indicates predictive contribution, not necessarily causation.

---

## 11. Project Directory Structure

```text
Employee-Attrition-Prediction/
│
├── HR_Employee_Attrition.csv
│
├── Employee_Attrition_Prediction.ipynb
│
├── employee_attrition_artifacts/
│   │
│   ├── best_attrition_model.pkl
│   ├── all_trained_models.pkl
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   ├── predictions.csv
│   └── model_summary.txt
│
├── Employee_Attrition_Model_Artifacts.zip
│
└── README.md
```

---

## 12. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/Employee-Attrition-Prediction.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Employee-Attrition-Prediction
```

### Step 3: Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost joblib
```

### Step 4: Open Google Colab

Visit:

https://colab.research.google.com/

### Step 5: Upload the Dataset

Upload `HR_Employee_Attrition.csv` to your Colab environment.

### Step 6: Execute the Notebook

Run the complete Python implementation.

The notebook performs preprocessing, EDA, model training, evaluation, comparison, and artifact generation.

---

## 13. Model Deployment and Prediction

The selected trained model is saved using Joblib.

Example:

```python
import joblib
import pandas as pd

# Load trained model
model = joblib.load(
    "employee_attrition_artifacts/best_attrition_model.pkl"
)

# Load employee data
employee = pd.DataFrame([{
    "Age": 35,
    "BusinessTravel": "Travel_Rarely",
    "DailyRate": 800,
    "Department": "Research & Development",
    "DistanceFromHome": 10,
    "Education": 3,
    "EducationField": "Life Sciences",
    "Gender": "Male",
    "HourlyRate": 65,
    "JobInvolvement": 3,
    "JobLevel": 2,
    "JobRole": "Research Scientist",
    "JobSatisfaction": 3,
    "MaritalStatus": "Married",
    "MonthlyIncome": 5000,
    "MonthlyRate": 15000,
    "NumCompaniesWorked": 2,
    "OverTime": "No",
    "PercentSalaryHike": 15,
    "PerformanceRating": 3,
    "RelationshipSatisfaction": 3,
    "StockOptionLevel": 1,
    "TotalWorkingYears": 10,
    "TrainingTimesLastYear": 3,
    "WorkLifeBalance": 3,
    "YearsAtCompany": 5,
    "YearsInCurrentRole": 3,
    "YearsSinceLastPromotion": 1,
    "YearsWithCurrManager": 3
}])

# Predict attrition
prediction = model.predict(employee)

probability = model.predict_proba(employee)[0][1]

print("Attrition Prediction:",
      "Yes" if prediction[0] == 1 else "No")

print("Attrition Probability:", round(probability * 100, 2), "%")
```

Note: The example uses the dataset's feature schema. The trained preprocessing pipeline handles encoding and scaling automatically.

---

## 14. Business Applications

This project can support HR departments in:

- Identifying employees who may be at risk of leaving.
- Understanding workplace factors associated with turnover.
- Supporting employee retention planning.
- Analyzing employee satisfaction patterns.
- Improving workforce planning.
- Supporting data-driven HR decisions.

Predictions should be used as decision-support signals, not as grounds for penalizing or automatically targeting employees.

---

## 15. Limitations

- Predictions depend on the quality and representativeness of historical data.
- Employee behavior can change over time.
- Class imbalance can affect model performance.
- Feature importance does not establish causal relationships.
- Model performance on historical data may not generalize to other organizations.
- The current implementation uses a single train-test split rather than extensive cross-validation or hyperparameter optimization.

---

## 16. Future Improvements

Possible future enhancements include:

1. Hyperparameter tuning using GridSearchCV or RandomizedSearchCV.
2. Cross-validation for more reliable performance estimates.
3. SMOTE or other class imbalance handling techniques.
4. Explainable AI using SHAP.
5. Interactive prediction dashboard using Streamlit.
6. Deployment using Flask or FastAPI.
7. Model monitoring and performance tracking.
8. Fairness and bias evaluation across employee groups.

---

## 17. Conclusion

The Employee Attrition Prediction project demonstrates how supervised machine learning and ensemble classification algorithms can be applied to human resource analytics.

By implementing Gradient Boosting, Random Forest, AdaBoost, and XGBoost, the project provides a comparative framework for evaluating different machine learning approaches.

The selected model can help organizations identify potential employee turnover patterns and develop more informed employee retention strategies.

The project also demonstrates practical knowledge of Python programming, exploratory data analysis, feature engineering, machine learning pipelines, ensemble modeling, model evaluation, and model serialization.

---

## 18. Author

**Project:** Employee Attrition Prediction Using Ensemble Machine Learning

**Domain:** Machine Learning / Data Science / HR Analytics

**Language:** Python

**Environment:** Google Colab / Jupyter Notebook

**Algorithms:** Gradient Boosting, Random Forest, AdaBoost, XGBoost

**Repository:** Add your GitHub repository URL here.

---

*If you find this project useful, consider giving the repository a star on GitHub.*
