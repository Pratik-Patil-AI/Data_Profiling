# Data Profiler — Customer Churn Analysis

A Python-based data profiling and exploratory data analysis project that transforms a raw customer dataset into a clean, analysis-ready dataset for customer churn modelling. The project demonstrates data quality assessment, preprocessing, feature engineering, statistical analysis, visualization, and automated profiling using Python.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![pandas](https://img.shields.io/badge/pandas-2.x-150458)
![Jupyter](https://img.shields.io/badge/Environment-Jupyter-orange)
![Project](https://img.shields.io/badge/Focus-Customer%20Churn-success)

## Project Overview

Customer churn occurs when a customer stops purchasing from a business. The objective of this project is to examine customer demographics, purchasing behaviour, membership information, and support interactions to identify patterns associated with churn.

The notebook follows the initial stages of a data science workflow: understanding the problem, loading and inspecting data, cleaning and preparing the dataset, performing exploratory data analysis (EDA), and generating an automated data profiling report.

**Machine learning problem:** Supervised learning — binary classification  
**Target variable:** `Churn` (`1` = customer left, `0` = customer stayed)  
**Dataset:** Synthetic customer purchase data; no real customer personal data is used.

## Dataset

The raw dataset contains **6,090 rows and 24 columns**. After removing 90 duplicate records and cleaning the data, the processed dataset contains **6,000 rows and 23 columns**.

The dataset includes:

- **Customer information:** age, gender, city, membership type, signup date
- **Purchase behaviour:** total purchases, average order value, total spent, preferred category
- **Engagement:** discount usage, return rate, email open rate, app sessions
- **Customer support:** support tickets, resolution time, satisfaction score
- **Target:** churn status

The synthetic data intentionally includes common data-quality issues such as missing values, duplicate rows, inconsistent categorical labels, numeric values stored as text, and invalid age or income entries.

## Project Workflow

### 1. Foundations and problem definition
- Overview of the data analysis and data science workflow
- Definition of the customer churn classification problem
- Introduction to tensors and their ranks using NumPy

### 2. Data loading and inspection
- Importing the CSV dataset with pandas
- Reviewing records and data types with `head()`, `info()`, and `describe()`
- Identifying missing values, duplicate records, and inconsistent entries

### 3. Data cleaning and preprocessing
- Removing duplicate records
- Standardizing gender, city, and other categorical values
- Converting income values to numeric format
- Handling invalid age and income values
- Imputing missing values using median-based strategies
- Converting date fields and engineering `Tenure_Months` and `Recency_Days`
- Removing name, email, and phone fields from the modelling dataset
- Preparing a numerical feature matrix and scaling numerical features

### 4. Exploratory Data Analysis (EDA)
- **Univariate analysis:** age, income, and purchase distributions
- **Bivariate analysis:** gender vs. purchases, income vs. churn, recency and satisfaction vs. churn
- **Categorical analysis:** churn across membership types and preferred channels
- **Multivariate analysis:** correlation heatmap, pair plots, and category-level revenue and churn analysis

### 5. Automated data profiling
- Generating an HTML report with `ydata-profiling`
- Reviewing dataset statistics, missing values, correlations, and profiling alerts

## Key Findings

- Approximately **26.9%** of customers in the synthetic dataset are labelled as churned.
- `Recency_Days` — the number of days since the last purchase — has the strongest observed correlation with churn.
- Purchase frequency, customer tenure, and satisfaction also show relationships with churn.
- Higher income and higher membership tiers are associated with lower churn rates in this dataset.
- Some numerical variables are strongly related to one another, so feature selection and multicollinearity should be considered before modelling.

> **Important:** These are patterns in a synthetic dataset, not evidence about a real business or its customers. Correlation does not establish causation.

## Data Quality Results

| Check | Result |
|---|---:|
| Raw records | 6,090 |
| Duplicate records removed | 90 |
| Processed records | 6,000 |
| Processed columns | 23 |
| Missing values after cleaning | 0 |
| Duplicate records after cleaning | 0 |
| Churn rate | Approximately 26.9% |

## Visualizations

The notebook creates visualizations to support the analysis, including:

- Missing-value analysis
- Before-and-after data cleaning comparisons
- Churn distribution
- Age, income, and purchase distributions
- Gender and purchase comparisons
- Income, recency, and satisfaction comparisons across churn groups
- Churn by membership and channel
- Correlation heatmap and pair plot
- Category-level revenue and churn analysis

Charts are saved to the `images/` directory when the notebook is run.

## Technology Stack

| Tool / Library | Purpose |
|---|---|
| Python | Core programming language |
| pandas | Data manipulation and cleaning |
| NumPy | Numerical operations and tensor concepts |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SciPy | Statistical analysis |
| ydata-profiling | Automated exploratory data profiling |
| Jupyter Notebook | Interactive analysis environment |

## Repository Structure

```text
customer-churn-data-profiler/
├── Data_Profiler.ipynb
├── README.md
├── requirements.txt
├── data/
│   ├── customer_churn_data.csv
│   └── processed/
│       └── customer_churn_clean.csv
├── images/
└── reports/
    └── profile_report.html
```

*The structure above describes the expected project layout. Include the data, report, and generated image files in the repository if you want them to be available to other users.*

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>
```

### 2. Create and activate a virtual environment

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

If the repository includes a `requirements.txt` file:

```bash
pip install -r requirements.txt
```

Otherwise, install the libraries used by the notebook:

```bash
pip install numpy pandas matplotlib seaborn scipy ydata-profiling jupyter
```

### 4. Run the notebook

```bash
jupyter notebook Data_Profiler.ipynb
```

Make sure the raw CSV is available at `data/customer_churn_data.csv` before running the notebook.

## Further Work

The notebook prepares the data for a subsequent modelling stage; it does **not** train or evaluate a churn prediction model. Possible next steps include:

1. Create a stratified train/test split.
2. Build preprocessing pipelines and fit imputers on training data only.
3. Encode categorical features and scale numerical features where appropriate.
4. Train baseline Logistic Regression and tree-based models.
5. Evaluate using precision, recall, F1-score, and ROC-AUC.
6. Investigate potential data leakage, especially the timing used to calculate `Recency_Days`.
7. Compare model performance with and without potentially leakage-prone features.

## Notes and Limitations

- The dataset is synthetic and intended for learning and demonstration.
- The data snapshot date used for tenure and recency calculations is **30 November 2026**.
- Imputation and feature preparation in the notebook are exploratory. For a predictive modelling workflow, preprocessing parameters should be fitted on the training set only, preferably inside a scikit-learn pipeline.
- `Recency_Days` must be calculated using information available at the intended prediction date to avoid target leakage.

## Author

**Your Name**  
Add your GitHub profile or LinkedIn URL here.
