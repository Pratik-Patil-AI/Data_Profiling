# 📊 Data Profiler — Customer Churn Project

Data preprocessing, feature engineering, exploratory data analysis (EDA) and automatic profiling on a customer purchase dataset,
to make it **ready for a machine learning model that predicts customer churn**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![pandas](https://img.shields.io/badge/pandas-2.x-150458) ![Status](https://img.shields.io/badge/status-complete-brightgreen)

## 🎯 Goal
You are a **Junior Data Analyst** at a consumer insights company. The task is to load the customer data, clean it, explore it,
and prepare it to predict **churn** (will a customer stop buying?).

**ML problem:** supervised **binary classification**. `Churn = 1` means the customer left, `0` means the customer stayed.

## 📁 Project Structure
```
customer-churn-data-profiler/
├── Data_Profiler.ipynb                  # Main notebook (Parts A to E, already run)
├── README.md
├── requirements.txt
├── data/
│   ├── customer_churn_data.csv          # Raw data (6,090 rows, 24 columns, has problems)
│   └── processed/
│       └── customer_churn_clean.csv     # Clean data (6,000 rows, 24 columns)
├── images/                              # All charts used in this README
├── reports/
│   ├── profile_report.html              # Pandas profiling report
│   └── Theory_Concepts.pdf              # Theory and definitions
└── scripts/
    ├── generate_data.py                 # Creates the dataset again (seed = 42)
    ├── build_notebook.py                # Builds the notebook
    └── build_theory_pdf.py              # Builds the theory PDF
```

## 🗂️ Dataset
`data/customer_churn_data.csv` is a **synthetic** dataset made to look like real retail customer data
(6,000 customers, about 27% churn). It has real-life problems on purpose, so the cleaning work is meaningful:
missing values, duplicate rows, gender written in many ways, income saved as text, impossible ages and income typing mistakes.
No real personal data is used.

| Group | Columns |
|---|---|
| Customer details | customer_id, customer_name\*, email\*, phone\*, age, gender, annual_income, city, membership_type, signup_date, preferred_channel |
| Buying behaviour | total_purchases, avg_order_value, total_spent, last_purchase_date, preferred_category, discount_usage_rate, return_rate, email_open_rate, app_sessions_per_month |
| Support | tickets_raised, avg_resolution_hours, satisfaction_score |
| Target | **churned** (1 = left, 0 = stayed) |

\* These columns are dropped during cleaning because they are not useful for prediction.

## 🧭 What the Notebook Covers
| Part | Tasks |
|---|---|
| **A – Basics** | What is data analysis · Steps of a data science project · ML problem statement · Tensors with NumPy |
| **B – Load data** | Load the CSV file with pandas |
| **C – Understand and clean** | `head`, `info`, `describe` · missing values and duplicates · filling missing values · fixing data types · dropping columns |
| **D – EDA** | Univariate · Bivariate · Multivariate analysis |
| **E – Profiling** | Pandas profiling report |

---

## 🔢 Part A — Tensors
![Tensor ranks](images/01_tensor_ranks.png)

A tensor is a block of numbers with many dimensions: scalar (rank 0), vector (rank 1), matrix (rank 2), 3-D tensor (rank 3).
Our clean data is a rank-2 tensor of **6,000 customers × 14 number columns** (the extra `Satisfaction_Missing` flag can be added as a 15th). We scale it before modelling.

## 🧹 Part C — Understand and Clean the Data
![Missing values](images/02_missing_values.png)

7 columns had missing values (up to **18.9%** in `satisfaction_score`). We also found **90 duplicate rows**,
10 different ways of writing gender, income saved as text, and impossible ages.

| Problem | Fix |
|---|---|
| 90 duplicate rows | Removed |
| Income saved as text (`"452,000"`) | Commas removed, changed to number |
| `M`, `male`, `FEMALE`, `SURAT ` | Made the same (`Male`, `Female`, `Other`, `Surat`) |
| Ages 0, 135, 999 and income typing mistakes | Marked as missing, then filled |
| Missing age, income, order value, satisfaction | Filled with the median (income: median of each membership group). A `Satisfaction_Missing` flag (0/1) keeps track of the 18.9% filled scores |
| Customers with no support record | `Tickets = 0` |
| Dates saved as text | Changed to dates, then made `Tenure_Months` and `Recency_Days` |
| Name, email, phone | Dropped |

![Before and after cleaning](images/03_outliers_before_after.png)

## 📈 Part D — Exploratory Data Analysis

### Target
![Churn distribution](images/04_churn_distribution.png)

**26.9%** of customers left (about 1 leaving customer for every 2.7 staying customers). We should use F1 / ROC-AUC, not only accuracy.

### Univariate analysis
![Age](images/05_univariate_age.png)
![Income](images/06_univariate_income.png)
![Purchases](images/07_univariate_purchases.png)

- **Age:** balanced shape. Mean 36.2, median 36.0. Most customers are 29 to 43 years old.
- **Income:** stretched to the right. Mean ₹590,750 is higher than median ₹534,000.
- **Purchases:** most customers bought 10 to 21 times. A few loyal customers bought up to 43 times.

### Bivariate analysis
![Gender vs Purchases](images/08_gender_vs_purchases.png)

Female customers buy **16.6** times on average and male customers buy **14.6** times (13.7% higher). The difference is real (p < 0.001).

![Income vs Churn](images/09_income_vs_churn.png)

The churn rate drops from **32.7%** (lowest income group) to **21.1%** (highest income group).

![Recency and satisfaction vs churn](images/10_recency_satisfaction_vs_churn.png)

Customers who left last bought a **median of 122 days** ago (mean 144). Customers who stayed bought a **median of 21 days** ago (mean 29).
Customers who left also gave lower satisfaction scores (3.18 vs 3.56).

![Churn by membership and channel](images/11_churn_by_membership_channel.png)

The churn rate is highest for **Basic** members (32.5%) and lowest for **Platinum** members (13.3%).

### Multivariate analysis
![Correlation heatmap](images/12_correlation_heatmap.png)

Columns most linked with churn: `Recency_Days` (+0.72), `Purchases` (−0.28), `Tenure_Months` (−0.25), `Satisfaction` (−0.24).
Very similar column pairs: `Tenure_Months` and `Purchases` (+0.79), `Total_Spent` and `Avg_Order_Value` (+0.70).

![Pair plot](images/13_pairplot.png)

Customers who left (red) have higher recency and lower satisfaction. Age and income overlap a lot between the two groups.

![Category revenue and churn](images/14_category_revenue_churn.png)

## 🧾 Part E — Data Profiling
Open **`reports/profile_report.html`** in your browser to see the full report.

![Profiling overview](images/15_profiling_report_overview.png)
![Profiling alerts](images/16_profiling_report_alerts.png)

The report shows 6,000 rows, **0 missing cells and 0 duplicate rows**. It gives warnings for high correlation,
many zeros in `Tickets` and `Resolution_Hours`, and the evenly spread `Income_Band`.

---

## ✅ Main Findings
1. **Recency** is by far the strongest sign of churn. Next are purchases, tenure and satisfaction.
2. Lower income and the Basic membership level go with more churn, but the effect is medium.
3. Some columns are very similar. For simple models, keep only one column from each pair (`Total_Spent` is almost `Purchases × Avg_Order_Value`).
4. ⚠️ **Data leakage:** in a real project, `Recency_Days` must be measured **before** the time when we predict churn.
5. The data is **ready for ML**: no missing values, correct data types, no duplicates, no personal details. Before modelling, drop `Customer_ID`, `Age_Group` and `Income_Band` (ID and EDA-only columns).

**Next steps:** train/test split → fit imputers on train only (in a Pipeline) → one-hot encoding → scaling → Logistic Regression → Random Forest / XGBoost → compare with F1 and ROC-AUC. Also test a model **without** `Recency_Days` to see how much it depends on this one column.

## 🚀 How to Run
```bash
git clone https://github.com/<your-username>/customer-churn-data-profiler.git
cd customer-churn-data-profiler

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook Data_Profiler.ipynb
```
To create the dataset again: `python scripts/generate_data.py`

## 🛠️ Tools Used
Python · pandas · NumPy · Matplotlib · Seaborn · SciPy · ydata-profiling · Jupyter · ReportLab

## 📄 Theory Document
Definitions and theory (data analysis, project steps, ML problem, tensors, cleaning, EDA, profiling):
[`reports/Theory_Concepts.pdf`](reports/Theory_Concepts.pdf)

## 📝 Assumptions
- The data is **synthetic** (made with a fixed random seed). The patterns look real, but they are not real business results.
- The data snapshot date is **2026-11-30**. It is used to calculate tenure and recency.
- Ages outside 18 to 100 and incomes above ₹5,000,000 are treated as typing mistakes.

## Author

**Pratik Patil**

GitHub: [@Pratik-Patil-AI](https://github.com/Pratik-Patil-AI)
