# 📊 Data Profiler — Customer Churn Project

Cleaning, exploring and profiling a customer purchase dataset,
to make it **ready for a machine learning model that predicts customer churn**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![pandas](https://img.shields.io/badge/pandas-2.x-150458) ![Status](https://img.shields.io/badge/status-complete-brightgreen)

## 🎯 Goal
You are a **Junior Data Analyst** at a retail company. The task is to load the customer data, find the problems in it,
clean it, explore it with charts, and prepare it to predict **churn** (will a customer stop buying?).

**ML problem:** supervised **binary classification**. `Churn = 1` means the customer left, `0` means the customer stayed.

## 📁 Project Structure
```
├── Data_Profiler.ipynb                       # Main notebook (Parts A to E)
├── README.md
├── requirements.txt
├── data/
│   ├── customer_churn_data.csv               # Raw data (6,090 rows, 24 columns, has problems)
│   └── processed/
│       └── customer_churn_clean.csv          # Clean data (6,000 rows, 23 columns)
├── reports/
│   └── profile_report.html                   # Automatic profiling report
└── images/                                   # All charts used in this README
```

## 🗂️ Dataset
`data/customer_churn_data.csv` is a **synthetic** dataset made to look like real customer data
(6,090 rows before cleaning, 6,000 after, about 26.9% of customers left). It has real-life problems on purpose, so the cleaning work is meaningful:
duplicate rows, missing values in 7 columns, text saved instead of numbers, and impossible ages.
No real personal data is used.

| Group | Columns |
|---|---|
| Customer details | customer_id, customer_name, email, phone, age, gender, annual_income, city |
| Account | membership_type, signup_date, preferred_channel |
| Buying behaviour | total_purchases, avg_order_value, total_spent, last_purchase_date, preferred_category, discount_usage_rate, return_rate |
| Engagement | email_open_rate, app_sessions_per_month |
| Support | tickets_raised, avg_resolution_hours, satisfaction_score |
| Target | **churned** (1 = left, 0 = stayed) |

## 🧭 What the Notebook Covers
| Part | Tasks |
|---|---|
| **A – Basics** | What is data analysis · steps of a data science project · ML problem statement · tensors |
| **B – Load data** | Load the CSV file |
| **C – Understand and clean** | `info`, `describe` · missing values and duplicates · fix types, text and wrong values · fill gaps · create Tenure and Recency · save clean data |
| **D – EDA** | One column at a time · two columns together · correlation heatmap · pair plot |
| **E – Profiling** | Automatic report with `ydata-profiling` |

---

## 🧩 Part C — Understand and Clean the Data
![Missing values](images/02_missing_values.png)

7 columns had missing values (up to **18.92%** in `satisfaction_score`). There were also **90 duplicate rows**,
gender written in 10 different ways, income saved as text, and ages from 0 up to 999.

| Problem | Fix |
|---|---|
| 90 duplicate rows | Removed (6,090 → 6,000 rows) |
| Income saved as text with commas | Removed commas, changed to number |
| Gender written as `M`, `male`, `FEMALE`, `other` and more | Made them `Male`, `Female`, `Other` |
| Impossible ages and income typos | Made them missing, then filled |
| Missing `age`, `annual_income`, `avg_order_value`, `discount_usage_rate` | Filled with the median (income: median of each membership group) |
| Missing `tickets_raised`, `avg_resolution_hours` | Filled with 0 (no support record = no tickets) |
| Missing `satisfaction_score` (18.92%) | Filled with the median, and kept a `Satisfaction_Missing` flag |
| Dates saved as text | Changed to dates, then made `Tenure_Months` and `Recency_Days` |
| Name, email, phone | Dropped |

![Before and after cleaning](images/03_outliers_before_after.png)

Before cleaning, the highest age was **999** and some incomes were above ₹10 million (typing mistakes).
After cleaning, ages are between 18 and about 70 and the extreme incomes are gone. The clean data has no missing values and no duplicates.

## 🔍 Part D — Exploratory Data Analysis
![Churn distribution](images/04_churn_distribution.png)

**26.9%** of customers left (about 1 leaving customer for every 2.7 staying customers), so the data is **not balanced**.
Later, use F1 or ROC-AUC (not only accuracy) and keep the same ratio in train and test data.

### One column at a time
![Age](images/05_univariate_age.png)

Most customers are in the middle age range, and the shape is fairly balanced.

![Income](images/06_univariate_income.png)

Income is stretched to the right: the mean is higher than the median because a few people earn a lot.

![Purchases](images/07_univariate_purchases.png)

Most customers buy a few times, and a few loyal customers buy many times. These high values are real, so we keep them.

### Two columns together
![Gender vs purchases](images/08_gender_vs_purchases.png)

Female customers buy more on average (about 16.6 purchases) than male customers (about 14.6). The "Other" group is small, so be careful with it.

![Income vs churn](images/09_income_vs_churn.png)

Churn drops as income grows: about **33%** in the lowest income group and about **21%** in the highest group.
Income matters, but it is not the main reason customers leave.

![Recency and satisfaction vs churn](images/10_recency_satisfaction_vs_churn.png)

Customers who left bought a long time ago and gave lower satisfaction scores. **Recency is by far the strongest sign of churn.**

![Churn by membership and channel](images/11_churn_by_membership_channel.png)

Membership level matters a lot: churn goes from about **33%** (Basic) to about **13%** (Platinum).
The channel (Online, Mobile App, In-store) does not matter, because churn is about 27% in all three.

### Many columns together
![Correlation heatmap](images/12_correlation_heatmap.png)

| Column | Correlation with Churn |
|---|---|
| Recency_Days | **+0.72** |
| Purchases | −0.28 |
| Tenure_Months | −0.25 |
| Satisfaction | −0.24 |

Some columns are very similar to each other: `Tenure_Months` and `Purchases` (0.79), `Total_Spent` and `Avg_Order_Value` (0.70).
For simple models like logistic regression, keep only one column from each such pair.

![Pair plot](images/13_pairplot.png)

Customers who left (red) have higher Recency and lower Satisfaction. Age and Income overlap a lot between the two groups, so they do not separate them well alone.

![Category revenue and churn](images/14_category_revenue_churn.png)

Fashion and Beauty bring the most money, and Sports the least. The churn rate is almost the same in every category (about 26% to 27%), so category does not help much to predict churn.

## 📑 Part E — Data Profiling
`ydata-profiling` makes a full report with one command: missing values, statistics, correlations and warnings.
Open `reports/profile_report.html` in your browser to see it.

---

## ✅ Main Findings
1. **Recency** (days since last purchase) is the strongest sign of churn (+0.72). Next are purchases, tenure and satisfaction.
2. **Higher membership level and higher income** go with fewer customers leaving. Churn falls from about 33% (Basic) to about 13% (Platinum).
3. **Channel and product category** do not change the churn rate, so they are weak features.
4. ⚠️ **Data leakage:** recency may be a leak. A customer who already left has not bought for a long time, so make sure it is something we would know at prediction time. Also, the medians were fitted on all rows. In a real project, fit them on the **training data only**.
5. The data is **ready for ML**: no missing values, correct data types, no duplicates, no personal details. Before modelling, drop `Customer_ID` (ID column).

**Next steps:** train/test split (keep the churn ratio) → fit imputers on train only (in a Pipeline) → one-hot encoding → scaling → Logistic Regression → Random Forest → compare with F1 and ROC-AUC.

## 🚀 How to Run
```bash
git clone https://github.com/<your-username>/customer-churn-data-profiler.git
cd customer-churn-data-profiler

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook Data_Profiler.ipynb
```

## 🛠️ Tools Used
Python · pandas · NumPy · Matplotlib · Seaborn · ydata-profiling · Jupyter

## 📝 Assumptions
- The data is **synthetic**. The patterns look real, but they are not real business results.
- The cleaning rules (ages must be 18 to 100, income above ₹5,000,000 is a typo) are our own choice. Change them if your business rules are different.
- `satisfaction_score` was missing for about 19% of customers. Filling it with one median is a simple choice, so the `Satisfaction_Missing` flag is kept.
- The snapshot date used for Tenure and Recency is `2026-11-30`.
- A link between two columns (correlation) does not mean one causes the other.

## Author

**Pratik Patil**

GitHub: [@Pratik-Patil-AI](https://github.com/Pratik-Patil-AI)
