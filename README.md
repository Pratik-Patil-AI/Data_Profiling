# 🏥 Data Cleaning — Patient Health Records Project

<<<<<<< Updated upstream
Fixing missing values and outliers in a patient health dataset,
to make it **ready for a machine learning model that predicts disease risk**.
=======
Cleaning, exploring and profiling a customer purchase dataset,
to make it **ready for a machine learning model that predicts customer churn**.
>>>>>>> Stashed changes

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![pandas](https://img.shields.io/badge/pandas-2.x-150458) ![Status](https://img.shields.io/badge/status-complete-brightgreen)

## 🎯 Goal
<<<<<<< Updated upstream
You are a **Data Analyst** at a healthcare company. The task is to load the patient data, find the missing values and wrong readings,
fix them, and prepare the data to predict **disease risk** (is the patient at high risk?).
=======
You are a **Junior Data Analyst** at a retail company. The task is to load the customer data, find the problems in it,
clean it, explore it with charts, and prepare it to predict **churn** (will a customer stop buying?).
>>>>>>> Stashed changes

**ML problem:** supervised **binary classification**. `disease_risk = 1` means high risk, `0` means low risk.

## 📁 Project Structure
```
<<<<<<< Updated upstream
├── Data_Cleaning_Missing_Values_and_Outliers.ipynb   # Main notebook (Parts A to C)
├── README.md
├── requirements.txt
├── data/
│   ├── patient_health_records.csv                     # Raw data (5,000 rows, 9 columns, has problems)
│   └── patient_health_records_cleaned.csv            # Clean data (5,000 rows, 9 columns)
└── images/                                           # All charts used in this README
```

## 🗂️ Dataset
`data/patient_health_records.csv` is a **synthetic** dataset made to look like real patient health data
(5,000 patients, about 27.5% high risk). It has real-life problems on purpose, so the cleaning work is meaningful:
missing values in 6 columns and wrong readings (outliers) in 4 columns.
=======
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
>>>>>>> Stashed changes
No real personal data is used.

| Group | Columns |
|---|---|
<<<<<<< Updated upstream
| Patient details | patient_id, age, gender, region |
| Health readings | bmi, blood_pressure, cholesterol, glucose |
| Target | **disease_risk** (1 = high risk, 0 = low risk) |
=======
| Customer details | customer_id, customer_name, email, phone, age, gender, annual_income, city |
| Account | membership_type, signup_date, preferred_channel |
| Buying behaviour | total_purchases, avg_order_value, total_spent, last_purchase_date, preferred_category, discount_usage_rate, return_rate |
| Engagement | email_open_rate, app_sessions_per_month |
| Support | tickets_raised, avg_resolution_hours, satisfaction_score |
| Target | **churned** (1 = left, 0 = stayed) |
>>>>>>> Stashed changes

## 🧭 What the Notebook Covers
| Part | Tasks |
|---|---|
<<<<<<< Updated upstream
| **1 – Load data** | Load the CSV file · `head`, `info`, `describe` |
| **A – Missing values** | Find missing values · check if they are random · mean, median, most frequent, random sample, KNN and MICE · masking test |
| **B – Outliers** | Z-score, IQR and percentile methods · remove outliers · winsorization (capping) · compare before and after |
| **C – Final dataset** | Build the clean data · check it · save it · summary |

---

## 🧩 Part A — Missing Values
![Missing values](images/01_missing_values.png)

6 columns had missing values (up to **9.88%** in `glucose`). No column is above 10%, so we keep all of them.
The gaps are **not random**: BMI is missing more for age 60+, cholesterol more in the East, and glucose more when BMI is under 25.

| Problem | Fix |
|---|---|
| Missing `gender` and `region` | Filled with the most common value |
| Missing `age`, `bmi`, `cholesterol`, `glucose` | Filled with MICE (best method in the masking test) |
| Dropping rows with missing values | Not used (loses about 33% of the data, 5,000 → 3,332 rows) |
=======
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
>>>>>>> Stashed changes

![Imputation comparison](images/02_imputation_comparison.png)

<<<<<<< Updated upstream
We cannot check filled values in the real data, so we did a **masking test**: hide 10% of known values, fill them, and measure the error.
**MICE** had the lowest error (average normalised RMSE **0.878**), about 12% lower than mean, median or KNN (about 0.998).
Random sampling was the worst (1.40).

## 🚨 Part B — Outliers
![Outlier boxplots](images/03_outlier_boxplots.png)

`bmi`, `blood_pressure`, `cholesterol` and `glucose` all have extreme values
(BMI up to 84.7, blood pressure up to 315.9, cholesterol up to 646.1, glucose up to 597.4). These look like entry or measurement errors.

| Method | Values flagged | Rows flagged |
|---|---|---|
| Z-score (\|z\| > 3) | 237 | 227 (4.5%) |
| IQR (1.5×) | 355 | 343 (6.9%) |
| Percentile (1 / 99) | 308 | 296 (5.9%) |

- **Z-score** flags the fewest, because outliers raise the mean and std and hide themselves.
- **IQR** is not affected by this, so it flags the most.
- Removing rows loses 4.5% to 6.9% of the patients. In healthcare an extreme reading can be a real, very sick patient.

**Winsorization** (capping) keeps all rows. A 1/99 cap leaves extreme glucose and blood pressure values, because more than 1% of them are wrong.
Capping at the **IQR fences** works best:

| Column | Lower fence | Upper fence |
|---|---|---|
| bmi | 13.72 | 37.12 |
| blood_pressure | 87.40 | 153.00 |
| cholesterol | 99.55 | 275.15 |
| glucose | 47.75 | 133.75 |

![Before and after outlier treatment](images/04_before_after_boxplots.png)

IQR capping brings the skewness close to zero (max \|skew\| 7.07 → 0.30) and keeps all 5,000 patients.
=======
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
>>>>>>> Stashed changes

## ✅ Part C — Final Clean Dataset
**Order matters:** handle outliers **first**, then fill missing values. Otherwise extreme values mislead KNN and MICE.

<<<<<<< Updated upstream
1. Cap the 4 health columns at the IQR fences
2. Fill numeric gaps with MICE
3. Fill `gender` and `region` with the most common value
4. Check and save `data/patient_health_records_cleaned.csv`
=======
Customers who left bought a long time ago and gave lower satisfaction scores. **Recency is by far the strongest sign of churn.**
>>>>>>> Stashed changes

![Before and after cleaning](images/05_before_after_histograms.png)

<<<<<<< Updated upstream
After cleaning there are no missing values, no extreme tails, and all 5,000 patients are kept.
=======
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
>>>>>>> Stashed changes

---

## ✅ Main Findings
<<<<<<< Updated upstream
1. **MICE** is the best way to fill the numeric gaps, because the gaps depend on other columns.
2. **Winsorization with IQR fences** protects the data best: no skew and no lost patients.
3. Z-score misses outliers (masking effect), and 1/99 caps leave extreme glucose and blood pressure values.
4. ⚠️ **Data leakage:** the fences and MICE were fitted on all rows. In a real project, fit them on the **training data only**.
5. The data is **ready for ML**: no missing values, no extreme tails, no lost rows. Before modelling, drop `patient_id` (ID column).

**Next steps:** train/test split → fit caps and imputers on train only (in a Pipeline) → one-hot encoding → scaling → Logistic Regression → Random Forest → compare with F1 and ROC-AUC. Also check the capped values against medical guidelines.
=======
1. **Recency** (days since last purchase) is the strongest sign of churn (+0.72). Next are purchases, tenure and satisfaction.
2. **Higher membership level and higher income** go with fewer customers leaving. Churn falls from about 33% (Basic) to about 13% (Platinum).
3. **Channel and product category** do not change the churn rate, so they are weak features.
4. ⚠️ **Data leakage:** recency may be a leak. A customer who already left has not bought for a long time, so make sure it is something we would know at prediction time. Also, the medians were fitted on all rows. In a real project, fit them on the **training data only**.
5. The data is **ready for ML**: no missing values, correct data types, no duplicates, no personal details. Before modelling, drop `Customer_ID` (ID column).

**Next steps:** train/test split (keep the churn ratio) → fit imputers on train only (in a Pipeline) → one-hot encoding → scaling → Logistic Regression → Random Forest → compare with F1 and ROC-AUC.
>>>>>>> Stashed changes

## 🚀 How to Run
```bash
git clone https://github.com/<your-username>/patient-health-data-cleaning.git
cd patient-health-data-cleaning

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook Data_Cleaning_Missing_Values_and_Outliers.ipynb
```

## 🛠️ Tools Used
<<<<<<< Updated upstream
Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · Jupyter

## 📝 Assumptions
- The data is **synthetic**. The patterns look real, but they are not real medical results.
- IQR capping can cut some real high values (for example glucose above about 134). Confirm the limits with medical guidelines.
- The IQR fences use the standard 1.5× multiplier. A wider multiplier (for example 3×) is safer on real data.
=======
Python · pandas · NumPy · Matplotlib · Seaborn · ydata-profiling · Jupyter

## 📝 Assumptions
- The data is **synthetic**. The patterns look real, but they are not real business results.
- The cleaning rules (ages must be 18 to 100, income above ₹5,000,000 is a typo) are our own choice. Change them if your business rules are different.
- `satisfaction_score` was missing for about 19% of customers. Filling it with one median is a simple choice, so the `Satisfaction_Missing` flag is kept.
- The snapshot date used for Tenure and Recency is `2026-11-30`.
- A link between two columns (correlation) does not mean one causes the other.
>>>>>>> Stashed changes

## Author

**Pratik Patil**

GitHub: [@Pratik-Patil-AI](https://github.com/Pratik-Patil-AI)
