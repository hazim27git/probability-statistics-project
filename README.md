# Supermarket Sales — Probability & Statistics Analysis

A collaborative **Probability and Statistics** project analyzing retail transaction data from the Kaggle *Supermarket Sales* dataset using Python. The project combines a full statistical study in a Jupyter Notebook (`analysis.ipynb`) with an interactive **Streamlit** dashboard (`app.py`) for exploring descriptive statistics, probability models, and hypothesis tests.

---

## Project Overview

This study investigates **1,000 clean supermarket transactions** across **17 variables** from three branches in Myanmar (**Branch A – Yangon**, **Branch B – Mandalay**, and **Branch C – Naypyitaw**) recorded between January and March 2019. Rather than building machine-learning predictions, the project focuses on statistical reasoning—checking data quality, summarizing sales distributions, modeling probabilities, and testing whether observed differences across branches, genders, customer types, and payment methods are statistically significant.

---

## Repository Structure

```text
probability-statistics-project/
├── .streamlit/
│   └── config.toml                # Custom dark-theme UI configuration for Streamlit
├── dataset/
│   └── supermarket_sales.csv      # Raw Kaggle Supermarket Sales dataset (1,000 rows × 17 columns)
├── analysis.ipynb                 # Complete statistical analysis notebook (Parts 1–6)
├── app.py                         # Interactive Streamlit dashboard (4 tabs)
├── requirements.txt               # Required Python libraries
├── .gitignore                     # Excluded local cache, IDE, and virtual environment files
└── README.md                      # Project documentation and setup guide
```

### File Descriptions
- **`dataset/supermarket_sales.csv`** — Source dataset containing invoice details, branch/city, customer membership type, gender, product line, unit price, quantity, 5% tax, total amount, date/time, payment method, COGS, gross margin percentage, gross income, and customer rating.
- **`analysis.ipynb`** — Step-by-step Jupyter Notebook implementing all Python calculations, visualizations, statistical tests, research question answers, and written interpretations.
- **`app.py`** — Multi-tab Streamlit web application built on top of the same dataset with custom CSS styling, interactive charts, KPI cards, and live significance-level testing.
- **`.streamlit/config.toml`** — Theme and layout settings applied automatically when launching the Streamlit dashboard.
- **`requirements.txt`** — Lists all Python dependencies (`streamlit`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scipy`) for reproducible local execution.
- **`.gitignore`** — Prevents local virtual environments (`.venv/`), PyCharm configuration (`.idea/`), and Python cache files from cluttering the repository.

---

## Topics Covered in `analysis.ipynb`

### 1. Dataset Exploration
- Introduction to the Kaggle dataset and its 3-branch retail context.
- Shape inspection (**1,000 observations**, **17 variables**) and preview of raw records.
- Classification of **8 numerical** and **9 categorical** variables.
- Data integrity checks confirming **0 missing values** and **0 duplicate rows**.

### 2. Descriptive Statistics & Visualizations
- **Central Tendency:** Mean (**322.97**), Median (**253.85**), and Mode (**87.23**) of Total sales.
- **Dispersion:** Range (**1,031.97**), Variance (**60,459.60**), and Standard Deviation (**245.89**).
- **Quartiles & Percentiles:** Q1 (**124.42**), Q2 (**253.85**), Q3 (**471.35**), plus 10th, 90th, and 95th percentiles.
- **Outlier Detection (IQR Method):** Identifies **9 high-value outliers** above the upper bound (**991.74**), retained as valid bulk purchases.
- **Group Comparisons:** Mean sales compared across Product Line, Branch, Customer Type, and Payment Method.
- **Visualizations (5 Charts):** Histogram of Total Sales, Box Plot, Bar Chart by Product Line, Scatter Plot (Quantity vs. Total), and Correlation Heatmap.

### 3. Probability Analysis
- **Basic & Complementary Probability:** `P(E-wallet) = 0.345` (**34.5%**) and `P(not E-wallet) = 0.655` (**65.5%**).
- **Joint Probability:** `P(Female AND E-wallet) = 0.160` (**16.0%**).
- **Conditional Probability:** `P(Product line | Member)` across all six product categories.
- **Binomial Distribution:** Models the number of transactions exceeding 300 in 10 random trials (`p = 0.431`, `P(X = 4) = 24.6%`, `P(X >= 4) = 69.2%`, `E(X) = 4.31`).
- **Normal Distribution Check:** Compares theoretical Normal probability (`53.7%`) against actual data (`43.1%`) with a fitted curve, showing that Total sales are right-skewed rather than Normal.
- **Expected Value & Variance:** Average quantity purchased per transaction `E(X) = 5.51` with variance `8.54`.

### 4. Inferential Statistics (`alpha = 0.05`)
- **Sampling & Confidence Interval:** Random sample (`n = 100`, mean = **326.57**) with a **95% CI of [278.59, 374.55]**.
- **One-Sample T-Test (Total vs. 300):** `t = 2.9537`, `p = 0.0032` → **Reject H0** (average sale differs significantly from 300).
- **Welch's Independent T-Test (Male vs. Female):** `t = -1.5642`, `p = 0.1181` → **Fail to reject H0** (no significant gender spending gap).
- **One-Way ANOVA (Branches A, B, C):** `F = 0.8846`, `p = 0.4132` → **Fail to reject H0** (no significant difference across branches).
- **Chi-Square Test (Customer Type vs. Payment):** `chi2 = 5.217`, `p = 0.0736` → **Fail to reject H0** (no significant association at `alpha = 0.05`).
- **Correlation Analysis (Quantity vs. Total):** Pearson `r = 0.7055` and Spearman `rho = 0.7353` (`p < 0.001`) → Strong positive significant relationship.

### 5. Research Questions
Provides code-backed answers and interpretations for all **8 project research questions**, covering average transaction value, top-performing product line, gender spending, branch differences, top payment method, membership-payment independence, probability of sales above 300, and the quantity–sales relationship.

### 6. Final Analysis & Discussion
Synthesizes the statistical findings, compares product categories and branches, evaluates customer purchasing behavior and payment trends, highlights dataset limitations (3-month timeframe, 3 branches, no Customer ID, derived columns), and presents actionable business conclusions.

---

## Interactive Dashboard (`app.py`)

The Streamlit application (`app.py`) presents the entire analysis in a clean dark-mode interface with top-level KPI metrics (**Total Revenue**, **Transactions**, **Average Sale**, **Average Rating**) and **4 organized tabs**:

| Tab | Features Included |
| :--- | :--- |
| **1. Data Explorer** | Dataset quality cards (rows, variables, missing/duplicates), interactive table preview, numerical vs. categorical breakdown, category aggregation tables, and IQR outlier inspector |
| **2. Descriptive & Visuals** | Central tendency, dispersion, quartile/percentile KPIs, full numerical summary table, 5 styled charts (Histogram with mean/median markers, Box Plot by Product Line, Bar Chart by Branch & Customer Type, Scatter Plot, Correlation Heatmap), and group averages |
| **3. Probability** | Basic, complementary, and joint probability metrics; conditional probability bar chart for Members; Binomial PMF distribution chart; Normal curve overlay with Shapiro-Wilk normality p-value; Expected Value & Variance of Quantity |
| **4. Hypothesis Testing Lab** | Interactive significance level selector (`alpha = 0.01`, `0.05`, or `0.10`), 95% Confidence Interval card, live `Reject H0` / `Fail to reject H0` decisions for all hypothesis and correlation tests, and an automated summary table |

---

## Key Findings Summary

- **Revenue & Skewness:** Mean transaction value (**322.97**) exceeds the median (**253.85**) because a small number of large bulk orders skew the distribution rightward.
- **Balanced Performance:** *Home and lifestyle* leads product averages (**336.64**) and *Branch C* leads branch averages (**337.10**), but hypothesis testing confirms differences across branches, genders, and payment methods are not statistically significant.
- **Payment Preferences:** **E-wallet** (**34.5%**) and **Cash** (**34.4%**) are virtually tied as the most popular payment methods, ahead of **Credit card** (**31.1%**).
- **Main Sales Driver:** Basket size (**Quantity**, averaging **5.51 items**) and **Unit price** are the primary drivers of transaction value, while **Rating** shows near-zero correlation with spending.

---

## How to Run Locally

### 1. Clone the Repository
```bash
git clone [https://github.com/hazim27git/probability-statistics-project.git](https://github.com/hazim27git/probability-statistics-project.git)
cd probability-statistics-project
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```
*(If `streamlit` is not recognized in your Windows terminal, run `python -m streamlit run app.py` instead.)*

### 4. Open the Jupyter Notebook
```bash
jupyter notebook analysis.ipynb
```
*(You can also open `analysis.ipynb` directly inside PyCharm or VS Code.)*

---

## Technologies Used
- **Python 3**
- **Pandas & NumPy** — Data manipulation and numerical calculations
- **SciPy** — Probability distributions, confidence intervals, and hypothesis tests
- **Matplotlib & Seaborn** — Statistical visualizations
- **Jupyter Notebook** — Reproducible analysis workflow
- **Streamlit** — Interactive web dashboard

---

## Team Members
- **Hazim Ali** (`@hazim27git`)
- **Rubar Hazhar** (`@robarhazhar-afk`)
- **Barham Abulla** (`@[barhamabdullah85-eng]`)
