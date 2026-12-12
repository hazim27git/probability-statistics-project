import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# ---------------------------------------------------
# Page setup and design
# ---------------------------------------------------
st.set_page_config(
    page_title="Supermarket Sales Statistical Analysis",
    layout="wide"
)

st.markdown("""
<style>
    .stApp {
        background-color: #0B1120;
        color: #E2E8F0;
    }
    h1, h2, h3 {
        color: #00FFFF !important;
    }
    div[data-testid="stMetric"] {
        background-color: #131C31;
        border: 1px solid #1E3A5F;
        border-left: 4px solid #00FFFF;
        padding: 14px;
        border-radius: 10px;
    }
    div[data-testid="stMetricLabel"] {
        color: #A7D8FF !important;
    }
    div[data-testid="stMetricValue"] {
        color: #FFFFFF !important;
    }
    .note {
        background-color: #131C31;
        border-left: 4px solid #F59E0B;
        padding: 12px 16px;
        border-radius: 8px;
        margin: 8px 0 18px 0;
        color: #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)

CYAN = "#00FFFF"
BLUE = "#00BFFF"
RED = "#FF4C4C"
ORANGE = "#F59E0B"


# ---------------------------------------------------
# Helper functions
# ---------------------------------------------------
def style_fig(fig, ax):
    """Dark style for every chart."""
    fig.patch.set_facecolor('#0B1120')
    ax.set_facecolor('#131C31')
    ax.tick_params(colors='#E2E8F0')
    ax.xaxis.label.set_color('#A7D8FF')
    ax.yaxis.label.set_color('#A7D8FF')
    ax.title.set_color(CYAN)
    for spine in ax.spines.values():
        spine.set_color('#1E3A5F')
    ax.grid(color='#1E293B', linestyle='--', alpha=0.6)


def legend_style(ax):
    ax.legend(facecolor='#131C31', edgecolor='#1E3A5F', labelcolor='#E2E8F0')


def show(fig):
    """Show a chart in Streamlit and close it."""
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def note(text):
    """Interpretation box (orange line) shown under every result."""
    st.markdown(f'<div class="note"><b>Interpretation:</b> {text}</div>', unsafe_allow_html=True)


@st.cache_data
def load_data():
    return pd.read_csv("dataset/supermarket_sales.csv")


# ---------------------------------------------------
# Load the data and calculate the main numbers once
# ---------------------------------------------------
df = load_data()
n = len(df)
total = df["Total"]

numeric_cols = ["Unit price", "Quantity", "Tax 5%", "Total", "cogs", "gross income", "Rating"]
categorical_cols = ["Invoice ID", "Branch", "City", "Customer type", "Gender",
                    "Product line", "Payment", "Date", "Time"]

mean_value = total.mean()
median_value = total.median()
std_value = total.std()

q1 = total.quantile(0.25)
q3 = total.quantile(0.75)
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr
outliers = df[(total < lower_bound) | (total > upper_bound)]

# ---------------------------------------------------
# Title and KPI row
# ---------------------------------------------------
st.title("Supermarket Sales - Probability & Statistics Dashboard")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Revenue", f"{total.sum():,.2f}")
k2.metric("Transactions", f"{n:,}")
k3.metric("Average Sale", f"{mean_value:,.2f}")
k4.metric("Average Rating", f"{df['Rating'].mean():.2f} / 10")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Data Explorer",
    "2. Descriptive & Visuals",
    "3. Probability",
    "4. Hypothesis Testing Lab",
])


# ===================================================
# TAB 1: DATA EXPLORER
# ===================================================
with tab1:
    st.subheader("Dataset Quality & Preview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations", n)
    c2.metric("Variables", df.shape[1])
    c3.metric("Missing Values", int(df.isnull().sum().sum()))
    c4.metric("Duplicate Rows", int(df.duplicated().sum()))
    note("The dataset (Kaggle, 3 branches in Myanmar) has 1000 transactions and 17 variables. "
         "There are no missing values and no duplicate rows, so the data is clean.")

    st.dataframe(df.head(10))

    st.subheader("Variable Types")
    left, right = st.columns(2)
    left.write("**Numerical:** " + ", ".join(numeric_cols))
    right.write("**Categorical:** " + ", ".join(categorical_cols))

    st.subheader("Category Breakdown")
    col_a, col_b, col_c = st.columns(3)
    col_a.write("**By Branch & City**")
    col_a.dataframe(df.groupby(['Branch', 'City']).agg(Transactions=('Invoice ID', 'count'), Revenue=('Total', 'sum')).round(2))
    col_b.write("**By Product Line**")
    col_b.dataframe(df.groupby('Product line').agg(Transactions=('Invoice ID', 'count'), Revenue=('Total', 'sum')).round(2))
    col_c.write("**By Payment Method**")
    col_c.dataframe(df.groupby('Payment').agg(Transactions=('Invoice ID', 'count'), Revenue=('Total', 'sum')).round(2))

    st.subheader("Outliers in Total (IQR method)")
    o1, o2, o3 = st.columns(3)
    o1.metric("Lower boundary", round(lower_bound, 2))
    o2.metric("Upper boundary", round(upper_bound, 2))
    o3.metric("Number of outliers", len(outliers))
    st.dataframe(outliers[["Invoice ID", "Branch", "Product line", "Unit price", "Quantity", "Total"]])
    note(f"There are {len(outliers)} outliers, all on the high side. They are real big purchases "
         "(high price and high quantity), not errors, so we keep them in the analysis.")


# ===================================================
# TAB 2: DESCRIPTIVE STATISTICS AND VISUALS
# ===================================================
with tab2:
    st.subheader("Descriptive Statistics of Total Sales")

    c1, c2, c3 = st.columns(3)
    c1.metric("Mean", round(mean_value, 2))
    c2.metric("Median", round(median_value, 2))
    c3.metric("Mode", round(total.mode()[0], 2))

    c4, c5, c6 = st.columns(3)
    c4.metric("Range", round(total.max() - total.min(), 2))
    c5.metric("Variance", round(total.var(), 2))
    c6.metric("Standard Deviation", round(std_value, 2))

    c7, c8, c9, c10 = st.columns(4)
    c7.metric("Q1 (25th percentile)", round(q1, 2))
    c8.metric("Q3 (75th percentile)", round(q3, 2))
    c9.metric("90th percentile", round(total.quantile(0.90), 2))
    c10.metric("95th percentile", round(total.quantile(0.95), 2))

    note(f"The mean ({mean_value:.2f}) is bigger than the median ({median_value:.2f}), so sales are "
         f"right-skewed: a few very big purchases pull the mean up. The standard deviation ({std_value:.2f}) "
         f"is large, so transaction values are very spread out. The middle 50% of the sales are between "
         f"{q1:.2f} and {q3:.2f}, and only 5% of the transactions are above {total.quantile(0.95):.2f}.")

    st.subheader("Summary Table of All Numerical Variables")
    summary = pd.DataFrame({
        'Mean': df[numeric_cols].mean(),
        'Median': df[numeric_cols].median(),
        'Mode': df[numeric_cols].mode().iloc[0],
        'Std Dev': df[numeric_cols].std(),
        'Variance': df[numeric_cols].var(),
        'Min': df[numeric_cols].min(),
        'Q1': df[numeric_cols].quantile(0.25),
        'Q3': df[numeric_cols].quantile(0.75),
        'Max': df[numeric_cols].max(),
        'Range': df[numeric_cols].max() - df[numeric_cols].min(),
    }).round(2)
    st.dataframe(summary)

    # ----- Visualizations -----
    st.subheader("Visualizations")
    r1c1, r1c2 = st.columns(2)

    # 1. Histogram
    with r1c1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.histplot(total, kde=True, bins=25, color=BLUE, ax=ax)
        ax.axvline(mean_value, color=RED, linestyle='--', label=f"Mean: {mean_value:.2f}")
        ax.axvline(median_value, color=CYAN, linestyle='-', label=f"Median: {median_value:.2f}")
        ax.set_title("Histogram: Distribution of Total Sales")
        ax.set_xlabel("Total")
        ax.set_ylabel("Frequency")
        style_fig(fig, ax)
        legend_style(ax)
        show(fig)
        note("Most sales are small or medium and only a few are very big, so the distribution "
             "is right-skewed (the mean is to the right of the median).")

    # 2. Box plot
    with r1c2:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.boxplot(data=df, x='Total', y='Product line', hue='Product line', legend=False,
                    palette='cool', ax=ax)
        ax.set_title("Box Plot: Total Sales by Product Line")
        ax.set_xlabel("Total")
        ax.set_ylabel("")
        style_fig(fig, ax)
        show(fig)
        note("The dots on the right are the high-value outliers. All product lines have a "
             "similar spread and a similar median.")

    r2c1, r2c2 = st.columns(2)

    # 3. Bar chart
    with r2c1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.barplot(data=df, x='Branch', y='Total', hue='Customer type', errorbar=None,
                    palette=[CYAN, '#89CFF0'], ax=ax)
        ax.set_title("Bar Chart: Average Sales by Branch & Customer Type")
        ax.set_ylabel("Average Total")
        style_fig(fig, ax)
        legend_style(ax)
        show(fig)
        branch_sales = df.groupby("Branch")["Total"].mean()
        note(f"Branch {branch_sales.idxmax()} has the highest average ({branch_sales.max():.2f}) and "
             f"Branch {branch_sales.idxmin()} the lowest ({branch_sales.min():.2f}). Members spend "
             "slightly more than normal customers in most branches.")

    # 4. Scatter plot
    with r2c2:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(data=df, x='Quantity', y='Total', hue='Branch',
                        palette=[CYAN, ORANGE, RED], alpha=0.7, ax=ax)
        ax.set_title("Scatter Plot: Quantity vs Total")
        style_fig(fig, ax)
        legend_style(ax)
        show(fig)
        note("When Quantity goes up, Total goes up (positive relationship). The points form vertical "
             "lines because Quantity is a whole number from 1 to 10.")

    # 5. Heatmap
    st.write("**Correlation Heatmap**")
    corr_mat = df[['Unit price', 'Quantity', 'Total', 'Rating']].corr()
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(corr_mat, annot=True, cmap='PuBu', fmt=".2f", linewidths=0.5, ax=ax)
    ax.set_title("Correlation Matrix")
    fig.patch.set_facecolor('#0B1120')
    ax.tick_params(colors='#E2E8F0')
    ax.title.set_color(CYAN)
    ax.collections[0].colorbar.ax.tick_params(colors='#E2E8F0')
    show(fig)
    note(f"Total is related to Quantity ({corr_mat.loc['Quantity', 'Total']:.2f}) and to Unit price "
         f"({corr_mat.loc['Unit price', 'Total']:.2f}). Rating is almost not related to any variable "
         "(close to 0).")

    # ----- Group comparison -----
    st.subheader("Average Sales by Group")
    g1, g2, g3, g4 = st.columns(4)
    g1.write("**Product line**")
    g1.dataframe(df.groupby("Product line")["Total"].mean().round(2))
    g2.write("**Branch**")
    g2.dataframe(df.groupby("Branch")["Total"].mean().round(2))
    g3.write("**Customer type**")
    g3.dataframe(df.groupby("Customer type")["Total"].mean().round(2))
    g4.write("**Payment method**")
    g4.dataframe(df.groupby("Payment")["Total"].mean().round(2))

    product_sales = df.groupby("Product line")["Total"].mean()
    note(f"{product_sales.idxmax()} has the highest average sales ({product_sales.max():.2f}) and "
         f"{product_sales.idxmin()} the lowest ({product_sales.min():.2f}). The averages of all groups "
         "are close to each other. The hypothesis tests (Tab 4) check if these differences are real "
         "or just random.")


# ===================================================
# TAB 3: PROBABILITY
# ===================================================
with tab3:
    st.subheader("Basic, Complementary and Joint Probability")

    p_ewallet = (df["Payment"] == "Ewallet").mean()
    p_not_ewallet = 1 - p_ewallet
    p_female_ewallet = ((df["Gender"] == "Female") & (df["Payment"] == "Ewallet")).mean()

    p1, p2, p3 = st.columns(3)
    p1.metric("P(E-wallet)", f"{p_ewallet:.4f}")
    p2.metric("P(not E-wallet)", f"{p_not_ewallet:.4f}")
    p3.metric("P(Female and E-wallet)", f"{p_female_ewallet:.4f}")
    note(f"If we pick a customer at random, there is a {p_ewallet:.1%} chance that the customer pays with "
         f"E-wallet. The complement is 1 - {p_ewallet:.3f} = {p_not_ewallet:.3f}, so {p_not_ewallet:.1%} "
         f"pay with Cash or Credit card. The joint probability shows that {p_female_ewallet:.1%} of all "
         "transactions are made by a female customer who pays with E-wallet.")

    # ----- Conditional -----
    st.subheader("Conditional Probability: P(Product line | Member)")
    members = df[df["Customer type"] == "Member"]
    cond = members["Product line"].value_counts(normalize=True).sort_values()

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(cond.index, cond.values, color=BLUE)
    ax.set_title("Probability of each product line, given the customer is a Member")
    ax.set_xlabel("Probability")
    style_fig(fig, ax)
    show(fig)
    note(f"Among members, the most popular line is {cond.idxmax()} ({cond.max():.1%}) and the least popular "
         f"is {cond.idxmin()} ({cond.min():.1%}). The values are close, so members buy all product lines "
         "almost equally.")

    # ----- Binomial -----
    st.subheader("Binomial Distribution (10 random transactions)")
    p_300 = (total > 300).mean()
    trials = 10
    k_values = np.arange(0, trials + 1)
    pmf = stats.binom.pmf(k_values, trials, p_300)
    exactly_4 = stats.binom.pmf(4, trials, p_300)
    at_least_4 = 1 - stats.binom.cdf(3, trials, p_300)

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("P(Total > 300)", f"{p_300:.4f}")
    b2.metric("P(X = 4)", f"{exactly_4:.4f}")
    b3.metric("P(X >= 4)", f"{at_least_4:.4f}")
    b4.metric("Expected value", f"{trials * p_300:.2f}")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    bar_colors = [ORANGE if k == 4 else BLUE for k in k_values]
    ax.bar(k_values, pmf, color=bar_colors)
    ax.set_title("Binomial: number of transactions above 300 out of 10")
    ax.set_xlabel("Number of successes (X)")
    ax.set_ylabel("Probability")
    ax.set_xticks(k_values)
    style_fig(fig, ax)
    show(fig)
    note(f"Success = a transaction above 300 (p = {p_300:.3f}). If we pick 10 transactions at random, the "
         f"chance that exactly 4 are above 300 is {exactly_4:.1%} (orange bar), and the chance of at least 4 "
         f"is {at_least_4:.1%}. We expect {trials * p_300:.2f} such transactions out of 10, with variance "
         f"{trials * p_300 * (1 - p_300):.2f}.")

    # ----- Normal -----
    st.subheader("Normal Distribution of Sales")
    normal_prob = 1 - stats.norm.cdf(300, loc=mean_value, scale=std_value)
    w_stat, shapiro_p = stats.shapiro(total)

    nd1, nd2, nd3 = st.columns(3)
    nd1.metric("Normal model: P(Total > 300)", f"{normal_prob:.4f}")
    nd2.metric("Actual data: P(Total > 300)", f"{p_300:.4f}")
    nd3.metric("Shapiro-Wilk p-value", f"{shapiro_p:.2e}")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(total, bins=25, density=True, color=BLUE, alpha=0.6)
    x = np.linspace(total.min(), total.max(), 200)
    ax.plot(x, stats.norm.pdf(x, mean_value, std_value), color=RED, linewidth=2.5, label="Normal curve")
    ax.axvline(300, color=ORANGE, linestyle="--", linewidth=2, label="300")
    ax.set_title("Total Sales vs Normal Curve")
    ax.set_xlabel("Total")
    ax.set_ylabel("Density")
    style_fig(fig, ax)
    legend_style(ax)
    show(fig)
    note(f"The Normal model says {normal_prob:.1%} but the real data says {p_300:.1%}. The Shapiro-Wilk "
         "p-value is far smaller than 0.05, so Total is not normally distributed (it is right-skewed). "
         "The Normal distribution is only a rough approximation here.")

    # ----- Expected value and variance -----
    st.subheader("Expected Value and Variance of Quantity")
    prob_q = df["Quantity"].value_counts(normalize=True).sort_index()
    expected_q = (prob_q.index.values * prob_q.values).sum()
    variance_q = (((prob_q.index.values - expected_q) ** 2) * prob_q.values).sum()

    e1, e2 = st.columns(2)
    e1.metric("Expected Quantity E(X)", round(expected_q, 2))
    e2.metric("Variance of Quantity", round(variance_q, 2))
    note(f"E(X) = sum of x * P(x) = {expected_q:.2f}, so on average a customer buys about "
         f"{expected_q:.1f} items per transaction. The variance is {variance_q:.2f}, so the quantity "
         "changes a lot from one customer to another.")


# ===================================================
# TAB 4: HYPOTHESIS TESTING LAB
# ===================================================
with tab4:
    alpha = st.radio("Significance level (alpha)", [0.01, 0.05, 0.10], index=1, horizontal=True)


    def decision(p):
        """Show the p-value and the decision for the chosen alpha."""
        if p < alpha:
            st.success(f"p-value = {p:.4f} is smaller than alpha = {alpha}  ->  Reject H0 (significant)")
            return "Reject H0"
        else:
            st.warning(f"p-value = {p:.4f} is not smaller than alpha = {alpha}  ->  Fail to reject H0 (not significant)")
            return "Fail to reject H0"


    # ----- Population, sample and confidence interval -----
    st.subheader("Population, Sample and 95% Confidence Interval")
    st.write("**Population:** all 1000 transactions.  **Sample:** 100 transactions chosen randomly.")

    sample = df.sample(n=100, random_state=42)
    sample_mean = sample["Total"].mean()
    ci_lower, ci_upper = stats.t.interval(0.95, df=len(sample) - 1,
                                          loc=sample_mean, scale=stats.sem(sample["Total"]))

    s1, s2, s3 = st.columns(3)
    s1.metric("Sample mean", f"{sample_mean:.2f}")
    s2.metric("95% CI lower", f"{ci_lower:.2f}")
    s3.metric("95% CI upper", f"{ci_upper:.2f}")
    note(f"We are 95% confident that the true average transaction value is between {ci_lower:.2f} and "
         f"{ci_upper:.2f}. The interval is wide because the sample has only 100 transactions and the "
         "sales values are very spread out.")

    results = []   # used for the summary table at the end

    # ----- 1. One-sample t-test -----
    st.subheader("1. One-Sample T-Test: is the average Total different from 300?")
    st.write("H0: mean = 300   |   H1: mean is not 300")
    t_stat, p1 = stats.ttest_1samp(total, popmean=300)
    t1, t2 = st.columns(2)
    t1.metric("Sample mean", f"{mean_value:.2f}")
    t2.metric("T-statistic", f"{t_stat:.3f}")
    results.append(["One-sample t-test (vs 300)", round(p1, 4), decision(p1)])
    if p1 < alpha:
        note(f"The average transaction ({mean_value:.2f}) is significantly different from 300. The "
             "difference is small, but the sample is large (1000 transactions), so the test can detect it.")
    else:
        note("There is not enough evidence that the average transaction is different from 300.")

    # ----- 2. Independent t-test -----
    st.subheader("2. Independent T-Test: Male vs Female spending")
    st.write("H0: the averages are equal   |   H1: the averages are different (Welch's test)")
    male = df[df["Gender"] == "Male"]["Total"]
    female = df[df["Gender"] == "Female"]["Total"]
    t_stat, p2 = stats.ttest_ind(male, female, equal_var=False)
    m1, m2, m3 = st.columns(3)
    m1.metric("Male average", f"{male.mean():.2f}")
    m2.metric("Female average", f"{female.mean():.2f}")
    m3.metric("T-statistic", f"{t_stat:.3f}")
    results.append(["Independent t-test (gender)", round(p2, 4), decision(p2)])
    if p2 < alpha:
        note("There is a significant difference in spending between male and female customers.")
    else:
        note("There is no significant difference between male and female customers. The difference "
             "we see in the sample can be just random.")

    # ----- 3. ANOVA -----
    st.subheader("3. One-Way ANOVA: sales across the 3 branches")
    st.write("H0: all branch averages are equal   |   H1: at least one branch is different")
    branch_A = df[df["Branch"] == "A"]["Total"]
    branch_B = df[df["Branch"] == "B"]["Total"]
    branch_C = df[df["Branch"] == "C"]["Total"]
    f_stat, p3 = stats.f_oneway(branch_A, branch_B, branch_C)
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Branch A", f"{branch_A.mean():.2f}")
    a2.metric("Branch B", f"{branch_B.mean():.2f}")
    a3.metric("Branch C", f"{branch_C.mean():.2f}")
    a4.metric("F-statistic", f"{f_stat:.3f}")
    results.append(["One-way ANOVA (branches)", round(p3, 4), decision(p3)])
    if p3 < alpha:
        note("There is a significant difference in average sales between at least two branches.")
    else:
        note("There is no significant difference between the branches. The small differences can be "
             "just random.")

    # ----- 4. Chi-square -----
    st.subheader("4. Chi-Square Test: Customer type vs Payment method")
    st.write("H0: customer type and payment method are independent   |   H1: they are associated")
    table = pd.crosstab(df["Customer type"], df["Payment"])
    chi2, p4, dof, expected = stats.chi2_contingency(table)
    st.dataframe(table)
    c1, c2, c3 = st.columns(3)
    c1.metric("Chi-square", f"{chi2:.3f}")
    c2.metric("Degrees of freedom", dof)
    c3.metric("Smallest expected frequency", f"{expected.min():.1f}")
    results.append(["Chi-square (customer type x payment)", round(p4, 4), decision(p4)])
    if p4 < alpha:
        note("Customer type and payment method are significantly associated. All expected frequencies "
             "are above 5, so the test is valid.")
    else:
        note("There is no significant association between customer type and payment method. All expected "
             "frequencies are above 5, so the test is valid.")

    # ----- 5. Correlation -----
    st.subheader("5. Correlation: Quantity vs Total (Pearson and Spearman)")
    st.write("H0: there is no relationship   |   H1: there is a relationship")
    r, p5 = stats.pearsonr(df["Quantity"], total)
    rho, p6 = stats.spearmanr(df["Quantity"], total)
    cc1, cc2 = st.columns(2)
    cc1.metric("Pearson r", f"{r:.3f}")
    cc2.metric("Spearman rho", f"{rho:.3f}")
    results.append(["Pearson correlation", f"{p5:.2e}", decision(p5)])
    results.append(["Spearman correlation", f"{p6:.2e}", decision(p6)])
    if p5 < alpha and p6 < alpha:
        note("Both correlations are positive and significant: customers who buy more items have a higher "
             "total sale. Part of this relationship is built in, because Total is calculated from "
             "Quantity and Unit price.")
    else:
        note("At least one of the correlations is not significant.")

    # ----- Summary -----
    st.subheader("Summary of all tests")
    st.dataframe(pd.DataFrame(results, columns=["Test", "P-value", "Decision"]))
