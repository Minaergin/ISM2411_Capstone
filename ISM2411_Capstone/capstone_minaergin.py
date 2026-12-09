"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Mina Ergin
Date: December 2026

Business Questions:
    1. How do average loan interest rates differ across
       Healthcare, Construction, and Technology?

    2. Which of the three industries has the highest
       average profit rate on business loans?

    3. Is there a seasonal pattern in healthcare business
       loans, and which months generate the highest total profit?

AI Disclosure: ChatGPT was used for pandas and Matplotlib syntax,
code examples, debugging, data-cleaning guidance, visualization assistance. 
I selected the business questions, I got help with wording refinement.

"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD

DATA_FILE = "data/capstone_finance.csv"

df = pd.read_csv(DATA_FILE)

print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())


# 2. CLEAN

# Standardize column names for easier referencing
df.columns = df.columns.str.lower().str.replace(" ", "_")

print("\nStandardized columns:")
print(df.columns)

# Inspect categories for inconsistent spelling
print("\nIndustry categories:")
print(df["industry"].value_counts())

print("\nRegion categories:")
print(df["region"].value_counts())

print("\nLoan status categories:")
print(df["loan_status"].value_counts())

# Check for duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Inspect employee counts
print("\nLargest employee counts:")
print(df["employees"].nlargest(10))

# Inspect application date formats
print("\nApplication dates:")
print(df["application_date"].value_counts())

# Remove exact duplicate rows to prevent double-counting loans.
df = df.drop_duplicates()

print("\nShape after removing duplicates:")
print(df.shape)

# Standardize capitalization and spacing so identical industries are grouped together.
df["industry"] = df["industry"].str.strip().str.title()

# Correct industry spelling errors to prevent inaccurate industry comparisons.
df["industry"] = df["industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

print("\nCleaned industry categories:")
print(df["industry"].value_counts())

# Remove currency symbols and commas so financial values can be converted into numbers for calculations.
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False)
df["loan_amount"] = df["loan_amount"].astype(float)

df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False)
df["profit"] = df["profit"].astype(float)

print("\nCurrency columns:")
print(df[["loan_amount", "profit"]].head())

# Standardize date formats to allow consistent monthly and quarterly analysis.
df["application_date"] = pd.to_datetime(
    df["application_date"],
    format="mixed",
    errors="coerce"
)

print("\nMissing or invalid dates:")
print(df["application_date"].isnull().sum())

# Remove records with missing or invalid dates because they cannot be accurately assigned to an application month.
df = df.dropna(subset=["application_date"])

print("\nShape after handling missing dates:")
print(df.shape)

# Label missing regions as Unknown to retain loan records without assuming their locations.
df["region"] = df["region"].fillna("Unknown")

print("\nRegion categories after cleaning:")
print(df["region"].value_counts())

# Fill missing credit scores with the median to retain records and reduce the influence of extreme values.
df["credit_score"] = df["credit_score"].fillna(
    df["credit_score"].median()
)

# Remove records with 9999 employees because these appear to be unrealistic placeholder values that could distort statistics.
df = df[df["employees"] != 9999]

print("\nEmployee statistics after cleaning:")
print(df["employees"].describe())

# Inspect and retain negative profits because they represent recorded financial losses associated with defaulted loans.
print("\nNumber of loans with negative profit:")
print((df["profit"] < 0).sum())

print("\nNegative profits by loan status:")
print(df[df["profit"] < 0]["loan_status"].value_counts())

print("\nFinal clean shape:", df.shape)

print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nRemaining duplicates:")
print(df.duplicated().sum())

print("\nCleaned data types:")
print(df.dtypes)

print("\nCleaned descriptive statistics:")
print(df.describe())



# 3. DERIVED COLUMNS

df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter

print("\nDerived columns:")
print(df[["application_date", "month", "quarter"]].head())

# Check for invalid loan amounts before calculating profit rate
print("\nNonpositive loan amounts:")
print((df["loan_amount"] <= 0).sum())

# Calculate profit as a percentage of the original loan amount
df["profit_rate"] = (df["profit"] / df["loan_amount"]) * 100

print("\nProfit rates:")
print(df[["loan_amount", "profit", "profit_rate"]].head())

# 4. DESCRIPTIVE SUMMARY

print("\nDescriptive statistics:")
print(df.describe().to_string())

print("\nIndustry counts:")
print(df["industry"].value_counts())

print("\nLoan status counts:")
print(df["loan_status"].value_counts())

print("\nApplication date range:")
print(df["application_date"].min())
print(df["application_date"].max())

# 5. BUSINESS QUESTION 1

# How do average loan interest rates differ across
# Healthcare, Construction, and Technology?

selected_industries = df[df["industry"].isin([
    "Healthcare", "Construction", "Technology"
])]
average_interest = selected_industries.groupby(
    "industry"
)["interest_rate"].mean()

print("\nQuestion 1: Average interest rates by industry")
print(average_interest.round(2))

# Create a bar chart comparing average interest rates
plt.figure(figsize=(8, 5))

average_interest.plot(
    kind="bar",
    color=["steelblue", "seagreen", "mediumpurple"]
)

plt.title("Average Loan Interest Rate by Industry")
plt.xlabel("Industry")
plt.ylabel("Average Interest Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    "charts/question1_interest_rates.png",
    dpi=150,
    bbox_inches="tight"
)


# Finding: Looking at the data, the Construction industry has the highest
# average interest rate out of the three industries at 10.58%. Compared to 
# Technology and Healthcare industries, which respectively had
# 9.95% and 9.47% average interest rates. Healthcare sitting at the 
# lowest average interest rate out of the three. Throughout the 
# 2025 calendar year, the difference in percentage points between the highest
# and lowest average interest rates was 1.11. 


# 6. BUSINESS QUESTION 2

# Which of the three industries has the highest
# average profit rate on business loans?

average_profit_rate = selected_industries.groupby(
    "industry"
)["profit_rate"].mean()

print("\nQuestion 2: Average profit rate by industry")
print(average_profit_rate.round(2))

# Create bar chart
plt.figure(figsize=(8, 5))

average_profit_rate.plot(
    kind="bar",
    color=["steelblue", "seagreen", "mediumpurple"]
)

plt.title("Average Loan Profit Rate by Industry")
plt.xlabel("Industry")
plt.ylabel("Average Profit Rate (%)")
plt.xticks(rotation=0)
plt.axhline(0, color="black", linewidth=0.8)
plt.tight_layout()

plt.savefig(
    "charts/question2_profit_rates.png",
    dpi=150,
    bbox_inches="tight"
)


# Finding: In looking at the data set over the calendar year 
# of 2025, the Technology industry had the highest average 
# profit rate on business loans at 2.56%. The Healthcare and 
# Construction industries had average profit rates of 2.25% 
# and -2.14% respectively. The highest and the lowest average 
# profit rates had a difference of 4.70 percentage points. 
# Despite Construction having the highest average interest rate, 
# it had the lowest average profit rate. This suggests that
# a higher loan interest rate doesn't automatically mean a 
# higher profit rate.


# 7. BUSINESS QUESTION 3

# Is there a seasonal pattern in healthcare business
# loans, and which months have the highest total profit?

healthcare_loans = df[df["industry"] == "Healthcare"]

monthly_profit = healthcare_loans.groupby(
    "month"
)["profit"].sum()

monthly_loan_count = healthcare_loans.groupby(
    "month"
)["loan_id"].count()

print("\nQuestion 3: Healthcare profit by application month")
print(monthly_profit.round(2))

print("\nHealthcare loan count by month:")
print(monthly_loan_count)

plt.figure(figsize=(10, 5))

monthly_profit.plot(
    kind="line",
    marker="o",
    color="seagreen",
    linewidth=2
)

plt.title("Healthcare Loan Profit by Application Month (2025)")
plt.xlabel("Application Month")
plt.ylabel("Total Profit ($)")

plt.xticks(
    range(1, 13),
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
)

plt.axhline(0, color="black", linewidth=0.8)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "charts/question3_healthcare_profit.png",
    dpi=150,
    bbox_inches="tight"
)


# Finding: In looking at the data set over the calendar year of 2025,
# the three months with the highest total healthcare loan profit were 
# September, March and November respectively. At $323,030.39 September 
# coming in at highest total profit. Three months with negative total
# profit were August, January and December respectively. At -43,472.60, 
# August coming in at lowest total profit. The data suggests that the
# profitability of healthcare business loans does not remain consistent 
# throughout the year. There would need to be further analysis of data 
# over multiple years to determine if this is a seasonal pattern or one 
# unique to the 2025 calendar year.

# 8. SAVE CLEAN DATA

df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone complete.")
print("Clean data saved to data/clean_data.csv")
print("Final dataset shape:", df.shape)

plt.show()