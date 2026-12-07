"""
ISM2411 Capstone - Accounts Payable Ledger Analysis
Author: Aiden Martinez
Date: 12/04/2026

Business Questions:
1. Which months have the highest spending amount, and how do they compare to the monthly average?
2. How do different payment terms affect late payments, and which vendors have the highest number of late
payments?
3. Which expense category accounts for the largest percentage of expenses, and how does this compare to the
overall spending?

AI Disclosure: ChatGPT was used to assist with GitHub
and VS Code setup, Python syntax, data cleaning code,
and troubleshooting errors.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#1 LOAD
DATA_FILE = "data/capstone_accounting.csv"
df = pd.read_csv(DATA_FILE)

print("Raw Shape:", df.shape)
print(df.head())
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDescriptive statistics:")
print(df.describe())

print("\nDuplicate rows:")
print(df.duplicated().sum())

# Data quality issues observed:
# 29 missing invoice dates
# 103 missing departments
# 96 missing days to pay
# 40 duplicate rows
# Days to pay has an impossible value of 9999
# Invoice dates are stored as text
# Invoice amounts are stored as text

print("\nExpense categories:")
print(df['Expense Category'].value_counts())

print("\nPayment terms:")
print(df['Payment Terms'].value_counts())

# 2 CLEAN

# Standardize column names to make them easier to use
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicate invoices  to avoid double counting
df = df.drop_duplicates()

print("\nShape after removing duplicates:")
print(df.shape)

# Convert invoice dates into a consistent date format
df["invoice_date"] = pd.to_datetime(df["invoice_date"], format="mixed", errors="coerce")

# Remove dollar signs and commas so amounts can be calculated
df["amount"] = df["amount"].str.replace("$", "", regex=False)
df["amount"] = df["amount"].str.replace(",", "", regex=False)
df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

print("\nMissing values after conversions:")
print(df.isnull().sum())

print("\nAmount statistics:")
print(df["amount"].describe())

# Remove invoices with missing or invalid dates
df = df.dropna(subset=["invoice_date"])

# Label missing departments as "Unknown"
df["department"] = df["department"].fillna("Unknown")

# Remove impossible payment durations
df = df[df["days_to_pay"] != 9999]

# Check remaining missing values
print("\nRemaining missing values:")
print(df.isnull().sum())

print("\nClean shape:")
print(df.shape)

# Standardize expense category names
df["expense_category"] = df["expense_category"].str.strip().str.title()

df["expense_category"] = df["expense_category"].replace({
    "Sofware": "Software",
    "Office Suplies": "Office Supplies"
})

# Inspect categories for remaining spelling errors
print("\nExpense categories after cleaning:")
print(df["expense_category"].value_counts())

# Correct mispelled expense categories to avoid separate groups
df["expense_category"] = df["expense_category"].str.replace({
    "Office Supplies": "Office Supplies",
    "Software": "Software",
})

print("\nFinal expense categories:")
print(df["expense_category"].value_counts())

# Keep negative amounts because they can represent vendor credits
print("\nNumber of negative invoices:")
print((df["amount"] < 0).sum())

# Keep missing payment durations instead of estimating them
# Exclude missing durations when analyzing payment performance
print("\nMissing payment durations:")
print(df["days_to_pay"].isna().sum())

print("\nFinal cleaned dataset shape:")
print(df.shape)

print("\nCleaned descriptive statistics:")
print(df.describe())

# 3. DERIVED COLUMNS

# Extract the month and quarter from each invoice date
df["month"] = df["invoice_date"].dt.month
df["quarter"] = df["invoice_date"].dt.quarter

# Convert payment terms into a number of days
df["terms_days"] = df["payment_terms"].str.extract(r'(\d+)').astype(float)

# Calculate how many days past the payment deadline
df["days_late"] = df["days_to_pay"] - df["terms_days"]

print("\nDerived columns:")
print(df[["month", "quarter", "terms_days", "days_late"]].head())

# DESCRIPTIVE SUMMARY

print("\nDescriptive statistics:")
print(df.describe())

print("\nTotal net invoice amount:")
print(df["amount"].sum())

print("\nAverage invoice amount:")
print(df["amount"].mean())

print("\nAverage days to pay:")
print(df["days_to_pay"].mean())

print("\nInvoice count by department:")
print(df["department"].value_counts())

print("\nInvoice count by expense category:")
print(df["expense_category"].value_counts())

# Explain that I cleaned the data before analyzing it.
# Removed 40 duplicate invoices.
# Removed 42 missing or invalid dates.
# Removed 3 impossible payment durations.
# Corrected misspelled expense categories.
# Converted dollar amounts into numerical values.
# Ended with 4,915 rows of cleaned data.

# 5. BUSINESS QUESTION 1: Which months have the highest spending amount, and how do they compare to the monthly average?

df["year_month"] = df["invoice_date"].dt.to_period("M")

monthly_spending = df.groupby("year_month")["amount"].sum()

monthly_average = monthly_spending.mean()

print("\nMonthly spending:")
print(monthly_spending)

print("\nAverage monthly spending:")
print(monthly_average)

print("\nHighest spending months:")
print(monthly_spending.sort_values(ascending=False).head(3))

# Calculate percentage difference from the monthly average
percent_difference = (
    (monthly_spending - monthly_average) / monthly_average
) * 100

print("\nPercentage difference from monthly average:")
print(percent_difference.round(2))

# Create a monthly spending line chart
plt.figure(figsize=(10, 5))

plt.plot(
    monthly_spending.index.astype(str),
    monthly_spending.values,
    marker="o",
    color="navy"
)

plt.axhline(
    monthly_average,
    color="red",
    linestyle="--",
    label="Monthly Average"
)

plt.title("Monthly Spending in 2025")
plt.xlabel("Month")
plt.ylabel("Total Spending ($)")
plt.xticks(rotation=45)
plt.ticklabel_format(style="plain", axis="y")
plt.legend()
plt.tight_layout()

plt.savefig("charts/monthly_spending.png", dpi=150)
plt.show()

# Finding:
# The two months with the highest spending were January and December.
# Spending in these months was 71.36% and 46.27% above the
# monthly average of $1,650,303.02. Based on the actual average spending amount the company spent $2,828,000.00 
# in January and $2,412,000.00 in December. The lowest spending month was February, which was 50.91% below 
# the monthly average at $810,000.00.

# This shows that company spending is not evenly distributed throughout the year, and that certain months have 
# significantly higher expenses than others. This information could help the accounting department plan for 
# cash flow and budget allocation, especially during peak spending months.


# BUSINESS QUESTION 2: How do different payment terms affect late payments, and which vendors have the highest number of late payments?

# Exclude invoices with missing payment durations
payment_data = df.dropna(subset=["days_to_pay"]).copy()

# Identify late payments
payment_data["late_payment"] = payment_data["days_late"] > 0

# Calculate late payment percentages by payment term
late_by_terms = payment_data.groupby("payment_terms")["late_payment"].mean() * 100

print("\nLate payment percentages by payment term:")
print(late_by_terms.round(2))

# Count late payments by vendor
late_by_vendor = payment_data.groupby("vendor")["late_payment"].sum()

print("\nTop 5 vendors with the most late payments:")
print(late_by_vendor.sort_values(ascending=False).head(5))

# Create late payment charts
top_vendors = late_by_vendor.sort_values(
    ascending=False
).head(5)

fig, ax = plt.subplots(1, 2, figsize=(14, 6))

late_by_terms.plot(
    kind="bar", ax=ax[0], color="navy"
)

ax[0].set_title("Late Payment Rate by Payment Terms")
ax[0].set_xlabel("Payment Terms")
ax[0].set_ylabel("Late Payments (%)")
ax[0].tick_params(axis="x", rotation=0)

top_vendors.sort_values().plot(
    kind="barh", ax=ax[1], color="darkred"
)

ax[1].set_title("Top 5 Vendors with Late Payments")
ax[1].set_xlabel("Number of Late Payments")
ax[1].set_ylabel("Vendor")

plt.tight_layout()
plt.savefig("charts/late_payments.png", dpi=150,
            bbox_inches="tight")

print("Late payment chart saved successfully.")

plt.show()

# Finding:
# The payment term with the highest late payment rate
# was Net 15 at 50.66%, compared to 28.07% for Net 30 and
# 25.81% for Net 60.
# The vendor with the most late payments was Suncoast Travel Group,
# with a total of 292 late payments.

# Interpretation:
# These results show that longer payment terms tend to have lower late payment rates.
# This information could help the accounting department to negotiate better payment terms with vendors and to 
# identify vendors that may require closer monitoring for late payments.


# BUSINESS QUESTION 3: Which expense category accounts for the largest percentage of expenses, and how does this compare to the overall spending?

# Calculate total net spending by expense category
category_spending = df.groupby("expense_category")["amount"].sum()
category_spending = category_spending.sort_values(ascending=False)

# Calculate overall spending
total_spending = df["amount"].sum()

# Calculate each category's percentage of overall spending
category_percentages = (category_spending / total_spending) * 100

print("\nSpending by expense category:")
print(category_spending.round(2))

print("\nTotal overall spending:")
print(round(total_spending, 2))

print("\nPercentage of spending by category:")
print(category_percentages.round(2))

# Create a horizontal bar chart of expense percentages
plt.figure(figsize=(10, 6))

category_percentages.sort_values().plot(
    kind="barh", color="navy"
)

plt.title("Percentage of Total Spending by Expense Category")
plt.xlabel("Percentage of Overall Spending (%)")
plt.ylabel("Expense Category")
plt.tight_layout()

plt.savefig("charts/expense_categories.png", dpi=150,
            bbox_inches="tight")
plt.show()

# Finding:
# The expense category with the highest spending was Software,
# accounting for 30.20% of the company's overall spending.
# The company spent $5,980,639.58 on this category out of a total
# of $19,803,636.18.

# Interpretation:
# These results show that software is this company's largest expense category.
# This information could help the accounting department pay closer attention to how they strategize in 
# investing in this category in order to save more in the long run.


# 8. SAVE CLEAN DATA

df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone complete.")
print("Clean data saved to data/clean_data.csv")