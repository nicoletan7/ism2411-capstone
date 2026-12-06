import pandas as pd
import matplotlib.pyplot as plt

# 1. LOAD
df = pd.read_csv("data/capstone_finance.csv")

print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nDuplicate loan IDs:")
print(df["Loan ID"].duplicated().sum())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nLoan amount examples:")
print(df["Loan Amount"].head(10))

print("\nProfit examples:")
print(df["Profit"].head(10))

print("\nDate examples:")
print(df["Application Date"].head(10))

print("\nIndustry categories:")
print(df["Industry"].value_counts())

print("\nRegion categories:")
print(df["Region"].value_counts())

print("\nLoan status categories:")
print(df["Loan Status"].value_counts())

print("\nLargest employee counts:")
print(df["Employees"].nlargest(10))

# 2. CLEAN

# Remove duplicate rows
df = df.drop_duplicates().copy()

# Standardize industry names
df["Industry"] = df["Industry"].str.strip().str.title()

# Correct spelling errors
df["Industry"] = df["Industry"].replace({
    "Resturants": "Restaurants",
    "Constrction": "Construction"
})

# Convert currency strings to numbers
df["Loan Amount"] = pd.to_numeric(
    df["Loan Amount"].str.replace(r"[$,]", "", regex=True),
    errors="coerce"
)

df["Profit"] = pd.to_numeric(
    df["Profit"].str.replace(r"[$,]", "", regex=True),
    errors="coerce"
)

# Convert application dates
df["Application Date"] = pd.to_datetime(
    df["Application Date"], format="mixed", errors="coerce"
)

# Check cleaning results
print("\nCleaned dataset shape:")
print(df.shape)

print("\nCleaned industries:")
print(df["Industry"].value_counts())

print("\nUpdated data types:")
print(df.dtypes)

print("\nRemaining missing values:")
print(df.isnull().sum())

# Label missing regions as Unknown
df["Region"] = df["Region"].fillna("Unknown")

# Treat suspicious employee counts as missing
df["Employees"] = df["Employees"].replace(9999, float("nan"))

# Final cleaning checks
print("\nFinal dataset shape:")
print(df.shape)

print("\nFinal missing values:")
print(df.isnull().sum())

print("\nFinal numerical summary:")
print(df.describe())

# 3. ANALYSIS

# Question 1: Which small-business industry generates the highest average profit per loan?

average_profit = df.groupby("Industry")["Profit"].mean()
average_profit = average_profit.sort_values(ascending=False)

print("\nAverage profit by industry:")
print(average_profit.round(2))

# Create a bar chart for average profit by industry
average_profit.plot(kind="bar", figsize=(10, 6))

plt.title("Average Profit per Loan by Industry")
plt.xlabel("Industry")
plt.ylabel("Average Profit ($)")
plt.xticks(rotation=45, ha="right")
plt.axhline(0, color="black")
plt.tight_layout()
plt.savefig("average_profit_by_industry.png")
plt.close()

# Question 2: Which Florida region has the highest rate of loan defaults?

# Exclude loans with unknown regions
regional_df = df[df["Region"] != "Unknown"].copy()

# Identify defaulted loans
regional_df["Default"] = regional_df["Loan Status"] == "Default"

# Calculate default rate by region
default_rate = regional_df.groupby("Region")["Default"].mean() * 100
default_rate = default_rate.sort_values(ascending=False)

print("\nLoan default rate by region (%):")
print(default_rate.round(2))

# Create a bar chart for loan default rates
default_rate.plot(kind="bar", figsize=(10, 6))

plt.title("Loan Default Rate by Region")
plt.xlabel("Region")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("default_rate_by_region.png")
plt.close()

# Question 3: How do average small business loan interest rates vary across Florida regions?

# Calculate average interest rates by region
average_interest = regional_df.groupby("Region")["Interest Rate"].mean()
average_interest = average_interest.sort_values(ascending=False)

print("\nAverage interest rate by region (%):")
print(average_interest.round(2))

# Create a bar chart for average interest rates
average_interest.plot(kind="bar", figsize=(10, 6))

plt.title("Average Loan Interest Rate by Region")
plt.xlabel("Region")
plt.ylabel("Average Interest Rate (%)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("average_interest_by_region.png")
plt.close()