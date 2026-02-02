# ==============================================================
# Exploratory Data Analysis of Simulated Customer Purchase Behavior
# ==============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Reproducibility
np.random.seed(42)

# ==============================================================
# STEP 1: Generate Synthetic Dataset (500+ Records)
# ==============================================================

num_records = 500

customer_ids = np.arange(1, num_records + 1)
ages = np.random.randint(18, 71, num_records)
time_spent = np.random.randint(1, 61, num_records)  # minutes
categories = np.random.choice(
    ["Electronics", "Clothing", "Books", "Home", "Sports"],
    size=num_records
)

# Create realistic purchase behavior (more time → higher spending)
purchase_amount = time_spent * np.random.uniform(2, 6, num_records) + np.random.normal(20, 10, num_records)
purchase_amount = np.clip(purchase_amount, 10, 500)

data = {
    "CustomerID": customer_ids,
    "Age": ages,
    "PurchaseAmount": purchase_amount,
    "ProductCategory": categories,
    "TimeSpentOnSite": time_spent
}

df = pd.DataFrame(data)

# ==============================================================
# STEP 2: Data Cleaning & Inspection
# ==============================================================

print("\nFirst 10 Rows:\n")
print(df.head(10))

print("\nDataFrame Info:\n")
df.info()

print("\nMissing Values:\n")
print(df.isnull().sum())

print("\nDuplicate Rows:\n")
print(df.duplicated().sum())

print("\nSummary Statistics (Age & PurchaseAmount):\n")
print(df[["Age", "PurchaseAmount"]].describe())

# ==============================================================
# STEP 3: Average Purchase Amount by Product Category
# ==============================================================

category_avg = df.groupby("ProductCategory")["PurchaseAmount"].mean()

print("\nAverage Purchase Amount by Product Category:\n")
print(category_avg)

# ==============================================================
# STEP 4: Visualizations
# ==============================================================

# Histogram of Age
plt.figure()
plt.hist(df["Age"], bins=20)
plt.title("Distribution of Customer Age")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# Scatter Plot: TimeSpentOnSite vs PurchaseAmount
plt.figure()
plt.scatter(df["TimeSpentOnSite"], df["PurchaseAmount"])
plt.title("Time Spent on Site vs Purchase Amount")
plt.xlabel("Time Spent on Site (minutes)")
plt.ylabel("Purchase Amount")
plt.show()

# ==============================================================
# STEP 5: Text-Based Summary
# ==============================================================

print("\nText-Based Analysis Summary:\n")
print(
    "The descriptive statistics show that customer ages are broadly distributed between 18 and 70 years. "
    "Purchase amounts exhibit moderate variability, with spending influenced by browsing duration. "
    "Category analysis reveals differences in average spending across product types. "
    "The scatter plot indicates a positive relationship between time spent on site and purchase amount, "
    "suggesting that increased engagement may lead to higher spending."
)