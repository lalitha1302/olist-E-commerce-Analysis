import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm

print("=" * 60)
print("E-COMMERCE CUSTOMER SPENDING ANALYSIS")
print("=" * 60)

# --------------------------------------------------
# 1. LOAD DATASETS
# --------------------------------------------------

print("\nLoading datasets...")

customers = pd.read_csv(
    "dataset/olist_customers_dataset.csv"
)

orders = pd.read_csv(
    "dataset/olist_orders_dataset.csv"
)

payments = pd.read_csv(
    "dataset/olist_order_payments_dataset.csv"
)

print("Datasets loaded successfully!")

# --------------------------------------------------
# 2. MERGE DATASETS
# --------------------------------------------------

print("\nMerging datasets...")

df = pd.merge(
    orders,
    payments,
    on="order_id"
)

df = pd.merge(
    df,
    customers,
    on="customer_id"
)

print("Merged Dataset Shape:")
print(df.shape)

# --------------------------------------------------
# 3. CREATE CUSTOMER SPENDING DATASET
# --------------------------------------------------

print("\nCreating customer spending metrics...")

customer_spending = df.groupby(
    "customer_unique_id"
).agg(
    total_spending=("payment_value", "sum"),
    total_orders=("order_id", "count")
).reset_index()

# Average Order Value

customer_spending["avg_order_value"] = (
    customer_spending["total_spending"]
    /
    customer_spending["total_orders"]
)

print("\nTop 5 Customers")

print(
    customer_spending.head()
)

# --------------------------------------------------
# 4. BASIC STATISTICS
# --------------------------------------------------

print("\nSummary Statistics")

print(
    customer_spending.describe()
)

# --------------------------------------------------
# 5. CORRELATION HEATMAP
# --------------------------------------------------

print("\nGenerating Correlation Heatmap...")

plt.figure(figsize=(8, 6))

sns.heatmap(
    customer_spending.corr(
        numeric_only=True
    ),
    annot=True,
    cmap="Blues"
)

plt.title(
    "Customer Spending Correlation Heatmap"
)

plt.tight_layout()

plt.savefig(
    "correlation_heatmap.png"
)

plt.show()

print(
    "Saved: correlation_heatmap.png"
)

# --------------------------------------------------
# 6. MULTIPLE LINEAR REGRESSION
# --------------------------------------------------

print("\nBuilding Multiple Linear Regression Model...")

X = customer_spending[
    [
        "total_orders",
        "avg_order_value"
    ]
]

y = customer_spending[
    "total_spending"
]

X = sm.add_constant(X)

model = sm.OLS(
    y,
    X
).fit()

print("\nMODEL SUMMARY")

print(
    model.summary()
)

# --------------------------------------------------
# 7. PREDICTIONS
# --------------------------------------------------

customer_spending[
    "predicted_spending"
] = model.predict(X)

print("\nPredictions Generated Successfully!")

# --------------------------------------------------
# 8. ACTUAL VS PREDICTED PLOT
# --------------------------------------------------

print(
    "\nGenerating Actual vs Predicted Plot..."
)

plt.figure(figsize=(8, 6))

plt.scatter(
    customer_spending["total_spending"],
    customer_spending["predicted_spending"],
    alpha=0.5
)

plt.xlabel("Actual Spending")
plt.ylabel("Predicted Spending")

plt.title(
    "Actual vs Predicted Spending"
)

plt.tight_layout()

plt.savefig(
    "actual_vs_predicted.png"
)

plt.show()

print(
    "Saved: actual_vs_predicted.png"
)

# --------------------------------------------------
# 9. TOP CUSTOMERS
# --------------------------------------------------

top_customers = customer_spending.sort_values(
    by="total_spending",
    ascending=False
).head(10)

plt.figure(figsize=(10, 6))

sns.barplot(
    data=top_customers,
    x="total_spending",
    y="customer_unique_id"
)

plt.title(
    "Top 10 Customers by Spending"
)

plt.xlabel(
    "Total Spending"
)

plt.ylabel(
    "Customer ID"
)

plt.tight_layout()

plt.savefig(
    "top_customers.png"
)

plt.show()

print(
    "Saved: top_customers.png"
)

# --------------------------------------------------
# 10. SAVE OUTPUT FOR POWER BI
# --------------------------------------------------

customer_spending.to_csv(
    "customer_analysis.csv",
    index=False
)

print(
    "\nSaved: customer_analysis.csv"
)

# --------------------------------------------------
# 11. MODEL PERFORMANCE
# --------------------------------------------------

print("\nModel Performance")

print(
    f"R-Squared: {model.rsquared:.4f}"
)

print(
    f"Adjusted R-Squared: {model.rsquared_adj:.4f}"
)

print("\nProject completed successfully!")

print(
    "\nFiles Generated:"
)

print(
    "1. correlation_heatmap.png"
)

print(
    "2. actual_vs_predicted.png"
)

print(
    "3. top_customers.png"
)

print(
    "4. customer_analysis.csv"
)