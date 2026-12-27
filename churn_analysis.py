
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset.csv")

# Data cleaning
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

df = df.dropna(subset=["TotalCharges"])

# Save cleaned dataset
df.to_csv("cleaned_data.csv", index=False)

# Basic analysis
print("CUSTOMER CHURN ANALYSIS")
print("-----------------------")

print("Total Customers:", len(df))

print("\nChurn Distribution:")
print(df["Churn"].value_counts())

print("\nAverage Monthly Charges:")
print(df.groupby("Churn")["MonthlyCharges"].mean())

# Churn visualization
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.savefig("churn_distribution.png")
plt.close()

# Contract analysis
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Churn by Contract Type")
plt.tight_layout()
plt.savefig("contract_churn.png")
plt.close()

print("\nAnalysis Completed Successfully!")
