import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Load dataset
df = pd.read_csv("data/creditcard.csv")

# Display first five rows
print("\nFirst five rows:")
print(df.head())

# Dataset shape
print("\nDataset shape:")
print(df.shape)

# Dataset information
print("\nDataset information:")
df.info()

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

print("\nTotal missing values:")
print(df.isnull().sum().sum())

# Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Statistical summary
print("\nStatistical summary:")
print(df.describe())

# Class distribution
print("\nClass distribution:")
print(df["Class"].value_counts())

# Class percentages
print("\nClass percentages:")
print(df["Class"].value_counts(normalize=True) * 100)

# Graph 1: Class distribution
plt.figure(figsize=(8, 5))
ax = sns.countplot(x="Class", data=df)
ax.bar_label(ax.containers[0])
plt.title("Credit Card Fraud Distribution")
plt.xlabel("Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Number of Transactions")
plt.tight_layout()
plt.savefig("reports/class_distribution.png", dpi=150)
plt.close()

# Graph 2: Transaction amount distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["Amount"], bins=50)
plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("reports/amount_distribution.png", dpi=150)
plt.close()

# Graph 3: Correlation heatmap
plt.figure(figsize=(15, 10))
sns.heatmap(df.corr(), cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("reports/correlation_heatmap.png", dpi=150)
plt.close()

# Graph 4: Fraud and normal transaction amounts
plt.figure(figsize=(8, 5))
sns.boxplot(x="Class", y="Amount", data=df)
plt.title("Transaction Amount by Class")
plt.yscale("symlog")
plt.tight_layout()
plt.savefig("reports/amount_by_class.png", dpi=150)
plt.close()

# Save statistical summary
df.describe().to_csv("reports/statistical_summary.csv")

print("\nEDA completed successfully!")
print("All graphs saved in the reports folder.")
