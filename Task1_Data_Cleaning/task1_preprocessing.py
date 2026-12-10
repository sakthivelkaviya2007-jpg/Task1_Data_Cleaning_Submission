import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# 1. Load and explore the dataset
df = pd.read_csv("titanic_sample.csv")
print("\nFIRST FIVE ROWS\n", df.head())
print("\nDATA TYPES\n", df.dtypes)
print("\nMISSING VALUES BEFORE CLEANING\n", df.isnull().sum())

# 2. Handle missing values: median for numbers, mode for categories
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].fillna(df[col].mode()[0])
print("\nMISSING VALUES AFTER CLEANING\n", df.isnull().sum())

# 3. Encode categorical columns using one-hot encoding
encoded = pd.get_dummies(df, columns=["Sex", "Pclass", "Embarked"], dtype=int)

# 4. Normalize and standardize numerical columns
num_cols = ["Age", "Fare", "SibSp"]
encoded[[c+"_normalized" for c in num_cols]] = MinMaxScaler().fit_transform(encoded[num_cols])
encoded[[c+"_standardized" for c in num_cols]] = StandardScaler().fit_transform(encoded[num_cols])

# 5. Visualize outliers and remove them using IQR
os.makedirs("outputs", exist_ok=True)
plt.figure(figsize=(8,4))
sns.boxplot(x=df["Fare"])
plt.title("Fare Outliers Before Removal")
plt.savefig("outputs/boxplot_before.png")
plt.close()

q1, q3 = df["Fare"].quantile([0.25, 0.75])
iqr = q3-q1
lower, upper = q1-1.5*iqr, q3+1.5*iqr
cleaned = df[(df["Fare"] >= lower) & (df["Fare"] <= upper)]

plt.figure(figsize=(8,4))
sns.boxplot(x=cleaned["Fare"])
plt.title("Fare After Outlier Removal")
plt.savefig("outputs/boxplot_after.png")
plt.close()

cleaned.to_csv("outputs/cleaned_titanic.csv", index=False)
encoded.to_csv("outputs/encoded_scaled_titanic.csv", index=False)
print("\nRows before outlier removal:", len(df))
print("Rows after outlier removal:", len(cleaned))
print("\nTASK COMPLETED. Check the outputs folder.")
