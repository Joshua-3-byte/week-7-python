# Task 1: Load and Explore the Dataset
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Load Iris dataset from sklearn
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = iris.target
df["species"] = df["species"].map({0: "setosa", 1: "versicolor", 2: "virginica"})

# Display first few rows
print("First 5 rows:")
print(df.head())

# Explore structure
print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

# Clean dataset (none missing in iris, but handling anyway)
df = df.dropna()

# Task 2: Basic Data Analysis
print("\nSummary Statistics:")
print(df.describe())

# Grouping - mean values per species
grouped = df.groupby("species").mean()
print("\nMean values by species:")
print(grouped)

# Observations
print("\nObservations:")
print("- Setosa has the smallest petal length and width.")
print("- Virginica generally has the largest sepal and petal sizes.")
print("- Versicolor is in between setosa and virginica.")

# Task 3: Data Visualization

# 1. Line chart (using sepal length across samples as "time-like" index)
plt.figure(figsize=(8, 4))
plt.plot(df["sepal length (cm)"], label="Sepal Length")
plt.title("Line Chart of Sepal Length Across Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar chart - average petal length per species
plt.figure(figsize=(6, 4))
sns.barplot(x="species", y="petal length (cm)", data=df, ci=None)
plt.title("Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Petal Length (cm)")
plt.show()

# 3. Histogram of sepal width
plt.figure(figsize=(6, 4))
plt.hist(df["sepal width (cm)"], bins=15, color="skyblue", edgecolor="black")
plt.title("Distribution of Sepal Width")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter plot - Sepal length vs Petal length
plt.figure(figsize=(6, 4))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="Set1")
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
