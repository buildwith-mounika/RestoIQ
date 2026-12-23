
import pandas as pd
import numpy as np

# Load original datasets
bangalore = pd.read_csv("Bangalore_Restaurants.csv")
pune = pd.read_csv("Pune Restaurants.csv")

# Add city information
bangalore["City"] = "Bangalore"
pune["City"] = "Pune"

# Combine datasets
df = pd.concat([bangalore, pune], ignore_index=True)

print("Original Combined Dataset:", df.shape)

# Step 1: Remove duplicate records
before = len(df)
df = df.drop_duplicates()
print("\nDuplicates Removed:", before - len(df))

# Step 2: Convert numerical columns
numeric_columns = [
    "Pricing_for_2",
    "Dining_Rating",
    "Dining_Review_Count"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Step 3: Remove records with missing target
df = df.dropna(subset=["Dining_Rating"])

# Step 4: Remove invalid rating values
df = df[df["Dining_Rating"].between(1, 5)]

# Step 5: Handle missing review counts
df["Dining_Review_Count"] = df[
    "Dining_Review_Count"
].fillna(df["Dining_Review_Count"].median())

# Step 6: Handle missing categorical values
df["Category"] = df["Category"].fillna("Unknown")
df["Locality"] = df["Locality"].fillna("Unknown")

# Step 7: Select useful features
df = df[
    [
        "Restaurant_Name",
        "City",
        "Category",
        "Locality",
        "Pricing_for_2",
        "Dining_Review_Count",
        "Dining_Rating"
    ]
]

# Step 8: Save cleaned dataset
df.to_csv("cleaned_restaurants.csv", index=False)

# Final report
print("\n========== CLEANING REPORT ==========")
print("Final Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())

print("\nCity-wise Restaurant Count:")
print(df["City"].value_counts())

print("\nAverage Dining Rating:")
print(df.groupby("City")["Dining_Rating"].mean())

print("\nCleaned Dataset Preview:")
print(df.head())

print("\nCLEANING COMPLETED SUCCESSFULLY!")
