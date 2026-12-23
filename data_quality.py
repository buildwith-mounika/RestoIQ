
import pandas as pd
import numpy as np

# Load datasets
bangalore = pd.read_csv("Bangalore_Restaurants.csv")
pune = pd.read_csv("Pune Restaurants.csv")

datasets = {
    "Bangalore": bangalore,
    "Pune": pune
}

# Analyze each dataset
for city, df in datasets.items():

    print("\n" + "=" * 50)
    print(f"{city.upper()} DATA QUALITY REPORT")
    print("=" * 50)

    # Dataset information
    print("\n1. Dataset Shape:")
    print(df.shape)

    # Missing values
    print("\n2. Missing Values:")
    print(df.isnull().sum())

    # Duplicate records
    print("\n3. Duplicate Records:")
    print(df.duplicated().sum())

    # Data types
    print("\n4. Data Types:")
    print(df.dtypes)

    # Statistical summary
    print("\n5. Statistical Summary:")
    print(df.describe())

    # Unique restaurant names
    print("\n6. Unique Restaurants:")
    print(df["Restaurant_Name"].nunique())

    # Dining rating information
    print("\n7. Dining Rating:")
    print(df["Dining_Rating"].describe())

print("\nEDA DATA QUALITY CHECK COMPLETED!")
