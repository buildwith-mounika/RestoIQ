
import pandas as pd
import numpy as np

# Load Bangalore dataset
bangalore = pd.read_csv("Bangalore_Restaurants.csv")

# Load Pune dataset
pune = pd.read_csv("Pune Restaurants.csv")

# Display basic information
print("\n========== BANGALORE DATASET ==========")
print("Shape:", bangalore.shape)
print("\nColumns:")
print(bangalore.columns.tolist())

print("\nFirst 5 Records:")
print(bangalore.head())

print("\n========== PUNE DATASET ==========")
print("Shape:", pune.shape)
print("\nColumns:")
print(pune.columns.tolist())

print("\nFirst 5 Records:")
print(pune.head())

print("\n========== PROJECT COMPLETED ==========")
