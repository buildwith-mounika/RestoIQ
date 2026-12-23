
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load datasets
bangalore = pd.read_csv("Bangalore_Restaurants.csv")
pune = pd.read_csv("Pune Restaurants.csv")

sns.set_theme(style="whitegrid")

# 1. Dining Rating Distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    bangalore["Dining_Rating"].dropna(),
    bins=15,
    color="blue",
    label="Bangalore",
    alpha=0.5
)

sns.histplot(
    pune["Dining_Rating"].dropna(),
    bins=15,
    color="orange",
    label="Pune",
    alpha=0.5
)

plt.title("Restaurant Dining Rating Distribution")
plt.xlabel("Dining Rating")
plt.ylabel("Number of Restaurants")
plt.legend()
plt.show()


# 2. Restaurant Price Distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    bangalore["Pricing_for_2"],
    bins=30,
    color="blue",
    label="Bangalore",
    alpha=0.5
)

sns.histplot(
    pune["Pricing_for_2"],
    bins=30,
    color="orange",
    label="Pune",
    alpha=0.5
)

plt.title("Restaurant Price Distribution")
plt.xlabel("Price for Two (INR)")
plt.ylabel("Number of Restaurants")
plt.legend()
plt.show()


# 3. Top 10 Restaurant Categories
plt.figure(figsize=(10, 6))

top_categories = bangalore["Category"].value_counts().head(10)

sns.barplot(
    x=top_categories.values,
    y=top_categories.index
)

plt.title("Top 10 Restaurant Categories - Bangalore")
plt.xlabel("Number of Restaurants")
plt.ylabel("Category")
plt.tight_layout()
plt.show()


# 4. City Rating Comparison
city_ratings = pd.DataFrame({
    "City": ["Bangalore", "Pune"],
    "Average Rating": [
        bangalore["Dining_Rating"].mean(),
        pune["Dining_Rating"].mean()
    ]
})

plt.figure(figsize=(7, 5))

sns.barplot(
    data=city_ratings,
    x="City",
    y="Average Rating"
)

plt.title("Average Restaurant Rating Comparison")
plt.ylim(0, 5)
plt.show()


# 5. Investigate Suspicious Bangalore Coordinates
suspicious = bangalore[
    (bangalore["Latitude"] < 12) |
    (bangalore["Latitude"] > 14) |
    (bangalore["Longitude"] < 76) |
    (bangalore["Longitude"] > 79)
]

print("\nSuspicious Bangalore Coordinate Records:")
print(suspicious[
    ["Restaurant_Name", "Latitude", "Longitude"]
].to_string(index=False))

print("\nTotal suspicious coordinate records:", len(suspicious))

print("\nDATA VISUALIZATION COMPLETED!")
