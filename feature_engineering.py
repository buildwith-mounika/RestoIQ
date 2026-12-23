
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# Load cleaned dataset
df = pd.read_csv("cleaned_restaurants.csv")

print("Dataset Shape:", df.shape)

# Select input features
X = df[
    [
        "City",
        "Category",
        "Locality",
        "Pricing_for_2",
        "Dining_Review_Count"
    ]
]

# Select target variable
y = df["Dining_Rating"]

# Identify categorical and numerical columns
categorical_features = [
    "City",
    "Category",
    "Locality"
]

numerical_features = [
    "Pricing_for_2",
    "Dining_Review_Count"
]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            StandardScaler(),
            numerical_features
        )
    ]
)

# Fit only on training data
X_train_encoded = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_encoded = preprocessor.transform(X_test)

# Display results
print("\n========== FEATURE ENGINEERING REPORT ==========")

print("Training Records:", X_train.shape[0])
print("Testing Records:", X_test.shape[0])

print("Original Features:", X.shape[1])
print("Encoded Features:", X_train_encoded.shape[1])

print("Training Data Shape:", X_train_encoded.shape)
print("Testing Data Shape:", X_test_encoded.shape)

print("\nTarget Variable: Dining_Rating")

print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
