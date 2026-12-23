
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score


# 1. Load Cleaned Dataset
df = pd.read_csv("cleaned_restaurants.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)


# 2. Separate Features and Target
X = df[
    [
        "City",
        "Category",
        "Locality",
        "Pricing_for_2",
        "Dining_Review_Count"
    ]
]

y = df["Dining_Rating"]


# 3. Identify Feature Types
categorical_features = [
    "City",
    "Category",
    "Locality"
]

numerical_features = [
    "Pricing_for_2",
    "Dining_Review_Count"
]


# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))


# 5. Create Model List
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=15,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
}


# 6. Train and Evaluate Models
results = []
trained_models = {}

for name, model in models.items():

    print("\nTraining:", name)

    # Create a fresh preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=10
                ),
                categorical_features
            ),
            (
                "num",
                StandardScaler(),
                numerical_features
            )
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    # Train Model
    pipeline.fit(X_train, y_train)

    # Predict Ratings
    predictions = pipeline.predict(X_test)

    # Calculate Performance
    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = pipeline

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))


# 7. Compare All Models
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(
    results_df.to_string(index=False)
)


# 8. Select Best Model
best_model_name = results_df.sort_values(
    by="R2 Score",
    ascending=False
).iloc[0]["Model"]

best_model = trained_models[best_model_name]


# 9. Save Best Model
joblib.dump(
    best_model,
    "best_restaurant_model.pkl"
)

print("\nBest Model:", best_model_name)

print("Best Model Saved Successfully!")

print("\n===================================")
print("MACHINE LEARNING TRAINING COMPLETED!")
print("===================================")
