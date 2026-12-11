import pandas as pd
import numpy as np

df = pd.read_csv("Dataset.csv")

print("Shape of dataset:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nRating statistics:")
print(df["Aggregate rating"].describe())

print("\nRating counts:")
print(df["Aggregate rating"].value_counts().sort_index())


df_model = df.copy()

df_model = df_model[df_model["Aggregate rating"] > 0]

columns_to_drop = [
    "Restaurant ID",
    "Restaurant Name",
    "Address",
    "Locality Verbose",
    "Rating color",
    "Rating text"
]

df_model = df_model.drop(columns=columns_to_drop)

df_model["Cuisines"] = df_model["Cuisines"].fillna("Unknown")

print("\nCleaned dataset shape:")
print(df_model.shape)

print("\nRemaining missing values:")
print(df_model.isnull().sum())

print("\nCleaned columns:")
print(df_model.columns.tolist())


X = df_model.drop("Aggregate rating", axis=1)
y = df_model["Aggregate rating"]

print("\nFeatures (X):")
print(X.columns.tolist())

print("\nTarget (y):")
print(y.name)

print("\nX shape:", X.shape)
print("y shape:", y.shape)


numerical_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

print("\nNumerical features:")
print(numerical_features)

print("\nCategorical features:")
print(categorical_features)


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining data:")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nTesting data:")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ],
    remainder="passthrough"
)

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("\nPreprocessing completed!")

print("Original X_train shape:", X_train.shape)
print("Processed X_train shape:", X_train_processed.shape)

print("Original X_test shape:", X_test.shape)
print("Processed X_test shape:", X_test_processed.shape)


from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train_processed, y_train)

print("\nLinear Regression model trained successfully!")


y_pred = model.predict(X_test_processed)

print("\nFirst 10 actual ratings:")
print(y_test.head(10).values)

print("\nFirst 10 predicted ratings:")
print(y_pred[:10])


from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R-squared (R²):", r2)


from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_processed, y_train)

print("\nRandom Forest model trained successfully!")


rf_pred = rf_model.predict(X_test_processed)

print("\nFirst 10 Random Forest predictions:")
print(rf_pred[:10])


rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = np.sqrt(rf_mse)
rf_r2 = r2_score(y_test, rf_pred)

print("\nRandom Forest Evaluation:")
print("MSE:", rf_mse)
print("RMSE:", rf_rmse)
print("R²:", rf_r2)


results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MSE": [mse, rf_mse],
    "RMSE": [rmse, rf_rmse],
    "R2": [r2, rf_r2]
})

print("\nModel Comparison:")
print(results)


feature_names = preprocessor.get_feature_names_out()

importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features:")
print(feature_importance.head(15))


import matplotlib.pyplot as plt

top_features = feature_importance.head(15)

plt.figure(figsize=(10, 6))
plt.barh(top_features["Feature"], top_features["Importance"])
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 15 Features Influencing Restaurant Ratings")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 6))

plt.scatter(y_test, rf_pred, alpha=0.5)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.xlabel("Actual Rating")
plt.ylabel("Predicted Rating")
plt.title("Actual vs Predicted Restaurant Ratings")

plt.tight_layout()
plt.show()


print("\n" + "=" * 50)
print("TASK 1 - RESTAURANT RATING PREDICTION")
print("=" * 50)

print("\nDataset:")
print("Original dataset shape:", df.shape)
print("Cleaned dataset shape:", df_model.shape)

print("\nModel Performance:")
print(results)

print("\nBest model based on R²:")
if rf_r2 > r2:
    print("Random Forest")
else:
    print("Linear Regression")

print("\nTop 5 Important Features:")
print(feature_importance.head(5)[["Feature", "Importance"]])

print("\nTask 1 completed successfully!")

