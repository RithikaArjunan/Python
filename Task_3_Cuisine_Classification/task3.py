import pandas as pd
import numpy as np

df = pd.read_csv("Dataset.csv")

print("Dataset loaded successfully!")

print("\nDataset shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nCuisine column:")
print(df["Cuisines"].head(20))

print("\nNumber of unique cuisines:")
print(df["Cuisines"].nunique())

print("\nMost common cuisines:")
print(df["Cuisines"].value_counts().head(15))


df_model = df.copy()

df_model["Cuisines"] = df_model["Cuisines"].fillna("Unknown")

df_model = df_model.dropna(
    subset=[
        "Restaurant Name",
        "City",
        "Average Cost for two",
        "Price range"
    ]
)

print("\nAfter cleaning:")
print("Dataset shape:", df_model.shape)

print("\nMissing values in important columns:")
print(
    df_model[
        [
            "Restaurant Name",
            "City",
            "Cuisines",
            "Average Cost for two",
            "Price range"
        ]
    ].isnull().sum()
)


features = [
    "City",
    "Average Cost for two",
    "Price range",
    "Has Table booking",
    "Has Online delivery",
    "Votes"
]

X = df_model[features]
y = df_model["Cuisines"]

print("\nFeatures used for classification:")
print(features)

print("\nTarget variable:")
print("Cuisines")

print("\nNumber of samples:", len(X))
print("Number of cuisine classes:", y.nunique())

cuisine_counts = y.value_counts()

print("\nCuisine distribution:")
print(cuisine_counts.head(20))

common_cuisines = cuisine_counts[cuisine_counts >= 20].index

y = y.apply(
    lambda cuisine: cuisine if cuisine in common_cuisines else "Other"
)

print("\nCuisine classes after grouping rare cuisines:")
print(y.value_counts().head(20))

print("\nTotal cuisine classes:")
print(y.nunique())


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nData split completed!")

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

categorical_features = [
    "City",
    "Has Table booking",
    "Has Online delivery"
]

numerical_features = [
    "Average Cost for two",
    "Price range",
    "Votes"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)

X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

print("\nFeature encoding completed!")

print("Encoded training data shape:", X_train_encoded.shape)
print("Encoded testing data shape:", X_test_encoded.shape)


from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

print("\nRandom Forest Classifier created successfully!")


print("\nTraining the model...")

model.fit(X_train, y_train)

print("Model training completed successfully!")


y_pred = model.predict(X_test)

print("\nPredictions completed successfully!")


from sklearn.metrics import accuracy_score, precision_score, recall_score

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))


from sklearn.metrics import classification_report

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


results = pd.DataFrame({
    "Actual Cuisine": y_test.values,
    "Predicted Cuisine": y_pred
})

print("\nActual vs Predicted:")
print(results.head(20))


report = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

print("\nCuisine-wise Performance:")

print(
    report_df[
        ["precision", "recall", "f1-score", "support"]
    ].head(15)
)


sample_restaurant = pd.DataFrame({
    "City": ["New Delhi"],
    "Average Cost for two": [800],
    "Price range": [2],
    "Has Table booking": ["Yes"],
    "Has Online delivery": ["Yes"],
    "Votes": [100]
})

predicted_cuisine = model.predict(sample_restaurant)

print("\n" + "=" * 50)
print("SAMPLE CUISINE PREDICTION")
print("=" * 50)

print("Sample Restaurant:")
print(sample_restaurant)

print("\nPredicted Cuisine:")
print(predicted_cuisine[0])


print("\n" + "=" * 50)
print("FINAL SUMMARY")
print("=" * 50)

print("Model Used       : Random Forest Classifier")
print("Training Samples :", len(X_train))
print("Testing Samples  :", len(X_test))
print("Cuisine Classes  :", y.nunique())
print("Accuracy         :", round(accuracy, 4))
print("Precision        :", round(precision, 4))
print("Recall           :", round(recall, 4))

print("\nTask 3 Cuisine Classification completed successfully!")

