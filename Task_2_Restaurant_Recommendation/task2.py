import pandas as pd
import numpy as np

df = pd.read_csv("Dataset.csv")

print("Dataset loaded successfully!")

print("\nDataset shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nImportant columns:")
print(df[
    [
        "Restaurant Name",
        "City",
        "Cuisines",
        "Average Cost for two",
        "Price range",
        "Aggregate rating"
    ]
].head(10))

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

print("\nRemaining missing values:")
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


df_model["Cuisines"] = df_model["Cuisines"].str.lower().str.strip()
df_model["City"] = df_model["City"].str.lower().str.strip()

df_model["Recommendation_Features"] = (
    df_model["Cuisines"] + " " +
    df_model["City"] + " " +
    df_model["Price range"].astype(str)
)

print("\nRecommendation features:")
print(
    df_model[
        [
            "Restaurant Name",
            "Cuisines",
            "City",
            "Price range",
            "Recommendation_Features"
        ]
    ].head(10)
)

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(
    df_model["Recommendation_Features"]
)

print("\nTF-IDF vectorization completed!")

print("Number of restaurants:", tfidf_matrix.shape[0])
print("Number of features:", tfidf_matrix.shape[1])


from sklearn.metrics.pairwise import cosine_similarity

similarity_matrix = cosine_similarity(tfidf_matrix)

print("\nCosine similarity calculated!")

print("Similarity matrix shape:", similarity_matrix.shape)

print("\nSimilarity between first 5 restaurants:")
print(similarity_matrix[:5, :5])


def recommend_restaurants(restaurant_name, top_n=5):

    matches = df_model[
        df_model["Restaurant Name"].str.lower() == restaurant_name.lower()
    ]

    if matches.empty:
        print("Restaurant not found.")
        return

    restaurant_index = matches.index[0]

    similarity_scores = list(
        enumerate(similarity_matrix[restaurant_index])
    )

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = similarity_scores[1:top_n + 1]

    print("\nRecommended Restaurants:")
    print("-" * 50)

    for index, score in recommendations:
        print(
            df_model.loc[index, "Restaurant Name"],
            "| Cuisine:",
            df_model.loc[index, "Cuisines"],
            "| City:",
            df_model.loc[index, "City"],
            "| Price Range:",
            df_model.loc[index, "Price range"],
            "| Cost for Two:",
            df_model.loc[index, "Average Cost for two"],
            "| Rating:",
            df_model.loc[index, "Aggregate rating"],
            "| Similarity:",
            round(score, 3)
        )

recommend_restaurants("Le Petit Souffle")

user_cuisine = "Italian"
user_city = "New Delhi"
user_price_range = 2

print("\nUser Preferences:")
print("Cuisine:", user_cuisine)
print("City:", user_city)
print("Price Range:", user_price_range)

def recommend_by_preferences(cuisine, city, price_range, top_n=5):

    filtered = df_model[
        (df_model["Cuisines"].str.contains(cuisine.lower(), na=False)) &
        (df_model["City"].str.lower() == city.lower()) &
        (df_model["Price range"] == price_range)
    ]

    if filtered.empty:
        print("\nNo restaurants found for these preferences.")
        return

    recommendations = filtered.sort_values(
        by="Aggregate rating",
        ascending=False
    ).head(top_n)

    print("\nRecommended Restaurants Based on User Preferences:")
    print("-" * 60)

    for _, row in recommendations.iterrows():
        print(
            row["Restaurant Name"],
            "| Cuisine:", row["Cuisines"],
            "| City:", row["City"],
            "| Price Range:", row["Price range"],
            "| Rating:", row["Aggregate rating"]
        )

recommend_by_preferences(
    user_cuisine,
    user_city,
    user_price_range
)


print("\nRecommendation Evaluation:")
print("-" * 60)

results = df_model[
    (df_model["Cuisines"].str.contains(user_cuisine.lower(), na=False)) &
    (df_model["City"].str.lower() == user_city.lower()) &
    (df_model["Price range"] == user_price_range)
].sort_values(
    by="Aggregate rating",
    ascending=False
).head(5)

if not results.empty:
    print("Number of matching restaurants:", len(results))
    print("Recommendations match the selected cuisine, city, and price range.")
    print("Results are ranked based on restaurant rating.")
else:
    print("No matching restaurants were found.")


print("\n" + "=" * 60)
print("FINAL RECOMMENDATION SUMMARY")
print("=" * 60)

print("User Cuisine     :", user_cuisine)
print("User City        :", user_city)
print("User Price Range :", user_price_range)

print("\nTop Recommended Restaurants:")

for _, row in results.iterrows():
    print(
        "\nRestaurant :", row["Restaurant Name"],
        "\nCuisine    :", row["Cuisines"],
        "\nCity       :", row["City"],
        "\nPrice Range:", row["Price range"],
        "\nRating     :", row["Aggregate rating"]
    )

