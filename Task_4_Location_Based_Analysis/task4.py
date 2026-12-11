import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Dataset.csv")

print("=" * 60)
print("LOCATION BASED ANALYSIS")
print("=" * 60)

print("\nDataset loaded successfully!")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\n" + "=" * 60)
print("LOCATION INFORMATION")
print("=" * 60)

print("\nLocation-related columns:")
print(
    df[
        [
            "City",
            "Locality",
            "Longitude",
            "Latitude"
        ]
    ].head(10)
)

print("\nMissing values in location columns:")
print(
    df[
        [
            "City",
            "Locality",
            "Longitude",
            "Latitude"
        ]
    ].isnull().sum()
)

df_model = df.copy()

df_model = df_model.dropna(
    subset=[
        "City",
        "Locality",
        "Longitude",
        "Latitude"
    ]
)

df_model["City"] = df_model["City"].str.strip()
df_model["Locality"] = df_model["Locality"].str.strip()

print("\nAfter cleaning:")
print("Dataset shape:", df_model.shape)

city_counts = (
    df_model["City"]
    .value_counts()
    .head(15)
)

print("\n" + "=" * 60)
print("TOP 15 CITIES BY NUMBER OF RESTAURANTS")
print("=" * 60)

print(city_counts)

plt.figure(figsize=(12, 6))

city_counts.sort_values().plot(
    kind="barh"
)

plt.title("Top 15 Cities by Number of Restaurants")
plt.xlabel("Number of Restaurants")
plt.ylabel("City")

plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 7))

plt.scatter(
    df_model["Longitude"],
    df_model["Latitude"],
    alpha=0.5,
    s=10
)

plt.title("Restaurant Distribution by Latitude and Longitude")
plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.tight_layout()
plt.show()


locality_counts = (
    df_model["Locality"]
    .value_counts()
    .head(15)
)

print("\n" + "=" * 60)
print("TOP 15 LOCALITIES BY NUMBER OF RESTAURANTS")
print("=" * 60)

print(locality_counts)


city_rating = (
    df_model
    .groupby("City")["Aggregate rating"]
    .mean()
    .sort_values(ascending=False)
)

print("\n" + "=" * 60)
print("AVERAGE RESTAURANT RATING BY CITY")
print("=" * 60)

print(city_rating.head(15).round(2))


city_analysis = (
    df_model
    .groupby("City")
    .agg(
        Restaurant_Count=("Restaurant ID", "count"),
        Average_Rating=("Aggregate rating", "mean"),
        Average_Price_Range=("Price range", "mean"),
        Average_Cost_for_Two=("Average Cost for two", "mean")
    )
    .sort_values(
        by="Restaurant_Count",
        ascending=False
    )
)

print("\n" + "=" * 60)
print("CITY-WISE ANALYSIS")
print("=" * 60)

print(city_analysis.head(15).round(2))


print("\n" + "=" * 60)
print("POPULAR CUISINES BY TOP CITIES")
print("=" * 60)

top_cities = city_counts.head(10).index

for city in top_cities:

    city_data = df_model[
        df_model["City"] == city
    ]

    cuisines = (
        city_data["Cuisines"]
        .dropna()
        .str.split(", ")
        .explode()
        .value_counts()
        .head(5)
    )

    print("\nCity:", city)
    print(cuisines)


price_distribution = (
    df_model["Price range"]
    .value_counts()
    .sort_index()
)

print("\n" + "=" * 60)
print("PRICE RANGE DISTRIBUTION")
print("=" * 60)

print(price_distribution)

plt.figure(figsize=(8, 5))

price_distribution.plot(
    kind="bar"
)

plt.title("Restaurant Distribution by Price Range")
plt.xlabel("Price Range")
plt.ylabel("Number of Restaurants")

plt.xticks(rotation=0)

plt.tight_layout()
plt.show()


price_rating = (
    df_model
    .groupby("Price range")["Aggregate rating"]
    .mean()
)

print("\n" + "=" * 60)
print("AVERAGE RATING BY PRICE RANGE")
print("=" * 60)

print(price_rating.round(2))


highest_rating_city = city_rating.idxmax()
highest_rating = city_rating.max()

print("\n" + "=" * 60)
print("CITY WITH HIGHEST AVERAGE RATING")
print("=" * 60)

print("City:", highest_rating_city)
print("Average Rating:", round(highest_rating, 2))


most_restaurants_city = city_counts.idxmax()
most_restaurants_count = city_counts.max()

print("\n" + "=" * 60)
print("CITY WITH MOST RESTAURANTS")
print("=" * 60)

print("City:", most_restaurants_city)
print("Number of Restaurants:", most_restaurants_count)


most_common_locality = locality_counts.idxmax()
most_common_locality_count = locality_counts.max()

print("\n" + "=" * 60)
print("MOST COMMON LOCALITY")
print("=" * 60)

print("Locality:", most_common_locality)
print("Number of Restaurants:", most_common_locality_count)

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print("Total Restaurants Analyzed:", len(df_model))

print(
    "Number of Cities:",
    df_model["City"].nunique()
)

print(
    "Number of Localities:",
    df_model["Locality"].nunique()
)

print(
    "City with Most Restaurants:",
    most_restaurants_city
)

print(
    "Most Common Locality:",
    most_common_locality
)

print(
    "City with Highest Average Rating:",
    highest_rating_city
)

print(
    "Highest Average Rating:",
    round(highest_rating, 2)
)

print("\nTask 4 Location Based Analysis completed successfully!")

