# Location Based Analysis

## Cognifyz Machine Learning Internship – Task 4

This project is part of my Machine Learning Internship at Cognifyz Technologies.

The main goal of this task is to analyze the geographical distribution of
restaurants and understand location-based patterns using information such as
city, locality, latitude, longitude, ratings, cuisines, and price range.

## What I Did

I started by exploring the restaurant dataset and understanding the
location-related information available.

The main steps I followed were:

- Loaded and explored the dataset using Pandas
- Checked the dataset shape and columns
- Analyzed latitude and longitude information
- Checked for missing location values
- Cleaned the location data
- Analyzed the number of restaurants in each city
- Analyzed the number of restaurants in each locality
- Calculated average restaurant ratings by city
- Compared restaurant counts and average ratings across cities
- Analyzed popular cuisines in different cities
- Studied restaurant price range distribution
- Calculated average rating for each price range
- Created visualizations for location and restaurant distribution
- Saved the city-wise analysis as a CSV file

## Dataset

The dataset contains:

- 9,551 restaurant records
- 21 columns
- 141 cities
- 1,208 localities

The location-related columns used in this project are:

- City
- Locality
- Latitude
- Longitude

There were no missing values in these four location-related columns.

## Location Distribution

Latitude and longitude were used to visualize the geographical
distribution of restaurants.

A scatter plot was created to show the restaurant locations based on their
latitude and longitude coordinates.

This helps visualize how restaurants are distributed across different
geographical regions.

## Restaurants by City

The city-wise analysis showed that:

- New Delhi had the highest number of restaurants with 5,473
- Gurgaon had 1,118 restaurants
- Noida had 1,080 restaurants
- Faridabad had 251 restaurants
- Ghaziabad had 25 restaurants

New Delhi had a much larger number of restaurants compared with the other
cities in the dataset.

## Restaurants by Locality

The locality analysis showed that:

- Connaught Place had 122 restaurants
- Rajouri Garden had 99 restaurants
- Shahdara had 87 restaurants
- Defence Colony had 86 restaurants
- Malviya Nagar had 85 restaurants

Connaught Place was the most common locality based on the number of
restaurants.

## Average Rating by City

The analysis also compared the average restaurant rating across cities.

Some of the highest average ratings observed were:

| City | Average Rating |
|---|---:|
| Inner City | 4.90 |
| Quezon City | 4.80 |
| Makati City | 4.65 |
| Pasig City | 4.63 |
| Mandaluyong City | 4.62 |

The city with the highest average rating in this dataset was Inner City
with an average rating of 4.90.

## City-Wise Analysis

The city-wise analysis included:

- Number of restaurants
- Average restaurant rating
- Average price range
- Average cost for two

For example:

| City | Restaurants | Average Rating | Average Price Range |
|---|---:|---:|---:|
| New Delhi | 5473 | 2.44 | 1.62 |
| Gurgaon | 1118 | 2.65 | 1.86 |
| Noida | 1080 | 2.04 | 1.60 |
| Faridabad | 251 | 1.87 | 1.45 |
| Ghaziabad | 25 | 2.85 | 1.80 |

This comparison shows that restaurant concentration and average ratings
vary across different cities.

## Popular Cuisines

The project also analyzed the most common cuisines in the major cities.

For example, in New Delhi, the most common cuisines were:

- North Indian
- Chinese
- Fast Food
- Mughlai
- Bakery

North Indian cuisine had the highest number of restaurants among the
cuisines analyzed in New Delhi.

Similar cuisine patterns were also observed in Gurgaon, Noida, and
Faridabad, where North Indian, Chinese, and Fast Food were among the
frequently occurring cuisines.

## Price Range Analysis

The restaurant price ranges were distributed as follows:

| Price Range | Number of Restaurants |
|---|---:|
| 1 | 4444 |
| 2 | 3113 |
| 3 | 1408 |
| 4 | 586 |

Price Range 1 contained the largest number of restaurants.

The average ratings by price range were:

| Price Range | Average Rating |
|---|---:|
| 1 | 2.00 |
| 2 | 2.94 |
| 3 | 3.68 |
| 4 | 3.82 |

In this dataset, the average rating increased across the higher price
ranges.

## Visualizations

The project includes three main visualizations:

1. Top 15 Cities by Number of Restaurants
2. Restaurant Distribution by Latitude and Longitude
3. Restaurant Distribution by Price Range

These visualizations help understand restaurant concentration and
distribution across locations and price categories.

## Key Findings

The major observations from the analysis are:

- New Delhi has the highest restaurant concentration in the dataset.
- Connaught Place is the most common locality by restaurant count.
- Restaurants are concentrated in particular geographical regions.
- North Indian and Chinese cuisines are frequently found in the major
  cities analyzed.
- Price Range 1 contains the largest number of restaurants.
- Higher price ranges have higher average ratings in this dataset.
- Average restaurant ratings vary considerably between cities.

These observations describe patterns in the available dataset and do not
necessarily represent all restaurants in the real world.

## Output File

The city-wise analysis is also saved as:

`city_analysis.csv`

This file contains:

- Restaurant count
- Average rating
- Average price range
- Average cost for two

for each city.

## Tools Used

- Python
- Pandas
- Matplotlib
- VS Code

## Project Structure

```text
Task_4_Location_Based_Analysis/
│
├── Dataset.csv
├── task4.py
├── city_analysis.csv
└── README.md

## Author

**Rithika A**  
B.Tech Artificial Intelligence and Data Science
