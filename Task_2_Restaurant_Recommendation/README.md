# Restaurant Recommendation System

## Cognifyz Machine Learning Internship – Task 2

This project is part of my Machine Learning Internship at Cognifyz Technologies.

The main goal of this task is to build a restaurant recommendation system
that can recommend restaurants based on user preferences such as cuisine,
city, and price range.

## What I Did

I started by exploring the restaurant dataset and understanding the
different features available.

The main steps I followed were:

- Loaded and explored the dataset using Pandas
- Checked for missing values
- Cleaned the dataset
- Handled missing cuisine values
- Prepared features for recommendation
- Converted restaurant information into numerical features using TF-IDF
- Calculated similarity between restaurants using Cosine Similarity
- Created a restaurant-based recommendation function
- Created a preference-based recommendation function
- Tested the system using sample user preferences
- Evaluated the recommendation results
- Displayed the final recommended restaurants

## Recommendation Criteria

The recommendation system uses the following information:

- Cuisine
- City
- Price range

These features help identify restaurants that are similar to the user's
requirements.

## Content-Based Filtering

A content-based recommendation approach was used for restaurant
recommendations.

The restaurant's cuisine, city, and price range were combined into a
feature representation.

TF-IDF Vectorization was then used to convert this information into
numerical vectors.

Cosine Similarity was used to calculate the similarity between restaurants.

Restaurants with higher similarity scores are recommended as similar
restaurants.

## User Preference Recommendation

The system was also tested using sample user preferences.

Example:

- Cuisine: Italian
- City: New Delhi
- Price Range: 2

The system filters restaurants according to these preferences and ranks
the matching restaurants based on their aggregate rating.

## Evaluation

The recommendation system was tested using sample preferences.

The system checks whether the recommended restaurants match the selected
cuisine, city, and price range.

The results are then ranked using the restaurant's aggregate rating.

## Tools Used

- Python
- Pandas
- NumPy
- Scikit-learn
- VS Code

## Machine Learning Techniques Used

- TF-IDF Vectorization
- Cosine Similarity
- Content-Based Filtering

## Project Structure

```text
Task_2_Restaurant_Recommendation/
│
├── Dataset.csv
├── task2.py
└── README.md

## Author

**Rithika A**  
B.Tech Artificial Intelligence and Data Science
