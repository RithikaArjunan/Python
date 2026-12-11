# Cuisine Classification

## Cognifyz Machine Learning Internship – Task 3

This project is part of my Machine Learning Internship at Cognifyz Technologies.

The main goal of this task is to build a machine learning classification
model that predicts the cuisine type of a restaurant based on available
restaurant information.

## What I Did

I started by exploring the restaurant dataset and understanding the
different features available.

The main steps I followed were:

- Loaded and explored the dataset using Pandas
- Checked for missing values
- Cleaned the dataset
- Handled missing cuisine values
- Selected relevant features for classification
- Analyzed the cuisine distribution
- Grouped rare cuisine categories into an `Other` category
- Split the dataset into training and testing sets
- Converted categorical features into numerical form using One-Hot Encoding
- Trained a Random Forest Classification model
- Predicted cuisine categories for the test data
- Evaluated the model using accuracy, precision, and recall
- Generated a classification report
- Analyzed cuisine-wise performance
- Tested the model with a sample restaurant

## Target Variable

The target variable used for classification is:

`Cuisines`

The dataset originally contained 1,826 unique cuisine categories.

To make the classification problem more manageable, cuisine categories
with fewer than 20 occurrences were grouped into the `Other` category.

After this preprocessing, the model worked with 58 cuisine classes.

## Features Used

The following restaurant features were used for classification:

- City
- Average Cost for two
- Price range
- Has Table booking
- Has Online delivery
- Votes

## Data Preparation

The dataset contained 9,551 restaurant records.

There were 9 missing values in the `Cuisines` column. These missing values
were replaced with `Unknown`.

Categorical features such as City, Table Booking, and Online Delivery were
converted into numerical form using One-Hot Encoding.

The dataset was divided into:

- 80% training data
- 20% testing data

The final dataset contained:

- Training samples: 7,640
- Testing samples: 1,911

## Machine Learning Model

### Random Forest Classifier

I used a Random Forest Classifier to predict the cuisine category of a
restaurant.

Random Forest was selected because it can work with multiple features and
can handle complex relationships between the input features and the target
classes.

## Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- Classification Report

The obtained results were:

| Metric | Score |
|---|---:|
| Accuracy | 30.35% |
| Precision | 25.57% |
| Recall | 30.35% |

## Cuisine-wise Performance

The classification report was used to analyze the performance of the model
for individual cuisine categories.

The model performed differently across cuisine classes. The `Other` class
had relatively higher performance because it contained a large number of
restaurants, while several less frequent cuisine classes had lower
precision and recall.

This shows that the number of examples available for each cuisine category
can affect classification performance.

## Sample Prediction

A sample restaurant was provided to the trained model with the following
information:

- City: New Delhi
- Average Cost for two: 800
- Price Range: 2
- Has Table booking: Yes
- Has Online delivery: Yes
- Votes: 100

The model predicted:

`Continental`

## Tools Used

- Python
- Pandas
- NumPy
- Scikit-learn
- VS Code

## Machine Learning Techniques Used

- Data Preprocessing
- One-Hot Encoding
- Train-Test Split
- Random Forest Classification
- Accuracy
- Precision
- Recall
- Classification Report

## Project Structure

```text
Task_3_Cuisine_Classification/
│
├── Dataset.csv
├── task3.py
└── README.md

## Author

**Rithika A**  
B.Tech Artificial Intelligence and Data Science
