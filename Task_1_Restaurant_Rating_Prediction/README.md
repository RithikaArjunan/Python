# Predict Restaurant Ratings

## Cognifyz Machine Learning Internship – Task 1

This project is part of my Machine Learning Internship at Cognifyz Technologies.

The main goal of this task is to build a machine learning model that can
predict the rating of a restaurant using information such as its location,
cuisine, cost, price range, delivery options, and number of votes.

## What I Did

I started by exploring the restaurant dataset and understanding the
different features available.

The main steps I followed were:

- Loaded and explored the dataset using Pandas
- Checked for missing values
- Cleaned the dataset
- Removed restaurants that were not rated
- Removed unnecessary columns
- Handled missing cuisine values
- Separated the features and target variable
- Converted categorical data into numerical form using One-Hot Encoding
- Split the data into training and testing sets
- Trained a Linear Regression model
- Trained a Random Forest Regression model
- Compared the model performances
- Studied the important features affecting the predictions
- Created visualizations for the results

## Target Variable

The target variable used for prediction is:

`Aggregate rating`

## Machine Learning Models

### Linear Regression

I used Linear Regression as a basic regression model to understand the
relationship between the restaurant features and its rating.

### Random Forest Regression

I also used Random Forest Regression to see how a tree-based model performs
on the same dataset.

## Evaluation

The models were evaluated using:

- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

These metrics helped me understand how accurately the models were able to
predict restaurant ratings.

## Feature Importance

I also used the Random Forest model to understand which features were
important for making predictions.

In my analysis, `Votes` was one of the most influential features, followed
by features such as location and average cost.

Feature importance shows how the model uses the features for prediction; it
does not necessarily mean that a feature directly causes a restaurant's
rating.

## Visualizations

The project includes:

- Top 15 important features
- Actual vs Predicted restaurant ratings

## Tools Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- VS Code

## Project Structure

```text
Task_1_Restaurant_Rating_Prediction/
│
├── Dataset.csv
├── task1.py
└── README.md

## Conclusion

Through this project, I got practical experience with the complete
machine learning workflow, starting from data cleaning and preprocessing
to model training, evaluation, and feature analysis.

It helped me understand how regression models can be used to work with
real-world restaurant data and make rating predictions.

## Author

**Rithika A**  
B.Tech Artificial Intelligence and Data Science
