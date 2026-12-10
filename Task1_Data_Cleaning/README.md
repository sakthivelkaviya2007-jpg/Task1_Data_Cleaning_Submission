# Task 1: Data Cleaning & Preprocessing

## Objective
Learn how to clean and prepare raw data for Machine Learning.

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn.

## Dataset
`titanic_sample.csv` is a small Titanic-style practice dataset included here. It contains numerical and categorical data, missing values, and an outlier.

## Work completed
1. Loaded the dataset and checked rows, data types, and missing values.
2. Filled numerical missing values with the median.
3. Filled categorical missing values with the mode.
4. Used one-hot encoding for categorical columns.
5. Applied Min-Max normalization and standardization.
6. Visualized Fare outliers with boxplots.
7. Detected and removed outliers using the IQR method.
8. Saved cleaned and encoded/scaled CSV files and boxplots in `outputs`.

## Run
Install packages: `pip install -r requirements.txt`
Then run: `python task1_preprocessing.py`

## Conclusion
The dataset was cleaned and prepared for machine learning by handling missing values, encoding categories, scaling numerical features, and removing outliers.
