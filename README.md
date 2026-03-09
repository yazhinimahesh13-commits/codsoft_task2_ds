# Movie Rating Prediction with Python

## Project Description
This project aims to build a machine learning model that predicts the rating of a movie based on different features
## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv("dataset.csv")

# Select features
X = data[['votes']]
y = data['rating']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, predictions)
print("Mean Squared Error:", mse)

## Author
yazhini maheshkumar
