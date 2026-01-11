
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

dataset = pd.read_csv('data.csv')

"### *Load Summarize*"""

print(dataset.shape)
print(dataset.head(5))

"""### *Finding & Removing NA values from our Features X*"""

dataset.columns[dataset.isna().any()]

dataset.hours = dataset.hours.fillna(dataset.hours.mean())

"""### *Segregate Dataset into Input X & Output Y*"""

X = dataset.iloc[:, :-1].values
print(X.shape)


Y = dataset.iloc[:, -1].values




from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size = 0.25,random_state =0)

"""### *Training Dataset using Linear Regression*"""


model = LinearRegression()
model.fit(X_train,y_train)


y_pred=model.predict(X_test)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
errors = mean_squared_error(y_pred,y_test)
# Calculate validation metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Output the validation metrics
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.2f}")



#  User Input Section 
print("\nEnter Student Details for Marks Prediction")

study_hours = float(input("Enter student study hours: "))
age = int(input("Enter student age: "))
internet = int(input("Does the student have internet? (Yes = 1 / No = 0): "))

# Prepare input for prediction
user_input = [[study_hours, age, internet]]

# Predict marks
predicted_marks = model.predict(user_input)

print(f"\nPredicted Student Marks: {predicted_marks[0]:.2f}")
