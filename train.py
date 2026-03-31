# train.py

import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# Step 1: Create dataset (experience vs salary)
data = {
    "experience": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "salary": [20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000, 60000, 65000]
}

df = pd.DataFrame(data)

# Step 2: Define input (X) and output (y)
X = df[["experience"]]
y = df["salary"]

# Step 3: Train model
model = LinearRegression()
model.fit(X, y)

# Step 4: Test prediction
test_exp = 5
predicted_salary = model.predict([[test_exp]])

print(f"Predicted salary for {test_exp} years experience: ₹{int(predicted_salary[0])}")

# Step 5: Save model
joblib.dump(model, "salary_model.pkl")

print("Model saved as salary_model.pkl")