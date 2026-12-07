import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)

x = df[["AveRooms"]]
y = data.target

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# Feature scaling
scaler = StandardScaler()
x1 = scaler.fit_transform(x_train).flatten()
x2 = scaler.transform(x_test).flatten()

# Gradient Descent
w = 0
b = 0
lr = 0.01
cost = []

for i in range(1000):
    p = w * x1 + b
    e = p - y_train

    cost.append(np.mean(e**2) / 2)

    w = w - lr * np.mean(e * x1)
    b = b - lr * np.mean(e)

p1 = w * x2 + b

print("Gradient Descent")
print("Weight:", w)
print("Bias:", b)
print("MSE:", mean_squared_error(y_test, p1))
print("R2:", r2_score(y_test, p1))

# Normal Equation
X = np.c_[np.ones(len(x_train)), x_train]

t = np.linalg.inv(X.T @ X) @ X.T @ y_train

p2 = t[0] + t[1] * x_test.values.flatten()

print("\nNormal Equation")
print("Intercept:", t[0])
print("Slope:", t[1])
print("MSE:", mean_squared_error(y_test, p2))
print("R2:", r2_score(y_test, p2))

# Cost Convergence Curve
plt.plot(cost)
plt.xlabel("Iterations")
plt.ylabel("Cost")
plt.title("Cost Convergence Curve")
plt.show()

# Regression Line
plt.scatter(x_test, y_test, alpha=0.3)
plt.plot(x_test, p1, color="red", label="Gradient Descent")
plt.plot(x_test, p2, color="green", label="Normal Equation")

plt.xlabel("Average Rooms")
plt.ylabel("Housing Price")
plt.title("Linear Regression")
plt.legend()
plt.show()
