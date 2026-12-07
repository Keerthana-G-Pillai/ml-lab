import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load dataset
a = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv")

print(a.head())
print(a.isnull().sum())

# 2. Remove missing values
a = a[["displacement", "mpg"]].dropna()

x = a[["displacement"]]
y = a["mpg"]

print(x.head())
print(y.head())

# 3. Split data
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)
r2=[]
# 4. Linear Regression
m1 = LinearRegression()
m1.fit(x_train, y_train)
p1 = m1.predict(x_test)
mse=[]
mse.append(mean_squared_error(y_test, p1))
r2.append(r2_score(y_test, p1))
print("\nLinear Regression")
print("MSE:", mean_squared_error(y_test, p1))
print("R2:", r2_score(y_test, p1))

a=range(1,6)
x_plot = x.sort_values("displacement")
plt.scatter(x, y, color="gray")                      # <-- CHANGED: gray dots so the curves stand out
plt.plot(x_plot, m1.predict(x_plot), label="Linear")
# 5. Polynomial Regression
for d in range(2, 6):
    poly = PolynomialFeatures(degree=d)

    x_train1 = poly.fit_transform(x_train)
    x_test1 = poly.transform(x_test)

    m2 = LinearRegression()
    m2.fit(x_train1, y_train)
    p2 = m2.predict(x_test1)
    r2.append(r2_score(y_test, p2))
    mse.append(mean_squared_error(y_test, p2))
    print("\nDegree:", d)
    print("MSE:", mean_squared_error(y_test, p2))
    print("R2:", r2_score(y_test, p2))

    x_plot1 = poly.transform(x_plot)                 # <-- CHANGED: split the nested line into 3 steps
    y_plot = m2.predict(x_plot1)                     # <-- CHANGED
    plt.plot(x_plot, y_plot, label=d)                # <-- CHANGED
plt.xlabel("Displacement")
plt.ylabel("MPG")
plt.legend()
plt.show()

plt.bar(a, mse)
plt.show()
