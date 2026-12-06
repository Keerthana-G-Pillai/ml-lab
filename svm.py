import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.inspection import DecisionBoundaryDisplay

iris = load_iris()
x = iris.data
y = iris.target

print(iris.feature_names)
print(iris.target_names)
print(x.shape)

y_binary = []

for i in y:
    if i == 0:
        y_binary.append(0)
    else:
        y_binary.append(1)

y_binary = np.array(y_binary)

for i in range(2):
    print(i, ":", list(y_binary).count(i))

x_two = x[:, [2, 3]]

x_train, x_test, y_train, y_test = train_test_split(
    x_two, y_binary,
    test_size=0.2,
    random_state=42,
    stratify=y_binary
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

m = SVC(kernel='linear', C=1.0)
m.fit(x_train, y_train)
p = m.predict(x_test)
acc = accuracy_score(y_test, p)
print("Accuracy:", acc)
print(classification_report(y_test, p))

DecisionBoundaryDisplay.from_estimator(
    m, x_train,
    plot_method="contour",
    levels=[-1, 0, 1],
    colors="k"
)

plt.scatter(x_train[:, 0], x_train[:, 1], c=y_train)

plt.scatter(
    m.support_vectors_[:, 0],
    m.support_vectors_[:, 1],
    s=150,
    facecolors="none",
    edgecolors="k"
)

plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.title("Linear SVM")
plt.show()

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

m1 = SVC(kernel="linear", C=1.0)
m2 = SVC(kernel="poly", degree=3, C=1.0)
m3 = SVC(kernel="rbf", C=1.0, gamma="scale")

names = ["Linear", "Polynomial", "RBF"]

m1.fit(x_train, y_train)
p1 = m1.predict(x_test)
acc1 = accuracy_score(y_test, p1)
print("Accuracy:", acc1)
print(classification_report(y_test, p1))

m2.fit(x_train, y_train)
p2 = m2.predict(x_test)
acc2 = accuracy_score(y_test, p2)

print("\nPolynomial Kernel")
print("Accuracy:", acc2)
print(classification_report(y_test, p2))

m3.fit(x_train, y_train)
p3 = m3.predict(x_test)
acc3 = accuracy_score(y_test, p3)

print("\nRBF Kernel")
print("Accuracy:", acc3)
print(classification_report(y_test, p3))

results = [acc1, acc2, acc3]

plt.bar(names, results)
plt.xlabel("SVM Kernels")
plt.ylabel("Accuracy")
plt.title("SVM Kernel Comparison")
plt.show()
