import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier

# Load dataset
iris = load_iris()
x = iris.data
y = iris.target

df = pd.DataFrame(x, columns=iris.feature_names)
df["target"] = y
print(df.head())

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

# 1. Bootstrapping
acc = []
f1 = []

rng = np.random.default_rng(42)

n = len(x_train)
a = []

for i in range(n):
    a.append(i)

for i in range(100):
    sample = rng.choice(a, size=n, replace=True)

    oob = []
    for j in a:
        if j not in sample:
            oob.append(j)

    if len(oob) == 0:
        continue

    m = DecisionTreeClassifier(max_depth=3, random_state=42)
    m.fit(x_train[sample], y_train[sample])
    p = m.predict(x_train[oob])

    acc.append(accuracy_score(y_train[oob], p))
    f1.append(f1_score(y_train[oob], p, average="macro"))

# 2. Cross-validation
m = DecisionTreeClassifier(max_depth=3, random_state=42)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

acc1 = cross_val_score(m, x_train, y_train, cv=cv, scoring="accuracy")
f11 = cross_val_score(m, x_train, y_train, cv=cv, scoring="f1_macro")

# Compare Bootstrapping and Cross-validation
a = []
b = []
c = []
d = []

for accuracy, fscore in [(acc, f1), (acc1, f11)]:
    a.append(np.mean(accuracy))
    b.append(np.mean(fscore))
    c.append(np.std(accuracy))
    d.append(np.std(fscore))

df = pd.DataFrame({
    "Mean Accuracy": a,
    "Mean F1": b,
    "Accuracy SD": c,
    "F1 SD": d
}, index=["Bootstrap", "Cross Validation"])

print(df)

df[["Mean Accuracy", "Mean F1"]].plot.bar()
plt.show()

# 3. Bias-Variance Tradeoff
depths = range(1, 11)
e1 = []
e2 = []

for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=42)
    m.fit(x_train, y_train)
    p = m.predict(x_train)

    e1.append(1 - accuracy_score(y_train, p))

    s = cross_val_score(m, x_train, y_train, cv=cv)
    e2.append(1 - np.mean(s))

best_depth = np.argmin(e2) + 1
print("Best Depth:", best_depth)

plt.plot(depths, e1, marker="o", label="Training Error")
plt.plot(depths, e2, marker="o", label="Validation Error")
plt.axvline(best_depth, linestyle="--", label="Best Depth")
plt.xlabel("Tree Depth")
plt.ylabel("Error")
plt.title("Bias-Variance Tradeoff")
plt.legend()
plt.show()

# 4. Ensemble models

# Decision Tree
m1 = DecisionTreeClassifier(random_state=42)

# Bagging
m2 = BaggingClassifier(n_estimators=100, random_state=42)

# AdaBoost
m3 = AdaBoostClassifier(n_estimators=100, learning_rate=0.5,
                        random_state=42)

# Best Depth Decision Tree
m4 = DecisionTreeClassifier(max_depth=best_depth, random_state=42)

# 5. Model evaluation
a = []
b = []
c = []
d = []

for m in [m1, m2, m3, m4]:
    m.fit(x_train, y_train)
    p = m.predict(x_test)

    a.append(accuracy_score(y_test, p))
    b.append(precision_score(y_test, p, average="macro"))
    c.append(recall_score(y_test, p, average="macro"))
    d.append(f1_score(y_test, p, average="macro"))

df = pd.DataFrame({
    "Accuracy": a,
    "Precision": b,
    "Recall": c,
    "F1 Score": d
}, index=["DT", "Bagging", "AdaBoost", "Best DT"])

print(df)

df.plot.bar()
plt.title("Model Comparison")
plt.show()
