import time
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# 1. Load dataset
a = fetch_openml("mnist_784", version=1, as_frame=False)
x = a.data
y = a.target.astype(int)

# 2. Select 12000 images
x1, _, y1, _ = train_test_split(
    x, y, train_size=12000, stratify=y, random_state=42
)

# 3. Split data
x_train, x_test, y_train, y_test = train_test_split(
    x1, y1, test_size=2000, stratify=y1, random_state=42
)

# 4. Normalize data
x_train = x_train / 255.0
x_test = x_test / 255.0

# 5. Test different activation functions
r = {}
a1 = ["logistic", "relu", "tanh"]

for i in a1:
    m = MLPClassifier(
        hidden_layer_sizes=(128,),
        activation=i,
        solver="adam",
        max_iter=100,
        batch_size=128,
        random_state=42
    )

    t = time.time()
    m.fit(x_train, y_train)
    t = time.time() - t

    p = m.predict(x_test)
    acc = accuracy_score(y_test, p)

    r[i] = [acc, t, p, m.n_iter_, m.loss_curve_]

# 6. Find best activation function
best = "logistic"

for i in r:
    if r[i][0] > r[best][0]:
        best = i

# 7. Print results
print("Activation Function Comparison")

for i in r:
    print(i,
          "| Accuracy =", round(r[i][0]*100, 2), "%",
          "| Time =", round(r[i][1], 2),
          "| Iterations =", r[i][3])

print("\nBest Activation:", best)
print("Best Accuracy:", r[best][0]*100, "%")

# 8. Accuracy comparison graph
plt.bar(a1, [r[i][0]*100 for i in a1])
plt.xlabel("Activation Function")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Comparison")
plt.show()

# 9. Training time comparison graph
plt.bar(a1, [r[i][1] for i in a1])
plt.xlabel("Activation Function")
plt.ylabel("Time (seconds)")
plt.title("Training Time Comparison")
plt.show()

# 10. Cost convergence graph
for i in r:
    plt.plot(range(1, r[i][3]+1), r[i][4], label=i)

plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("Cost Convergence Graph")
plt.legend()
plt.show()
