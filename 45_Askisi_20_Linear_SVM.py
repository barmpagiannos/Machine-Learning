import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.inspection import DecisionBoundaryDisplay

# 1.
np.random.seed(42)
X_0 = np.random.randn(25, 2) + np.array([1.5, 1.5])
X_1 = np.random.randn(25, 2) + np.array([5.0, 5.0])

X = np.vstack((X_0, X_1))
y = np.array([0] * 25 + [1] * 25)

# 2.
clf_bin = svm.SVC(kernel='linear', C=1.0)
clf_bin.fit(X, y)

print(f"Πλήθος Support Vectors ανά κλάση: {clf_bin.n_support_}")
new_point = np.array([[3.2, 3.0]])
pred = clf_bin.predict(new_point)
print(f"Το νέο σημείο {new_point} ανήκει στην κλάση {pred[0]}")

# 3. Οπτικοποίηση δεδομένων, νέου σημείου και ορίου απόφασης
print()
plt.figure(figsize=(8, 5))
plt.scatter(X[:, 0], X[:, 1], c=y, s=40, cmap="coolwarm", edgecolors='k')
plt.scatter(
    new_point[:, 0], new_point[:, 1],
    c='gold', marker='*', s=220, edgecolors='k',
    label=f"Νέο σημείο (Κλάση {pred[0]})"
)

ax = plt.gca()
DecisionBoundaryDisplay.from_estimator(
    clf_bin,
    X,
    plot_method="contour",
    colors="k",
    levels=[-1, 0, 1],
    alpha=0.6,
    linestyles=["--", "-", "--"],
    ax=ax
)

# Κύκλωση των Support Vectors
plt.scatter(
    clf_bin.support_vectors_[:, 0],
    clf_bin.support_vectors_[:, 1],
    s=160,
    linewidth=1.5,
    facecolors="none",
    edgecolors="black",
    label="Support Vectors"
)

plt.title("Binary SVM (2 Κλάσεις): Όριο Απόφασης & Περιθώριο (Margin)")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()
