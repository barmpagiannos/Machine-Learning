import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets, svm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.inspection import DecisionBoundaryDisplay

# SVM are used for both Classification and Regression tasks.
# Data need to be scaled before used by the SVM! That is because
# SVM calculates distances. So we use StandardScaler.

# A: SVM for Binary Classification
# 1. Δεδομένα 2 κλάσεων.
X_bin, y_bin = datasets.make_blobs(n_samples=60, centers=2, random_state=6, cluster_std=1.2)
# bin stands for binary.

# 2. Δημιουργία και εκπαίδευση μοντέλου.
clf_bin = svm.SVC(kernel='linear', C=1.0) # Δημιουργία.
clf_bin.fit(X_bin, y_bin)                 # Εκπαίδευση.

print(f"Πλήθος Support Vectors ανά κλάση: {clf_bin.n_support_}")

# 3. Οπτικοποίηση δεδομένων και ορίου απόφασης.
plt.figure(figsize=(8,5))
plt.scatter(X_bin[:, 0], X_bin[:, 1], c=y_bin, s=40, cmap="coolwarm", edgecolors='k')

ax = plt.gca()
DecisionBoundaryDisplay.from_estimator(
    clf_bin,
    X_bin,
    plot_methods="contour",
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
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()

# B: SVM for Multi-Class Classification.
# By default, SVM is binary classifier. But sklearn handles 3 or more classes.
# This is done with One vs One method.

import matplotlib.pyplot as plt
from sklearn import datasets, svm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.inspection import DecisionBoundaryDisplay

# 1. Φόρτωση δεδομένων Iris (3 κλάσεις, 2 χαρακτηριστικά για 2D γράφημα)
iris = datasets.load_iris()
X = iris.data[:, :2]
y = iris.target

# 2. Train/Test split & Κανονικοποίηση (StandardScaler)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Προσοχή: μόνο transform στο test set!

# 3. Δημιουργία & εκπαίδευση μη-γραμμικού SVM (RBF kernel)
clf_multi = svm.SVC(kernel='rbf', C=1.0, gamma='scale')
clf_multi.fit(X_train_scaled, y_train)

# 4. Αξιολόγηση
y_pred = clf_multi.predict(X_test_scaled)
print(f"Multi-class Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")

# 5. Οπτικοποίηση περιοχών απόφασης για τις 3 κλάσεις
fig, ax = plt.subplots(figsize=(8, 5))
DecisionBoundaryDisplay.from_estimator(
    clf_multi,
    X_train_scaled,
    cmap=plt.cm.coolwarm,
    alpha=0.6,
    ax=ax,
    response_method="predict"
)
scatter = ax.scatter(
    X_train_scaled[:, 0], X_train_scaled[:, 1],
    c=y_train, cmap=plt.cm.coolwarm, edgecolors="k", s=45
)
ax.set_title("Multi-Class SVM (3 Κλάσεις Iris - RBF Kernel)")
ax.set_xlabel("Sepal Length (Scaled)")
ax.set_ylabel("Sepal Width (Scaled)")
ax.legend(*scatter.legend_elements(), title="Κλάσεις")
plt.show()

# C: SVM for Regression.

import numpy as np
from sklearn import svm

X_reg = np.sort(5 * np.random.RandomState(42).rand(40, 1), axis=0)
y_reg = np.sin(X_reg).ravel()

svr = svm.SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1)
svr.fit(X_reg, y_reg)
print(f"SVR R^2 Score: {svr.score(X_reg, y_reg):.4f}")
