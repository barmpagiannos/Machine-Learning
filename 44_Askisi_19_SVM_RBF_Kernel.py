import matplotlib.pyplot as plt
from sklearn import datasets, svm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.inspection import DecisionBoundaryDisplay

# 1.
wine = datasets.load_wine()
X = wine.data[:, [0, 6]]
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Προσοχή: μόνο transform στο test set!

# 2. Δημιουργία & εκπαίδευση μη-γραμμικού SVM (RBF kernel)
clf_multi = svm.SVC(kernel='rbf', C=1.0, gamma='scale')
clf_multi.fit(X_train_scaled, y_train)

y_pred = clf_multi.predict(X_test_scaled)
print(f"Multi-class Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Support Vectors ανά κλάση: {clf_multi.n_support_}")

# 3. Οπτικοποίηση περιοχών απόφασης για τις 3 κλάσεις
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
ax.set_title("Multi-Class SVM (3 Κλάσεις Wine - RBF Kernel)")
ax.set_xlabel("Alcohol (Scaled)")
ax.set_ylabel("Flavanoids (Scaled)")
ax.legend(*scatter.legend_elements(), title="Κλάσεις")
plt.show()
