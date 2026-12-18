import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier

# 1.
data = datasets.load_breast_cancer(as_frame=True)
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=7)

# 2.
dtree = DecisionTreeClassifier(random_state=7)
dtree.fit(X_train, y_train)

print(f"Train data accuracy: {accuracy_score(y_true=y_train, y_pred=dtree.predict(X_train)):.4f}")
print(f"Test data accuracy: {accuracy_score(y_true=y_test, y_pred=dtree.predict(X_test)):.4f}")

# 3.
estimator_range = [2, 4, 6, 8, 10, 15, 20, 30]
models = []
scores = []

for n_estimators in estimator_range:
    clf = BaggingClassifier(n_estimators=n_estimators, random_state=7)
    clf.fit(X_train, y_train)
    models.append(clf)
    scores.append(accuracy_score(y_true=y_test, y_pred=clf.predict(X_test)))

max_score = max(scores)
best_estimators = [estimator_range[i] for i, s in enumerate(scores) if s == max_score]
print(f"\nΜέγιστο Test Accuracy: {max_score:.4f} για n_estimators = {best_estimators[0]} (ισοπαλία στα: {best_estimators})")

plt.figure(figsize=(9, 6))
plt.plot(estimator_range, scores, marker='o')
plt.title("Bagging Classifier Accuracy vs n_estimators", fontsize=18)
plt.xlabel("n_estimators", fontsize=18)
plt.ylabel("Test Accuracy Score", fontsize=18)
plt.tick_params(labelsize=16)
plt.grid(True, alpha=0.3)
plt.show()

# 4.
print("\nΈνα μεμονωμένο δέντρο απομνημονεύει το Train set (overfitting, 100%) χάνοντας ακρίβεια στα άγνωστα δεδομένα (93.71%)\nενώ το Bagging εκπαιδεύει πολλά δέντρα σε τυχαία υποσύνολα (bootstrap)\nκαι συνδυάζει τις προβλέψεις τους με ψηφοφορία πλειοψηφίας, μειώνοντας τη διακύμανση και ανεβάζοντας τη γενίκευση στο 97.90%.")
