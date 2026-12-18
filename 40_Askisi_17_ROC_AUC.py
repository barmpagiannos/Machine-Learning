import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve

# 1.
np.random.seed(42)
n = 2000
n_0 = 200
n_1 = 1800

y = np.array([0] * n_0 + [1] * n_1)

y_proba_1 = np.ones(n)
y_pred_1 = y_proba_1 > 0.5

print(f"Accuracy Score: {accuracy_score(y, y_pred_1)}")
cm = confusion_matrix(y, y_pred_1)
print("Confusion Matrix")
print(cm)
print(f"Class 0 - Accuracy: {cm[0][0]/n_0}")
print(f"Class 1 - Accuracy: {cm[1][1]/n_1}")

# 2.
y_proba_2 = np.array(
    np.random.uniform(0, 0.65, n_0).tolist() +
    np.random.uniform(0.35, 1.0, n_1).tolist()
)
y_pred_2 = y_proba_2 > 0.5

print()
print(f"Accuracy Score: {accuracy_score(y, y_pred_2)}")
cm2 = confusion_matrix(y, y_pred_2)
print("Confusion Matrix")
print(cm2)
print(f"Class 0 - Accuracy: {cm2[0][0]/n_0}")
print(f"Class 1 - Accuracy: {cm2[1][1]/n_1}")

# 3.
def plot_roc_curve(true_y, y_prob, label):
    """
    plots the roc curve based of the probabilities
    """
    fpr, tpr, thresholds = roc_curve(true_y, y_prob)
    plt.plot(fpr, tpr, label=label)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

auc_1 = roc_auc_score(y, y_proba_1)
auc_2 = roc_auc_score(y, y_proba_2)

print()
plot_roc_curve(y, y_proba_1, label=f"Model 1 (AUC = {auc_1:.4f})")
print(f"Model 1 AUC score: {auc_1:.4f}")

plot_roc_curve(y, y_proba_2, label=f"Model 2 (AUC = {auc_2:.4f})")
print(f"Model 2 AUC score: {auc_2:.4f}")

plt.title("ROC Curve Comparison")
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.show()
