import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve

# AUC metric: area under the receiver operating characteristic (ROC) curve.
# ROC curve plots the true positive (TP) rate versus the false positive (FP) rate at different classification thresholds.
# The thresholds are different probability cutoffs that separate the two classes in binary classification.
# It uses probability to tell us how well a model separates the classes.

# Imbalanced dataset.
# Suppose the majority of our data is of one class.
# We can obtain high accuracy by predicting the majority class.

n = 10000 # Samples
ratio = 0.95
n_0 = int((1 - ratio) * n) # first class
n_1 = int(ratio * n)       # second class

y = np.array([0] * n_0 + [1] * n_1)
y_proba = np.array([1] * n)
y_pred = y_proba > 0.5

print(f"Accuracy Score: {accuracy_score(y, y_pred)}")
cf_mat_1 = confusion_matrix(y, y_pred)
print("Confusion Matrix")
print(cf_mat_1)
print(f"Class 0 - Accuracy: {cf_mat_1[0][0]/n_0}")
print(f"Class 1 - Accuracy: {cf_mat_1[1][1]/n_1}")

# below are the probabilities obtained from a hypothetical model that doesn't always predict the mode
y_proba_2 = np.array(
    np.random.uniform(0, .7, n_0).tolist() +
    np.random.uniform(.3, 1,  n_1).tolist()
)
y_pred_2 = y_proba_2 > .5

print(f'accuracy score: {accuracy_score(y, y_pred_2)}')
cf_mat = confusion_matrix(y, y_pred_2)
print('Confusion matrix')
print(cf_mat)
print(f'class 0 accuracy: {cf_mat[0][0]/n_0}')
print(f'class 1 accuracy: {cf_mat[1][1]/n_1}')

def plot_roc_curve(true_y, y_prob):
  """
  plots the roc curve based of the probabilities
  """
  fpr, tpr, thresholds = roc_curve(true_y, y_prob)
  plt.plot(fpr, tpr)
  plt.xlabel("False Positive Rate")
  plt.ylabel("True Positive Rate")

print()
plot_roc_curve(y, y_proba)
print(f"Model 1 AUC score: {roc_auc_score(y, y_proba)}")

plot_roc_curve(y, y_proba_2)
print(f"Model 2 AUC score: {roc_auc_score(y, y_proba_2)}")
plt.show()
