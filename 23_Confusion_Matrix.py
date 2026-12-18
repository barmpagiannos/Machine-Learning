import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics

# Confusion Matrix: It is a table that is used in classification problems
# to assess where errors in the model were made.
# The rows represent the actual classes.
# The columns represent the predictions.

# Confusion matrixes can be created by predictions made from a logistic regression.

actual = np.random.binomial(1, 0.9, size=1000)
predicted = np.random.binomial(1, 0.9, size=1000)

confusion_matrix = metrics.confusion_matrix(actual, predicted)

# Convert the table into a confusion matrix display.
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix=confusion_matrix, display_labels=[0, 1])

cm_display.plot()
plt.show()

# Accuracy, Precision, Sensitivity (Recall), Specificity, and F-score.
print()
accuracy = metrics.accuracy_score(actual, predicted)
print(f"Accuracy: {accuracy}")
precision = metrics.precision_score(actual, predicted)
print(f"Precision: {precision:.3f}")
sensitivity_recall = metrics.recall_score(actual, predicted)
print(f"Sensitivity - Recall: {sensitivity_recall:.3f}")
specificity = metrics.recall_score(actual, predicted, pos_label=0)
print(f"Specificity: {specificity:.3f}")
F1_score = metrics.f1_score(actual, predicted)
print(f"F1 Score: {F1_score:.3f}")
