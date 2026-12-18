import numpy as np
import matplotlib.pyplot as plt
from sklearn import metrics

np.random.seed(42)

# 1.
actual = np.random.binomial(1, 0.85, size=1000)
predicted = np.random.binomial(1, 0.85, size=1000)

# 2.
confusion_matrix = metrics.confusion_matrix(actual, predicted)
cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix=confusion_matrix, display_labels=["Defective (0)", "OK (1)"])

cm_display.plot()
plt.show()

# 3.
print()
accuracy_score = metrics.accuracy_score(actual, predicted)
print(f"Accuracy: {accuracy_score:.3f}")
precision_score = metrics.precision_score(actual, predicted)
print(f"Precision: {precision_score:.3f}")
recall_score = metrics.recall_score(actual, predicted)
print(f"Sensitivity - Recall: {recall_score:.3f}")
specificity = metrics.recall_score(actual, predicted, pos_label=0)
print(f"Specificity: {specificity:.3f}")
f1_score = metrics.f1_score(actual, predicted)
print(f"F1 Score: {f1_score:.3f}")
