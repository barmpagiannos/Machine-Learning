import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# x: Ώρες ύπνου
x = [8, 6, 7, 5, 9, 4, 6, 8, 5, 7, 4, 6]

# y: Αριθμός φλιτζανιών καφέ
y = [1, 3, 2, 4, 1, 5, 3, 2, 4, 2, 4, 3]

slope, intercept, r, p, std_err = stats.linregress(x, y)

# 1.
# yhat = slope * x + intercept
def yhat(x):
  return slope * x + intercept

linear_regression_model = list(map(yhat, x))

print(f"Η ευθεία γραμμικής παλινδρόμησης είναι yhat = {slope:.3f} * x + {intercept:.3f}")
print(f"Συντελεστής συσχέτισης: {r:.4f}")
print("Αρνητική συσχέτιση διότι αν κοιμηθείς παραπάνω, λογικά θα πιείς και λιγότερο καφέ.")

# 2.
print()
plt.scatter(x, y)
plt.plot(x, linear_regression_model)
plt.title("Σύγκριση ωρών ύπνου με φλιτζάνια καφέ")
plt.xlabel("Ώρες Ύπνου")
plt.ylabel("Φλιτζάνια Καφέ")
plt.show()

# 3.
hours = 5.5
coffees = yhat(hours)
print()
print(f"Κάποιος που κοιμήθηκε {hours} ώρες θα πιει {coffees:.1f} φλιτζάνια καφέ.")
