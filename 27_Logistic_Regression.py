import numpy as np
import matplotlib.pyplot as plt
from sklearn import linear_model

# Logistic regression aims to solve classification problems.

#X represents the size of a tumor in centimeters.
X = np.array([3.78, 2.44, 2.09, 0.14, 1.72, 1.65, 4.92, 4.37, 4.96, 4.52, 3.69, 5.88]).reshape(-1,1)

#Note: X has to be reshaped into a column from a row for the LogisticRegression() function to work.
#y represents whether or not the tumor is cancerous (0 for "No", 1 for "Yes").
y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

# regr = linear_model.LinearRegression()
logr = linear_model.LogisticRegression()
logr.fit(X,y)

# Predict if tumor is cancerous where the size is 3.46mm:
predicted = logr.predict(np.array([3.46]).reshape(-1,1))
print(predicted)

log_odds = logr.coef_
print(f"log_odds = {log_odds}")
odds = np.exp(log_odds)
print(f"odds = {odds}")
print(f"Αs the size of a tumor increases by 1mm the odds of it being a cancerous tumor increases by 4x ({odds})")

# The coefficient and intercept values can be used to find the probability that each tumor is cancerous.
def logit2prob(logr, x):
  log_odds = logr.coef_ * x + logr.intercept_
  odds = np.exp(log_odds)
  probability = odds / (1+odds)
  return probability

print(logit2prob(logr, X))

# Υπολογισμός του ορίου απόφασης στον άξονα Χ (όπου P = 0.50 => coef * x + intercept = 0)
boundary_x = (-logr.intercept_[0]) / logr.coef_[0][0]

# Δημιουργία συνεχών τιμών Χ για να σχεδιαστεί ομαλά η καμπύλη
X_line = np.linspace(0, 6.5, 300).reshape(-1, 1)
y_prob = logit2prob(logr, X_line)

# Πρόβλεψη για το παράδειγμα X = 3.46
prob_3_46 = logit2prob(logr, np.array([[3.46]]))[0][0]

# ==========================================================
# ΟΠΤΙΚΟΠΟΙΗΣΗ
# ==========================================================
plt.figure(figsize=(8, 5))

# 1. Τα πραγματικά δεδομένα (0 και 1)
plt.scatter(X, y, color="black", zorder=3, label="Δεδομένα (0 = Όχι, 1 = Ναι)")

# 2. Η σιγμοειδής καμπύλη πιθανοτήτων
plt.plot(X_line, y_prob, color="royalblue", linewidth=2.5, label="Καμπύλη Logistic Regression (Sigmoid)")

# 3. Το κατώφλι απόφασης (Threshold P = 0.50) και το αντίστοιχο όριο μεγέθους (X = 3.47 cm)
plt.axhline(0.5, color="red", linestyle="--", linewidth=1.5, label="Threshold πιθανότητας (P = 0.50)")
plt.axvline(boundary_x, color="green", linestyle=":", linewidth=1.5, label=f"Όριο απόφασης (X = {boundary_x:.2f} cm)")

# 4. Το σημείο πρόβλεψης X = 3.46
plt.scatter([3.46], [prob_3_46], color="orange", s=80, zorder=4, edgecolor="black", label=f"Πρόβλεψη για X=3.46 (P={prob_3_46:.2f})")

plt.title("Logistic Regression: Καμπύλη Πιθανοτήτων & Threshold")
plt.xlabel("Μέγεθος Όγκου (cm)")
plt.ylabel("Πιθανότητα να είναι καρκινικός P(y=1)")
plt.legend(loc="best")
plt.grid(True, alpha=0.3)
plt.show()
