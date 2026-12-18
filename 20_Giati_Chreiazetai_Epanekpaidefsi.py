import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

np.random.seed(42)

# ==============================================================================
# ΣΤΑΔΙΟ 1: ΑΡΧΙΚΗ ΚΑΤΑΝΟΜΗ (π.χ. Χειμερινή περίοδος: y = 1.5x^2 + 2x + 10)
# ==============================================================================
x_old = np.linspace(0, 10, 40)
np.random.shuffle(x_old)
y_old = 1.5 * x_old**2 + 2 * x_old + 10 + np.random.normal(0, 8, 40)

train_x_old, train_y_old = x_old[:32], y_old[:32]
test_x_old, test_y_old = x_old[32:], y_old[32:]

# Εκπαίδευση αρχικού μοντέλου
model_initial = np.poly1d(np.polyfit(train_x_old, train_y_old, 2))
r2_old_test = r2_score(test_y_old, model_initial(test_x_old))

# ==============================================================================
# ΣΤΑΔΙΟ 2: ΝΕΑ ΚΑΤΑΝΟΜΗ / DRIFT (π.χ. Νέα περίοδος: y = 3.2x^2 - 5x + 60)
# ==============================================================================
x_new = np.linspace(0, 10, 40)
np.random.shuffle(x_new)
y_new = 3.2 * x_new**2 - 5 * x_new + 60 + np.random.normal(0, 10, 40)

train_x_new, train_y_new = x_new[:32], y_new[:32]
test_x_new, test_y_new = x_new[32:], y_new[32:]

# Το ΠΑΛΙΟ μοντέλο προσπαθεί να προβλέψει τα ΝΕΑ δεδομένα
r2_drift_fail = r2_score(test_y_new, model_initial(test_x_new))

# ==============================================================================
# ΣΤΑΔΙΟ 3: ΕΠΑΝΕΚΠΑΙΔΕΥΣΗ (Retraining) πάνω στα ΝΕΑ δεδομένα
# ==============================================================================
model_retrained = np.poly1d(np.polyfit(train_x_new, train_y_new, 2))
r2_retrained_test = r2_score(test_y_new, model_retrained(test_x_new))

print(f"1. Αρχικό μοντέλο σε παλιά δεδομένα (Test R^2):          {r2_old_test:.4f}")
print(f"2. Αρχικό μοντέλο σε ΝΕΑ δεδομένα (Drift R^2):           {r2_drift_fail:.4f}")
print(f"3. Επανεκπαιδευμένο μοντέλο σε ΝΕΑ δεδομένα (Test R^2):  {r2_retrained_test:.4f}")

# ==============================================================================
# ΟΠΤΙΚΟΠΟΙΗΣΗ 3 ΣΤΑΔΙΩΝ
# ==============================================================================
line = np.linspace(0, 10, 200)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)

# Γράφημα 1: Αρχική λειτουργία
axes[0].scatter(train_x_old, train_y_old, color="steelblue", alpha=0.6, label="Παλιά Train")
axes[0].scatter(test_x_old, test_y_old, color="navy", s=60, label="Παλιά Test")
axes[0].plot(line, model_initial(line), color="green", linewidth=2.5, label="Αρχικό Μοντέλο")
axes[0].set_title(f"1. Κανονική Λειτουργία\nTest R² = {r2_old_test:.2f} (Επιτυχία)")
axes[0].set_xlabel("x")
axes[0].set_ylabel("y")
axes[0].legend()

# Γράφημα 2: Εμφάνιση Drift
axes[1].scatter(test_x_new, test_y_new, color="darkorange", s=70, edgecolor="black", label="Νέα Δεδομένα (Drift)")
axes[1].plot(line, model_initial(line), color="red", linestyle="--", linewidth=2.5, label="Παλιό Μοντέλο")
axes[1].set_title(f"2. Αλλαγή Κατανομής (Drift)\nTest R² = {r2_drift_fail:.2f} (Αποτυχία)")
axes[1].set_xlabel("x")
axes[1].legend()

# Γράφημα 3: Μετά το Retraining
axes[2].scatter(train_x_new, train_y_new, color="sandybrown", alpha=0.6, label="Νέα Train")
axes[2].scatter(test_x_new, test_y_new, color="darkorange", s=70, edgecolor="black", label="Νέα Test")
axes[2].plot(line, model_retrained(line), color="green", linewidth=2.5, label="Επανεκπαιδευμένο Μοντέλο")
axes[2].set_title(f"3. Μετά το Retraining\nTest R² = {r2_retrained_test:.2f} (Επιτυχία ξανά)")
axes[2].set_xlabel("x")
axes[2].legend()

plt.tight_layout()
plt.show()
