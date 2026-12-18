import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

np.random.seed(10)

# Δημιουργία 30 σημείων (απλή καμπύλη 2ου βαθμού + τυχαίος θόρυβος)
x = np.linspace(0, 10, 30)
np.random.shuffle(x)  # Ανακατεύουμε τα σημεία πριν το split
y = 2 * x**2 - 3 * x + 5 + np.random.normal(0, 12, 30)

# ==========================================================
# ΠΕΡΙΠΤΩΣΗ 1: ΧΩΡΙΣ TRAIN / TEST SPLIT (Η παγίδα!)
# ==========================================================
# Εκπαιδεύουμε ένα υπερβολικό πολυώνυμο 15ου βαθμού σε ΟΛΑ τα δεδομένα
model_no_split = np.poly1d(np.polyfit(x, y, 15))
r2_no_split = r2_score(y, model_no_split(x))

# ==========================================================
# ΠΕΡΙΠΤΩΣΗ 2: ΜΕ TRAIN / TEST SPLIT (80% Train - 20% Test)
# ==========================================================
train_x, train_y = x[:24], y[:24]  # 24 σημεία για εκπαίδευση
test_x, test_y = x[24:], y[24:]    # 6 άγνωστα σημεία για έλεγχο

# Α) Το ΙΔΙΟ υπερβολικό μοντέλο (15ου βαθμού) εκπαιδευμένο μόνο στο Train set
overfit_model = np.poly1d(np.polyfit(train_x, train_y, 15))
r2_train_overfit = r2_score(train_y, overfit_model(train_x))
r2_test_overfit = r2_score(test_y, overfit_model(test_x))

# Β) Ένα σωστό, απλούστερο μοντέλο (2ου βαθμού) εκπαιδευμένο μόνο στο Train set
good_model = np.poly1d(np.polyfit(train_x, train_y, 2))
r2_train_good = r2_score(train_y, good_model(train_x))
r2_test_good = r2_score(test_y, good_model(test_x))

# Εκτύπωση αποτελεσμάτων
print("--- 1. ΧΩΡΙΣ TRAIN/TEST SPLIT (Πολυώνυμο 15ου βαθμού) ---")
print(f"R^2 στα ίδια δεδομένα: {r2_no_split:.4f}  <-- Ψευδαίσθηση τελειότητας!\n")

print("--- 2Α. ΜΕ TRAIN/TEST SPLIT (Πολυώνυμο 15ου βαθμού - Overfitting) ---")
print(f"R^2 στο Train set (80%): {r2_train_overfit:.4f}")
print(f"R^2 στο Test set  (20%): {r2_test_overfit:.4f}  <-- ΚΑΤΑΣΤΡΟΦΗ στα άγνωστα δεδομένα!\n")

print("--- 2Β. ΜΕ TRAIN/TEST SPLIT (Πολυώνυμο 2ου βαθμού - Σωστό Μοντέλο) ---")
print(f"R^2 στο Train set (80%): {r2_train_good:.4f}")
print(f"R^2 στο Test set  (20%): {r2_test_good:.4f}  <-- Σταθερή απόδοση παντού!")

# ==========================================================
# ΟΠΤΙΚΟΠΟΙΗΣΗ
# ==========================================================
line = np.linspace(0, 10, 200)

plt.scatter(train_x, train_y, color="blue", label="Train set (80%)")
plt.scatter(test_x, test_y, color="orange", s=80, edgecolor="black", label="Test set (20% - Άγνωστα)")
plt.plot(line, overfit_model(line), color="red", linestyle="--", label="Πολυώνυμο 15ου βαθμού (Overfit)")
plt.plot(line, good_model(line), color="green", linewidth=2, label="Πολυώνυμο 2ου βαθμού (Σωστό)")

plt.ylim(-30, 220)  # Κρατάμε το εύρος του y καθαρό για να φαίνεται η σύγκριση
plt.title("Τι συμβαίνει χωρίς vs. με Train/Test Split")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()
