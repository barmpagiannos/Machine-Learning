import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import r2_score # Συντελεστής Προσδιορισμού
from sklearn.metrics import mean_absolute_error as mae # Μέσο Απόλυτο Σφάλμα
from sklearn.metrics import max_error # Μέγιστο Απόλυτο Σφάλμα

# x: Μέση μεσημεριανή θερμοκρασία (°C) για 15 ημέρες
temp_c = [29, 34, 26, 37, 31, 25, 38, 33, 28, 35, 30, 36, 27, 32, 34]

# y: Ημερήσια κατανάλωση ηλεκτρικής ενέργειας (kWh)
energy_kwh = [410, 520, 355, 595, 445, 340, 610, 490, 395, 540, 430, 560, 370, 475, 505]

# 1.
slope, intercept, r, p, std_err = stats.linregress(temp_c, energy_kwh)

def yhat(x):
  return slope * x + intercept

model = list(map(yhat, temp_c)) # Το μοντέλο γραμμικής παλινδρόμησης. Δίνει τα yhat για όλα τα temp_c.

print()
print(f"Η ευθεία γραμμικής παλινδρόμησης είναι yhat = {slope:.3f} * x + {intercept:.3f}")
print(f"Ο συντελεστής συσχέτισης είναι {r:.4f}, υποδηλώνοντας ισχυρή θετική συσχέτιση.")
print(f"Ο συντελεστής προσδιορισμού είναι {r2_score(energy_kwh, model):.4f}, υποδηλώνοντας\nότι το μοντέλο γραμμική παλινδρόμησης προσαρμόζεται άριστα στα δεδομένα.")

# 2.
prediction = np.array(model) # Δημιουργώ πίνακες numpy.
actual = np.array(energy_kwh)
e = actual - prediction # Σφάλματα πρόβλεψης. Τα λεγόμενα residuals. Δεν είναι τίποτα πέρα από σφάλματα.

MAE = 1/(len(actual)) * (sum(abs(e)))
print()
print(f"Μέσο Απόλυτο Σφάλμα: {MAE:.4f}")
print(f"Μέσο Απόλυτο Σφάλμα: {mae(actual, prediction):.4f}")
print(f"Μέγιστο Απόλυτο Σφάλμα: {max_error(actual, prediction):.4f}")

# 3.
temp1 = 31.5
temp2 = 39.0
energy1 = yhat(temp1)
energy2 = yhat(temp2)

print()
print(f"Κατανάλωση {energy1:.2f} kWh για {temp1} βαθμούς C")
print(f"Κατανάλωση {energy2:.2f} kWh για {temp2} βαθμούς C")

# 4.
print()
plt.scatter(temp_c, energy_kwh, label = "Πραγματικά Δεδομένα")
plt.plot(temp_c, model, label = "Γραμμική Παλινδρόμηση")
plt.plot(temp1, energy1, marker="*", color="r", label=f"Κατανάλωση για {temp1} βαθμούς C")
plt.plot(temp2, energy2, marker="^", color="k", label=f"Κατανάλωση για {temp2} βαθμούς C")
plt.title("Κατανάλωση Ενέργειας vs Θερμοκρασία")
plt.xlabel("Θερμοκρασία (βαθμοί C)")
plt.ylabel("Κατανάλωση Ενέργειας (kWh)")
plt.legend()
plt.show()
