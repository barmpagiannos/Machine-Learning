import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

x = [1,2,3,5,6,7,8,9,10,12,13,14,15,16,18,19,21,22]
y = [100,90,80,60,60,55,60,65,70,70,75,76,78,79,90,99,99,100]

line = np.linspace(1, 22, 100)

model = np.poly1d(np.polyfit(x, y, 3)) # Τοποθετώ πολυώνυμο 3ου βαθμού στα x-y.
# np.polyfit(x, y, 3)  Βρίσκει τους συντελεστές a, b, c, d του πολυωνύμου 3ου βαθμού.
# np.poly1d(...)  Σχηματίζει το πολυώνυμο yhat = a*x**3 + b*x**2 + c*x + d με το οποίο προβλέπεις.
# Η μπλε γραμμή υπολογίζεται εφαρμόζοντας αυτό το πολυώνυμο στο line.

plt.scatter(x,y)
plt.plot(line, model(line))
plt.show()

print()
print("Συντελεστής R^2:", r2_score(y, model(x)))
print(f"Πρόβλεψης ταχύτητας αυτοκινήτου στις 17:00: {model(17):.2f}")
