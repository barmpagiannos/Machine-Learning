import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score

# x: Ώρα της ημέρας (24ωρη μορφή)
hours = [1, 2, 4, 5, 6, 8, 9, 11, 12, 14, 15, 17, 19, 20, 22, 23]

# y: Ενεργοί επισκέπτες (σε χιλιάδες)
visitors = [25, 18, 12, 15, 22, 45, 58, 65, 62, 55, 58, 70, 88, 95, 85, 70]

# 1.
model = np.poly1d(np.polyfit(hours, visitors, 3)) # Πολυώνυμο 3ου βαθμού.

# 2.
line = np.linspace(1, 23, 100) # 100 σημεία από 1 έως 23.

plt.scatter(hours, visitors, label="Πραγματικά Δεδομένα")
plt.plot(line, model(line), label="Μοντέλο προβλέψεων")
plt.xlabel("Ώρα της ημέρας")
plt.ylabel("Ενεργοί επισκέπτες")
plt.title("Ενεργοί επισκέπτες ανά ώρα της ημέρας")
plt.legend()
plt.show()

# 3.
print()
r2 = r2_score(visitors, model(hours))
print(f"Συντελεστής προσδιορισμού: {r2:.4f}")
print(f"Η ώρα της ημέρας εξηγεί στο {r2*100:.2f}% τους επισκέπτες.")
print(f"Το υπόλοιπο {(1-r2)*100:.2f}% το εξηγούν άλλοι παράγοντες, που δεν συμπεριλαμβάνονται στο μοντέλο.")

# 4.
print()
prediction = model(18)
print(f"Το μοντέλο προβλέπει ότι την ώρα 18:00 το site θα έχει {prediction:.2f} χιλιάδες επισκέπτες.")
