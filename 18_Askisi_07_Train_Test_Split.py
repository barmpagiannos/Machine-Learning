import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score


# 1.
np.random.seed(42)
x = np.random.normal(4, 0.8, 100)
y = np.random.normal(200, 30, 100) / x

# 2.
train_x = x[:80]
train_y = y[:80]
test_x = x[80:]
test_y = y[80:]

model = np.poly1d(np.polyfit(train_x, train_y, 3))
line = np.linspace(1.5, 6, 100)

plt.scatter(train_x, train_y, label="Train set (80%)")
plt.scatter(test_x, test_y, color="orange", label="Test set (20%)")
plt.plot(line, model(line), color="red", label="Πολυώνυμο 3ου βαθμού")
plt.xlabel("Ταχύτητα (m/s)")
plt.ylabel("Διάρκεια μπαταρίας (λεπτά)")
plt.legend()
plt.show()

# 4.
r2_train = r2_score(train_y, model(train_x))
r2_test = r2_score(test_y, model(test_x))

print()
print(f"Συν/της προσδιορισμού train set: {r2_train}.")
print(f"Συν/της προσδιορισμού test set: {r2_test}.")
print("Το μοντέλο είναι επαρκώς καλό!")

print(f"Αν το όχημα κινηθεί με ταχύτητα 4.5 m/s, η μπαταρία θα διαρκέσει {model(4.5):.2f} λεπτά.")
