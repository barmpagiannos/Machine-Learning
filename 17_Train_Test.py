import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score
np.random.seed(2)

# To measure if the model is good enough, we can use a method called Train/Test.
# You split the data set into two sets: a training set and a testing set.
# 80% for training, and 20% for testing.
# Train the model means create the model.
# Test the model means test the accuracy of the model.

# Our data set illustrates 100 customers in a shop, and their shopping habits.
# The x axis represents the number of minutes before making a purchase.
# The y axis represents the amount of money spent on the purchase.

x = np.random.normal(3, 1, 100)
y = np.random.normal(150, 40, 100) / x

# Create train and test data.
train_x = x[:80] # Από την αρχή μέχρι το 80%.
train_y = y[:80]

test_x = x[80:] # Από το 80% μέχρι το τέλος.
test_y = y[80:]

model = np.poly1d(np.polyfit(train_x, train_y, 4)) # Εκπαιδεύω το μοντέλο στο train set.
line = np.linspace(0, 6, 100)

plt.scatter(x, y)
plt.plot(line, model(line))
plt.show()

print()
r2_train = r2_score(train_y, model(train_x))
print(f"Ο συντελεστής προσδιοριμού (train set) είναι {r2_train:.3f}, δηλαδή δείχνει ότι το μοντέλο προσαρμόζεται αρκετά καλά στο train set.")
r2_test = r2_score(test_y, model(test_x))
print(f"Ο συντελεστής προσδιοριμού (test set) είναι {r2_test:.3f}, δηλαδή δείχνει ότι το μοντέλο προσαρμόζεται αρκετά καλά στο test set.")

print(f"Ένας πελάτης που θα κάτσει στο σούπερ μάρκετ 5 λεπτά θα ξοδέψει {model(5):.2f} ευρώ.")

# --- Μέρος 2: Προσαρμογή σε ολόκληρο το σύνολο δεδομένων (χωρίς split) ---
np.random.seed(2)
x = np.random.normal(3, 1, 100)
y = np.random.normal(150, 40, 100) / x

model = np.poly1d(np.polyfit(x, y, 4))
line = np.linspace(0, 6, 100)

plt.scatter(x,y)
plt.plot(line, model(line))
plt.show()
