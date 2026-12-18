import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import r2_score

x = [5,7,8,7,2,17,2,9,4,11,12,9,6]
y = [99,86,87,88,111,86,103,87,94,78,77,85,86]

slope, intercept, r, p, std_err = stats.linregress(x, y)

# y = ax + b
# slope (a): κλίση
# intercept (b): σημείο τομής με τον άξονα y

def func(x): # Αυτή είναι η ευθεία yhat.
  return slope * x + intercept

model = list(map(func, x)) # Αυτά είναι τα yhat για όλα τα x. Δηλαδή είναι ολόκληρο το μοντέλο.

plt.scatter(x, y)
plt.plot(x, model)
plt.xlabel("Age")
plt.ylabel("Speed")
plt.show()

print(f"Coefficient of correlation: {r}")
print(f"Συντελεστής Προσδιορισμού: {r2_score(y, model)}")

# Predict future values.
age = 10
speed = func(age) # Αντικαθιστώ στην ευθεία yhat = slope * x + intercept την τιμή x = 10.
print(f"Speed of a {age} years old car is: {speed}")
