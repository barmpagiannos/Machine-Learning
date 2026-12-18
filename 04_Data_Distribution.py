import numpy as np
import matplotlib.pyplot as plt

# CREATE (instead of gathering) 250 random floats between 0 and 5.
x = np.random.uniform(0.0, 5.0, 250)

plt.hist(x, 5) # Histogram with 5 bars. How many numbers are in the range 0 and 1?
plt.xlabel("x")
plt.ylabel("y")
plt.title("Histogram")
plt.show()

y = np.random.uniform(0.0, 5.0, 100000) # Create 100.000 random floats.

plt.hist(y, 100) # Histogram with 5 bars. How many numbers are in the range 0 and 1? 52.
plt.xlabel("x")
plt.ylabel("y")
plt.title("Histogram 2")
plt.show()
