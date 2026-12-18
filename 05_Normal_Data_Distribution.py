import numpy as np
import matplotlib.pyplot as plt

mu = 5.0
std = 1.0

x = np.random.normal(mu, std, 100000)

plt.hist(x, 50)
plt.show()
