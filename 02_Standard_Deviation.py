import numpy as np

# Standard deviation is a number that describes how spread out the values are.
# Variance is another number that indicates how spread out the values are.

speed1 = [86,87,88,86,87,85,86]

std1 = np.std(speed1)
mean1 = np.mean(speed1)
var1 = np.var(speed1)

print(f"speed1 = {speed1}\nmean: {mean1}\nstd: {std1}\nvar: {var1}\n")

speed2 = [32,111,138,28,59,77,97]

std2 = np.std(speed2)
mean2 = np.mean(speed2)
var2 = np.var(speed2)

print(f"speed2 = {speed2}\nmean: {mean2}\nstd: {std2}\nvar: {var2}\n")
