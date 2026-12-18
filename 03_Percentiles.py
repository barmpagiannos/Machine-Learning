import numpy as np

ages = [5,31,43,48,50,41,7,11,15,39,80,82,32,2,8,6,25,36,27,61,31]

x = 75

percentile = np.percentile(ages, x)

ages.sort()

print(ages)
print(f"{x}% of people ({len(ages)} people) are of age {percentile} or younger")
