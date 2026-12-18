import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

# 1.
x = [2, 3, 2, 4, 15, 16, 17, 15, 8, 9, 10, 9]
y = [3, 4, 2, 3, 18, 19, 17, 20, 10, 11, 9, 12]

data = list(zip(x,y))
print(data)

# 2.
print()
linkage_data = linkage(data, method='ward', metric='euclidean')
dendrogram(linkage_data)
plt.title("Δενδρόγραμμα")
plt.show()

# 3.
print()
hierarchical_cluster = AgglomerativeClustering(n_clusters=3, linkage='ward')
labels = hierarchical_cluster.fit_predict(data)
plt.title("Scatter Plot")
plt.scatter(x,y, c=labels)
plt.show()

# 4.
print()
print("Παρατηρώ ότι στο δενδρόγραμμα δημιουργούνται τρεις ομάδες σημείων, γι' αυτό επιλέγω 3 clusters.")
