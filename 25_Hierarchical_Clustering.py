import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering

# Hierarchical clustering is an unsupervised learning
# method for clustering data points.
# This method can be used on any data to visualize and
# interpret the relationship between individual data points.
# Here we will use hierarchical clustering to group data points
# and visualize the clusters using both a dendrogram and scatter plot.

# Agglomerative Clustering: a type of hierarchical clustering that follows a bottom up approach.
# Euclidean Distance
# Ward Linkage method (attempts to minimize the variance between clusters).

x = [4, 5, 10, 4, 3, 11, 14 , 6, 10, 12]
y = [21, 19, 24, 17, 16, 25, 24, 22, 21, 21]

data = list(zip(x, y))
print(data)

linkage_data = linkage(data, method='ward', metric='euclidean')
dendrogram(linkage_data)

plt.title("Dendrogram")
plt.show()

hierarchical_cluster = AgglomerativeClustering(n_clusters=2, linkage='ward')
labels = hierarchical_cluster.fit_predict(data)

plt.scatter(x,y, c=labels)
plt.title("Scatter Plot")
plt.show()
