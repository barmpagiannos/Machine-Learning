import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# K-means is an unsupervised learning method for clustering data points.
# The algorithm iteratively divides data points into K clusters by
# minimizing the variance in each cluster.

# Εstimate the best value for K using the elbow method.
# K-means clustering requires us to select K. We do so using the elbow method.

x = [4, 5, 10, 4, 3, 11, 14 , 6, 10, 12]
y = [21, 19, 24, 17, 16, 25, 24, 22, 21, 21]

plt.scatter(x,y)
plt.show()

# Now we utilize the elbow method to visualize the intertia for different values of K:
data = list(zip(x,y))
inertias = []

for i in range(1, 11): # That means from 1 to 10.
  kmeans = KMeans(n_clusters=i) # Create a KMeans model with i clusters each time.
  kmeans.fit(data) # Train the KMeans model into these data.
  inertias.append(kmeans.inertia_) # Calculate the inertia for i clusters.

print()
plt.plot(range(1,11), inertias, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of clusters")
plt.ylabel("Inertia")
plt.show()

print()
# The elbow method shows that K=2 is a good value for K.
# We retrain the model for K=2.
kmeans = KMeans(n_clusters=2)
kmeans.fit(data)

plt.scatter(x,y, c=kmeans.labels_)
plt.show()
