import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# 1.
x = [2, 3, 2, 4, 3, 2, 4, 3, 10, 11, 12, 10, 11, 13, 12, 11, 18, 19, 20, 18, 21, 19, 20, 21]
y = [3, 4, 2, 3, 2, 5, 4, 3, 14, 15, 13, 16, 14, 15, 16, 13, 5, 6, 4, 7, 5, 4, 6, 7]

plt.scatter(x,y)
plt.show()

# 2.
data = list(zip(x,y))
inertias = []

for i in range(1, 11): # Εδώ είναι πόσα clusters θα υπολογίσουμε.
  kmeans = KMeans(n_clusters=i, random_state=42)
  kmeans.fit(data)
  inertias.append(kmeans.inertia_)

print()
plt.plot(range(1,11), inertias, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of clusters")
plt.ylabel("Inertia")
plt.show()

# 3.
print()
K = 3
kmeans = KMeans(n_clusters=K, random_state=42)
kmeans.fit(data)

print(f"Ετικέτες: {kmeans.labels_}")
print(f"Κέντρα βάρους: {kmeans.cluster_centers_}")

print()
plt.scatter(x,y, c=kmeans.labels_)
plt.show()

# 4.
print()
print("Μετράει το άθροισμα των τετραγώνων των αποστάσεων κάθε σημείου\nαπό το κέντρο βάρους (centroid) του cluster στο οποίο ανήκει.\n")
