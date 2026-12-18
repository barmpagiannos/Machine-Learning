import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

# 1.
x = [1.2, 1.5, 1.8, 2.0, 2.3, 2.5, 2.8, 4.1, 4.5, 4.8, 5.2, 5.5, 5.9, 6.2, 3.8, 4.0]
y = [38,  40,  42,  39,  44,  43,  45,  55,  58,  60,  62,  65,  63,  68,  46,  47]
classes = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0]

plt.scatter(x, y, c=classes)
plt.xlabel("Ταχύτητα ταλάντωσης")
plt.ylabel("Θερμοκρασία λειτουργίας")
plt.title("Προγνωστική συντήρηση κινητήρων")
plt.show()

# 2.
data = list(zip(x,y))

knn = KNeighborsClassifier(n_neighbors = 1)
knn.fit(data, classes)

new_x = 3.4
new_y = 46
new_point = [(new_x, new_y)]

prediction = knn.predict(new_point)
print()
print(f"Point {new_point} is classified into class {prediction} (for K=1)")

plt.scatter(x + [new_x], y + [new_y], c=classes + [prediction[0]])
plt.text(x=new_x-0.4, y=new_y-2, s=f"new point, class: {prediction[0]}")
plt.xlabel("Ταχύτητα ταλάντωσης")
plt.ylabel("Θερμοκρασία λειτουργίας")
plt.title("k-NN Ταξινόμηση (K=1)")
plt.show()

# 3.
knn_5 = KNeighborsClassifier(n_neighbors=5)
knn_5.fit(data, classes)

prediction_5 = knn_5.predict(new_point)
proba_5 = knn_5.predict_proba(new_point)

print()
print(f"Point {new_point} is classified into class {prediction_5} (for K=5)")
print(f"Class probabilities (Class 0, Class 1): {proba_5[0]}")

plt.scatter(x + [new_x], y + [new_y], c=classes + [prediction_5[0]])
plt.text(x=new_x-0.4, y=new_y-2, s=f"new point, class: {prediction_5[0]}")
plt.xlabel("Ταχύτητα ταλάντωσης")
plt.ylabel("Θερμοκρασία λειτουργίας")
plt.title("k-NN Ταξινόμηση (K=5)")
plt.show()

# 4.
print("\nΓια K=1, το νέο σημείο (3.4, 46) επηρεάζεται αποκλειστικά από τον 1 κοντινότερο γείτονά του\n(το μεμονωμένο outlier (3.8, 46) της κλάσης 1) και ταξινομείται λανθασμένα ως βλάβη (1).\nΑντίθετα, για K=5 εξετάζονται οι 5 κοντινότεροι γείτονες, εκ των οποίων οι 4 ανήκουν στην κλάση 0 (80% πιθανότητα)\nκαι μόνο 1 στην κλάση 1 (20%), οπότε η πλειοψηφία διορθώνει την πρόβλεψη σε υγιή κινητήρα (0).")
