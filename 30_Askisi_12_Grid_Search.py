from sklearn.linear_model import LogisticRegression
from sklearn import datasets

# 1.
wine = datasets.load_wine()
X = wine["data"]
y = wine["target"]

logit = LogisticRegression(max_iter = 10000) # LogisticRegression with C=1.
logit.fit(X,y) # Εκπαίδευση.
print(f"Score = {logit.score(X,y):.4f} για C=1.")

# 2.
C = [0.01, 0.1, 0.5, 1, 2, 5, 10]
scores = []

for c in C:
  logit.set_params(C=c)
  logit.fit(X,y)
  scores.append(logit.score(X,y))

# 3.
print(scores)
best_index = scores.index(max(scores))
best_C = C[best_index]
print(f"Το μέγιστο score είναι {max(scores)}, στη θέση scores[{best_index}] για C={best_C}")

best_indices = [i for i, score in enumerate(scores) if score == max(scores)]
best_C_values = [C[i] for i in best_indices]
print(f"Δείκτες: {best_indices}")
print(f"Τιμές C: {best_C_values}")

# 4.
print(" - Καλύτερα να επιλέξουμε την χαμηλότερη τιμή C που πετυχαίνει το καλύτερο score\nγια απλούστερο μοντέλο και καλύτερη ικανότητα γενίκευσης.")
print(" - Χωρίς train/test split πάνω στα δεδομένα, κινδυνεύει το μοντέλο να παπαγαλίσει\nτο θόρυβο χωρίς να ξέρουμε αν θα διατηρήσει την απόδοση σε νέα δεδομένα.")
