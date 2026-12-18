from sklearn import datasets
from sklearn.linear_model import LogisticRegression

# The majority of ML models contain parameters that can be adjusted.
# Logistic Regression has a parameter C.
# How do we pick the best value for C?
# The best value is depended on the data used to train the model.

# Grid search: try different values and pick the one that gives the best result.

# First let's experiment without grid search.

iris = datasets.load_iris()
X = iris["data"]
y = iris["target"]

# Default value for C in Logistic Regression is 1.
logit = LogisticRegression(max_iter = 10000)
print(logit.fit(X,y))
print(f"Για C = 1 πετύχαμε score {logit.score(X,y):.3f}.")

# Implementing Grid Search to examine if we can score higher.
C = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2]
scores = []

for choice in C: # Για κάθε τιμή C από τη λίστα.
  logit.set_params(C=choice)
  logit.fit(X,y)
  scores.append(logit.score(X,y))

print(scores)
print(f"Το καλύτερο score είναι {max(scores):.3f} για C = {C[scores.index(max(scores))]}.")
