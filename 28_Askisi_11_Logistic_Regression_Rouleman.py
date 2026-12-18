import numpy as np
from sklearn import linear_model

# 1.
X = np.array([1.2, 2.5, 1.8, 0.9, 3.1, 2.1, 5.4, 4.8, 6.2, 5.1, 3.9, 6.8]).reshape(-1, 1)
y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

# 2.
logr = linear_model.LogisticRegression()
logr.fit(X,y)

predict = logr.predict(np.array([3.6]).reshape(-1,1))
if predict == 1:
  print("Ένας κινητήρας με ταλάντωση 3.6 mm/s θα παρουσιάσει βλάβη.")
else:
  print("Ένας κινητήρας με ταλάντωση 3.6 mm/s δεν θα παρουσιάσει βλάβη.")

# 3.
log_odds = logr.coef_[0][0]
odds = np.exp(log_odds)
print(f"log_odds = {log_odds}")
odds = np.exp(log_odds)
print(f"odds = {odds}")

print(f"Για κάθε άυξηση της ταλάντωσης κατά 1 mm/s, τα odds εμφάνισης βλάβης αυξάνονται ατά {odds:.2f} φορές.")

# 4.
def logit2prob(logr, x):
  log_odds = logr.coef_ * x + logr.intercept_
  odds = np.exp(log_odds)
  probability = odds / (1+odds)
  return probability

print(logit2prob(logr, X))

print(f"Επειδή {logit2prob(logr, np.array([3.6]).reshape(-1,1))} > 0.5, το μοντέλο προβλέπει [1].")
