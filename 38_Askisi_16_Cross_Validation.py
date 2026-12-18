from sklearn import datasets
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import KFold, StratifiedKFold, LeaveOneOut, LeavePOut, ShuffleSplit, cross_val_score

# 1.
wine = datasets.load_wine()
idx = list(range(0, 20)) + list(range(59, 79)) + list(range(130, 150))
X = wine.data[idx]
y = wine.target[idx]

clf = DecisionTreeClassifier(random_state=42)

# 2.
# K-Fold
k_folds = KFold(n_splits = 5)

scores = cross_val_score(clf, X, y, cv = k_folds)

print(f"Cross Validation Scores: {scores}")
print(f"Average CV Score: {scores.mean()}")
print(f"Number of CV Scores used in Averages: {len(scores)}")

# In cases where classes are imbalanced we need a way to account for the imbalance
# in both the train and validation sets.

# Stratified K-Fold
sk_folds = StratifiedKFold(n_splits = 5)

scores = cross_val_score(clf, X, y, cv = sk_folds)

print()
print(f"Cross Validation Scores: {scores}")
print(f"Average CV Score: {scores.mean()}")
print(f"Number of CV Scores used in Averages: {len(scores)}")

# 3.
# Leave-One-Out (LOO)
# Instead of selecting the number of splits in the training data set like k-fold LeaveOneOut,
# utilize 1 observation to validate and n-1 observations to train. This method is an exaustive technique.
loo = LeaveOneOut()

scores = cross_val_score(clf, X, y, cv = loo)

print()
print("Cross Validation Scores: ", scores)
print("Average CV Score: ", scores.mean())
print("Number of CV Scores used in Average: ", len(scores))

# Leave-P-Out (LPO)
# Leave-P-Out is simply a nuanced diffence to the Leave-One-Out idea,
# in that we can select the number of p to use in our validation set.
lpo = LeavePOut(p=2)

scores = cross_val_score(clf, X, y, cv = lpo)

print()
print("Cross Validation Scores: ", scores)
print("Average CV Score: ", scores.mean())
print("Number of CV Scores used in Average: ", len(scores))

# 4.
# Shuffle Split
# Leaves out a percentage of the data, not to be used in the train or validation sets.
ss = ShuffleSplit(train_size=0.6, test_size=0.3, n_splits = 5)

scores = cross_val_score(clf, X, y, cv = ss)

print()
print("Cross Validation Scores: ", scores)
print("Average CV Score: ", scores.mean())
print("Number of CV Scores used in Average: ", len(scores))

print()
print("Το απλό KFold (χωρίς shuffle) έδωσε χαμηλό score (0.65) επειδή τα δεδομένα είναι ταξινομημένα\nανά κλάση (20-20-20), οπότε ορισμένα folds περιείχαν δείγματα μόνο\nμίας ποικιλίας, ενώ το StratifiedKFold διατηρεί ισορροπημένη αναλογία κλάσεων (4-4-4)\nσε κάθε fold. Επιπλέον, το LeavePOut έχει τεράστιο υπολογιστικό κόστος σε μεγάλα datasets\nκαθώς εκπαιδεύει το μοντέλο C(n, p) φορές.")
