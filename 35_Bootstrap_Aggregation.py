import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier

# Bootstrap Aggregation (bagging) is a ensembling method that attempts to resolve
# overfitting for classification or regression problems.
# It does this by taking random subsets of an original dataset, with replacement,
# and fits either a classifier (for classification) or regressor (for regression) to each subset.
# The predictions for each subset are then aggregated through majority vote for classification or
# averaging for regression, increasing prediction accuracy.

# Start by evaluating how the base classifier performs on the dataset.

data = datasets.load_wine(as_frame=True)

X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=22)

dtree = DecisionTreeClassifier(random_state=22) # Our base classifier.
dtree.fit(X_train, y_train) # Fit into train set.

y_pred = dtree.predict(X_test)

print(f"Train data accuracy: {accuracy_score(y_true = y_train, y_pred = dtree.predict(X_train))}")
print(f"Test data accuracy: {accuracy_score(y_true = y_test, y_pred = y_pred)}")

# Now that we have a baseline accuracy for the test dataset, we can see how the Bagging Classifier
# out performs a single Decision Tree Classifier.
# n_estimators: the number of base classifiers that our model is going to aggregate together.

estimator_range = [2,4,6,8,10,12,14,16]

models = []
scores = []

for n_estimators in estimator_range:
  # Create Bagging Classifier.
  clf = BaggingClassifier(n_estimators = n_estimators, random_state = 22)
  # Fit the model.
  clf.fit(X_train, y_train)
  # Append the model and score to their respective list.
  models.append(clf)
  scores.append(accuracy_score(y_true=y_test, y_pred=clf.predict(X_test)))

# Generate the plot of scores against number of estimators
plt.figure(figsize=(9,6))
plt.plot(estimator_range, scores)

# Adjust labels and font (to make visable)
plt.xlabel("n_estimators", fontsize = 18)
plt.ylabel("score", fontsize = 18)
plt.tick_params(labelsize = 16)

# Visualize plot
plt.show()
