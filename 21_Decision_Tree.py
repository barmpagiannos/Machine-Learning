import pandas as pd
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt

# A Decision Tree is a Flow Chart, and can help you make decisions based on previous experience.
# You need to have previous experience history.

df = pd.read_csv("tree.csv")

# To make a decision tree, all data has to be numerical.
# We have to convert the non numerical columns 'Nationality' and 'Go' into numerical values.

d = {'UK': 0, 'USA': 1, 'N': 2}
df["Nationality"] = df["Nationality"].map(d)
d = {'YES': 1, 'NO': 0}
df["Go"] = df["Go"].map(d)

features = ["Age", "Experience", "Rank", "Nationality"]
X = df[features]
y = df["Go"]

print(X)
print(y)

dtree = DecisionTreeClassifier() # Create the decision tree.
dtree = dtree.fit(X, y) # Fit the tree into the data.

tree.plot_tree(dtree, feature_names=features)

print()
print(f"Should I go see a show starring a 40 years old American comedian,\nwith 10 years of experience, and a comedy ranking of 7?")
print(dtree.predict([[40, 10, 7, 1]]))
print("[1] means 'GO'")
print("[0] means 'NO'")

plt.show()
